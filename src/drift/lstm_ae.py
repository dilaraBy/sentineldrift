"""LSTM-Autoencoder for anomaly-based drift detection.

Multi-model consensus (Claude, GPT 5.4, Gemini 3.1 Pro, April 2026):
    - 1-layer LSTM, hidden=32, latent=8 (tight bottleneck for anomaly detection)
    - Input: 18 features (9 norm_scores zero-filled + 9 binary mask channels)
    - Output: 9 aspect norm_scores (reconstruct scores only, not masks)
    - Loss: masked MSE (only penalize observed cells)
    - Training target: full sequence reconstruction
    - Anomaly score: last-timestep reconstruction error only
    - Train on drift=False products only (product-level split)
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SentimentWindowDataset(Dataset):
    """Sliding window dataset for LSTM-AE training/inference.

    Each sample is a window of seq_len consecutive months for one product.
    Input: [seq_len, 18] — 9 norm_scores (0-filled where masked) + 9 binary masks
    Target: [seq_len, 9] — the 9 norm_scores (for reconstruction)
    Mask: [seq_len, 9] — True where observed (for masked loss)
    """

    def __init__(
        self,
        product_dfs: dict[str, pd.DataFrame],
        aspects: list[str],
        seq_len: int = 6,
        stride: int = 1,
        exclude_warmup_targets: bool = True,
        score_col: str = "norm_score",
    ):
        """
        Parameters
        ----------
        product_dfs : Dict mapping parent_asin → DataFrame with columns
            [year_month, canonical_aspect, norm_score, aspect_mask, is_warmup].
        aspects : Ordered list of canonical aspect names.
        seq_len : Window length in months.
        stride : Stride between consecutive windows.
        exclude_warmup_targets : If True, mask warm-up months in the target.
        """
        self.seq_len = seq_len
        self.aspects = aspects
        self.n_aspects = len(aspects)
        self.windows = []  # list of (input, target, mask, metadata)

        for asin, df in product_dfs.items():
            months = sorted(df["year_month"].unique())
            if len(months) < seq_len:
                continue

            # Build dense matrices from long-format DataFrame.
            # score_mat[t, a] = normalized sentiment score for month t, aspect a
            # mask_mat[t, a]  = 1.0 if that cell was observed, 0.0 otherwise
            score_mat = np.zeros((len(months), self.n_aspects), dtype=np.float32)
            mask_mat = np.zeros((len(months), self.n_aspects), dtype=np.float32)
            warmup_vec = np.zeros(len(months), dtype=bool)

            month_to_idx = {m: i for i, m in enumerate(months)}
            asp_to_idx = {a: j for j, a in enumerate(aspects)}

            for _, row in df.iterrows():
                mi = month_to_idx.get(row["year_month"])
                ai = asp_to_idx.get(row["canonical_aspect"])
                if mi is None or ai is None:
                    continue
                score_val = row.get(score_col, row.get("norm_score"))
                if pd.notna(score_val) and row["aspect_mask"]:
                    score_mat[mi, ai] = float(score_val)
                    mask_mat[mi, ai] = 1.0
                if row.get("is_warmup", False):
                    warmup_vec[mi] = True

            # Generate sliding windows with stride=1 (shift by 1 month each step)
            for start in range(0, len(months) - seq_len + 1, stride):
                end = start + seq_len

                scores_window = score_mat[start:end]      # [seq_len, 9]
                masks_window = mask_mat[start:end]         # [seq_len, 9]

                # Input: concatenate scores and masks → [seq_len, 18].
                # The model receives both the scores (0-filled where missing) and
                # the binary masks so it can distinguish "score=0" from "unobserved".
                input_tensor = np.concatenate(
                    [scores_window, masks_window], axis=1
                )

                # Target: reconstruct only the 9 aspect scores (not the masks)
                target_tensor = scores_window.copy()

                # Target mask: only penalise observed cells in the loss.
                # Warm-up months are also masked because early sparse-history
                # months have unreliable sentiment estimates.
                target_mask = masks_window.copy()
                if exclude_warmup_targets:
                    for t in range(seq_len):
                        if warmup_vec[start + t]:
                            target_mask[t, :] = 0.0

                # Skip windows with no observable target cells (no gradient signal)
                if target_mask.sum() == 0:
                    continue

                # window_end and last_month are the same value -- kept for
                # backward compatibility with earlier scoring code
                meta = {
                    "parent_asin": asin,
                    "window_start": months[start],
                    "window_end": months[end - 1],
                    "last_month": months[end - 1],
                    "n_observed": int(target_mask.sum()),
                }

                self.windows.append((
                    torch.tensor(input_tensor, dtype=torch.float32),
                    torch.tensor(target_tensor, dtype=torch.float32),
                    torch.tensor(target_mask, dtype=torch.float32),
                    meta,
                ))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int):
        inp, target, mask, meta = self.windows[idx]
        return inp, target, mask, meta


def collate_fn(batch):
    """Custom collate that handles the metadata dicts.

    Default PyTorch collate can't stack dicts, so we separate tensors
    (which get stacked) from metadata dicts (which stay as a list).
    """
    inputs = torch.stack([b[0] for b in batch])
    targets = torch.stack([b[1] for b in batch])
    masks = torch.stack([b[2] for b in batch])
    metas = [b[3] for b in batch]
    return inputs, targets, masks, metas


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class LSTMAutoencoder(nn.Module):
    """LSTM Autoencoder for multivariate time series anomaly detection.

    Architecture:
        Encoder: LSTM(18 → hidden=32) → Linear(32 → latent=8) → ReLU
        Decoder: Linear(8 → 32) → LSTM(32 → 32) → Linear(32 → 9)
    """

    def __init__(
        self,
        input_dim: int = 18,
        output_dim: int = 9,
        hidden_dim: int = 32,
        latent_dim: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # Encoder
        self.encoder_lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            dropout=0.0,  # no dropout with 1 layer
        )
        self.encoder_dropout = nn.Dropout(dropout)
        self.encoder_to_latent = nn.Linear(hidden_dim, latent_dim)

        # Decoder
        self.latent_to_decoder = nn.Linear(latent_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            dropout=0.0,
        )
        self.decoder_dropout = nn.Dropout(dropout)
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : [batch, seq_len, 18] input tensor.

        Returns
        -------
        [batch, seq_len, 9] reconstructed aspect scores.
        """
        batch_size, seq_len, _ = x.shape

        # Encode: run LSTM over the full sequence, take final hidden state
        # as a fixed-length summary of the entire input window
        _, (h_n, _) = self.encoder_lstm(x)
        # h_n: [1, batch, hidden] -> squeeze to [batch, hidden]
        h = self.encoder_dropout(h_n.squeeze(0))
        # Project to tight latent bottleneck (forces information compression)
        latent = torch.relu(self.encoder_to_latent(h))  # [batch, latent=8]

        # Decode: expand the single latent vector back to a full sequence.
        # The latent is repeated seq_len times so the decoder LSTM can
        # reconstruct each timestep from the same compressed representation.
        decoder_input = torch.relu(self.latent_to_decoder(latent))  # [batch, hidden]
        decoder_input = decoder_input.unsqueeze(1).repeat(1, seq_len, 1)  # [batch, seq_len, hidden]

        decoder_out, _ = self.decoder_lstm(decoder_input)  # [batch, seq_len, hidden]
        decoder_out = self.decoder_dropout(decoder_out)
        output = self.output_layer(decoder_out)  # [batch, seq_len, 9]

        return output


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def masked_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Masked MSE loss — only penalizes observed cells.

    Averages per-aspect first (so rare aspects aren't dominated by common ones),
    then averages across aspects.

    Parameters
    ----------
    pred : [batch, seq_len, 9]
    target : [batch, seq_len, 9]
    mask : [batch, seq_len, 9] (1.0 = observed, 0.0 = masked)
    """
    squared_error = (pred - target) ** 2 * mask

    # Two-stage averaging to prevent common aspects from dominating the loss:
    # 1. Average MSE within each aspect (across batch and time)
    # 2. Average across aspects (only those with observations)
    aspect_counts = mask.sum(dim=(0, 1))  # [9] — total observed cells per aspect
    aspect_mse = squared_error.sum(dim=(0, 1)) / aspect_counts.clamp(min=1)  # [9]

    # Only include aspects that had at least one observation in this batch
    active_aspects = (aspect_counts > 0).float()
    if active_aspects.sum() == 0:
        return torch.tensor(0.0, device=pred.device, requires_grad=True)

    return (aspect_mse * active_aspects).sum() / active_aspects.sum()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model(
    model: LSTMAutoencoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 100,
    patience: int = 8,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    grad_clip: float = 1.0,
    device: str = "cuda",
) -> dict:
    """Train the LSTM-AE with early stopping.

    Returns dict with train_losses, val_losses, best_epoch.
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        # --- Train ---
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for inputs, targets, masks, _ in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            preds = model(inputs)
            loss = masked_mse_loss(preds, targets, masks)
            loss.backward()

            # Clip gradients to prevent LSTM gradient explosion
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        avg_train_loss = epoch_loss / max(n_batches, 1)
        train_losses.append(avg_train_loss)

        # --- Validate ---
        model.eval()
        val_loss = 0.0
        n_val = 0
        with torch.inference_mode():
            for inputs, targets, masks, _ in val_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                masks = masks.to(device)

                preds = model(inputs)
                loss = masked_mse_loss(preds, targets, masks)
                val_loss += loss.item()
                n_val += 1

        avg_val_loss = val_loss / max(n_val, 1)
        val_losses.append(avg_val_loss)

        # --- Early stopping ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch - best_epoch >= patience:
            break

    # Restore best model. State was cloned to CPU during training to avoid
    # holding GPU memory references for the entire training loop.
    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.to(device)

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "epochs_trained": len(train_losses),
    }


# ---------------------------------------------------------------------------
# Anomaly scoring
# ---------------------------------------------------------------------------

def score_anomalies(
    model: LSTMAutoencoder,
    dataset: SentimentWindowDataset,
    threshold: Optional[float] = None,
    device: str = "cuda",
    batch_size: int = 256,
) -> pd.DataFrame:
    """Score each window by last-timestep reconstruction error.

    Parameters
    ----------
    model : Trained LSTMAutoencoder.
    dataset : SentimentWindowDataset to score.
    threshold : Anomaly threshold. If None, uses 95th percentile of scores.
    device : torch device.
    batch_size : Batch size for inference.

    Returns
    -------
    DataFrame with [parent_asin, last_month, recon_error, is_anomaly].
    """
    model = model.to(device)
    model.eval()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    all_scores = []
    all_metas = []

    with torch.inference_mode():
        for inputs, targets, masks, metas in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            masks = masks.to(device)

            preds = model(inputs)

            # Window-level scoring: compute mean-masked-error at each of the
            # last 3 timesteps, then take the MAX across them. This catches
            # single-aspect shifts that may peak 1-2 months before the window
            # end. (GPT/Gemini consensus: last-step-only misses these.)
            n_score_steps = min(3, preds.shape[1])
            step_errors = []
            for t in range(-n_score_steps, 0):
                t_pred = preds[:, t, :]       # [batch, 9]
                t_target = targets[:, t, :]   # [batch, 9]
                t_mask = masks[:, t, :]       # [batch, 9]
                sq_err = (t_pred - t_target) ** 2 * t_mask
                # Average over observed aspects at this timestep
                n_obs = t_mask.sum(dim=1).clamp(min=1)
                step_errors.append(sq_err.sum(dim=1) / n_obs)

            # Take the worst (max) error across the scored timesteps
            stacked = torch.stack(step_errors, dim=1)  # [batch, n_score_steps]
            sample_error = stacked.max(dim=1).values    # [batch]

            all_scores.extend(sample_error.cpu().numpy().tolist())
            all_metas.extend(metas)

    scores = np.array(all_scores)

    if threshold is None:
        threshold = float(np.percentile(scores, 95))

    results = []
    for i, meta in enumerate(all_metas):
        results.append({
            "parent_asin": meta["parent_asin"],
            "last_month": meta["last_month"],
            "recon_error": scores[i],
            "is_anomaly": scores[i] > threshold,
            "threshold": threshold,
        })

    return pd.DataFrame(results)
