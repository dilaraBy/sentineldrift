"""Captum Integrated Gradients token-level attribution for PyABSA APC.

Runs Layer Integrated Gradients over the underlying transformer's embedding
layer so we can surface *which tokens* in a review drove the predicted
aspect-polarity label. Complements the aspect-delta ranking (coarse-grained,
post-hoc) with a gradient-based, token-level explanation (fine-grained,
model-intrinsic) per the WM9B7 AIDL interpretability criterion.

Implementation notes
--------------------
PyABSA 2.x's FAST-LSA-T-V2 APC head does not accept the standard HuggingFace
``input_ids``/``attention_mask`` kwargs. Its ``forward`` takes a dict of
task-specific tensors (``text_indices`` + several LCF masks) pre-computed from
the tagged review. We therefore:

1. Run ``clf.predict()`` on the ``[B-ASP]aspect[E-ASP]``-tagged review once so
   PyABSA populates its internal inference dataloader with the fully
   pre-processed ``inputs`` dict.
2. Pull the dict out, then re-run the model under
   ``captum.attr.LayerIntegratedGradients`` against the DeBERTa embedding
   layer, holding all LCF masks fixed while LIG interpolates the input
   embeddings from a zero baseline.

This is the standard Layer IG pattern: LIG substitutes embeddings produced by
the target layer, so ``text_indices`` itself never changes — the LCF masks
therefore stay valid and the attribution is well-defined.

Usage
-----
>>> from src.explain.captum_ig import compute_attributions, render_heatmap
>>> out = compute_attributions(
...     text="The battery dies after 2 hours, camera is still excellent.",
...     aspect="battery",
... )
>>> render_heatmap(out, save_to="results/explainability/figures/ig_battery.png")

Limitations
-----------
- PyABSA 2.x internals are not a stable public API; if an upgrade renames
  ``bert4global`` or the ``inputs_cols`` schema, this module will need updating.
- First call pays a ~5-10s checkpoint-load cost. Subsequent calls reuse the
  cached classifier.
- No ground-truth token importance labels exist — attributions are a visual
  sanity check, not a quantitative evaluation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["compute_attributions", "render_heatmap"]


_LABEL_NAMES = ("negative", "neutral", "positive")
_CLF_CACHE: dict[str, Any] = {}


def _get_classifier(checkpoint: str = "english") -> Any:
    """Load (and cache) a PyABSA SentimentClassifier."""
    if checkpoint in _CLF_CACHE:
        return _CLF_CACHE[checkpoint]

    # transformers >=5 removed is_decoder from PreTrainedConfig; PyABSA 2.4.2
    # still reads it directly. Same monkey-patch as src/absa/pyabsa_runner.py —
    # DeBERTa is encoder-only so False is correct.
    try:
        from transformers.models.deberta_v2.configuration_deberta_v2 import (
            DebertaV2Config,
        )
        if not hasattr(DebertaV2Config, "is_decoder"):
            DebertaV2Config.is_decoder = False
    except ImportError:
        pass

    from pyabsa import AspectPolarityClassification as APC  # type: ignore[import]

    clf = APC.SentimentClassifier(checkpoint, auto_device=True)
    _CLF_CACHE[checkpoint] = clf
    return clf


def _extract_inputs(clf: Any) -> tuple[dict, Any]:
    """Pull the fully pre-processed ``inputs`` dict for the single example
    currently held in ``clf.infer_dataloader`` (populated by the most recent
    ``clf.predict(...)`` call). Also returns the raw sample for token decoding.
    """
    import torch  # type: ignore[import]

    dl = clf.infer_dataloader
    if dl is None or len(dl.dataset) == 0:
        raise RuntimeError(
            "PyABSA infer_dataloader is empty. Call clf.predict(tagged_text) first."
        )

    samples = list(iter(dl))
    if len(samples) != 1:
        # Not a hard error — we take the last one — but flag it for visibility.
        pass
    sample = samples[-1]

    inputs_cols = [c for c in clf.config.inputs_cols if c != "polarity"]
    device = clf.config.device
    inputs = {col: sample[col].to(device) for col in inputs_cols}
    return inputs, sample


def compute_attributions(
    text: str,
    aspect: str,
    target_label: int | None = None,
    checkpoint: str = "english",
    n_steps: int = 50,
    device: str | None = None,
) -> dict:
    """Token-level Integrated-Gradients attribution for a (review, aspect) pair.

    Parameters
    ----------
    text : str
        Raw review text. Must contain ``aspect`` as a substring; the first
        occurrence is wrapped with PyABSA's ``[B-ASP]...[E-ASP]`` boundary tags
        to mirror how the classifier is normally called.
    aspect : str
        Aspect keyword present in ``text`` (e.g. ``"battery"``).
    target_label : int | None
        Label index to attribute against: 0=negative, 1=neutral, 2=positive.
        If ``None`` (default) the model's predicted class is used.
    checkpoint : str
        PyABSA checkpoint name. ``"english"`` = FAST-LSA-T-V2 (project default).
    n_steps : int
        Number of IG interpolation steps. 50 is the Sundararajan et al. default.
    device : str | None
        Ignored — PyABSA owns device placement. Kept for API compatibility.

    Returns
    -------
    dict with keys:
        - ``tokens``: list[str] of word-piece tokens (after trimming padding).
        - ``scores``: list[float] of per-token attribution (signed, normalised
          to [-1, 1] by max absolute magnitude).
        - ``predicted_label``: "negative" | "neutral" | "positive".
        - ``confidence``: softmax probability of the predicted label.
        - ``target_label``: the label index attribution was computed against.
    """
    import torch  # type: ignore[import]
    from captum.attr import LayerIntegratedGradients  # type: ignore[import]

    import re

    # Case-insensitive whole-word search so "software" matches "Software update".
    match = re.search(rf"\b{re.escape(aspect)}\b", text, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f"Aspect {aspect!r} not found in text.")
    surface = match.group(0)  # preserve the actual casing in the text

    clf = _get_classifier(checkpoint)

    # Tag aspect boundaries (first occurrence) then force PyABSA to preprocess.
    tagged = text[: match.start()] + f"[B-ASP]{surface}[E-ASP]" + text[match.end():]
    clf.predict(tagged, print_result=False)

    inputs, _ = _extract_inputs(clf)
    text_indices = inputs["text_indices"]  # (1, seq_len) long

    # Single inner model — we handle the 1-model ensemble case; multi-model
    # ensembles would need per-model attribution then averaging, which is out
    # of scope for the demo.
    outer = clf.model
    inner_models = list(getattr(outer, "models", []))
    if len(inner_models) != 1:
        raise NotImplementedError(
            f"Captum IG wrapper only supports single-model ensembles "
            f"(got {len(inner_models)} inner models)."
        )
    inner = inner_models[0]
    embedding_layer = inner.bert4global.get_input_embeddings()
    inner.eval()

    # Predicted label (for default target) + confidence
    with torch.no_grad():
        logits_pred = inner(inputs)["logits"]
    predicted = int(logits_pred.argmax(dim=-1).item())
    probs = torch.softmax(logits_pred.squeeze(0), dim=-1)
    target = int(target_label) if target_label is not None else predicted

    def forward_on_ids(ids: "torch.Tensor") -> "torch.Tensor":
        # LIG substitutes embeddings at the target layer, but calls forward
        # with the original ids. We swap in ids (which will be a single
        # batch-dim tensor) while keeping all LCF masks fixed.
        inputs_local = dict(inputs)
        inputs_local["text_indices"] = ids
        return inner(inputs_local)["logits"]

    lig = LayerIntegratedGradients(forward_on_ids, embedding_layer)
    attributions = lig.attribute(
        inputs=text_indices,
        baselines=torch.zeros_like(text_indices),
        target=target,
        n_steps=n_steps,
        internal_batch_size=4,
    )

    # (1, seq_len, emb_dim) -> (seq_len,)
    token_attrs = attributions.sum(dim=-1).squeeze(0)
    max_abs = float(token_attrs.abs().max().item()) or 1.0
    scores_full = (token_attrs / max_abs).detach().cpu().tolist()
    token_ids = text_indices.squeeze(0).tolist()

    tokenizer = getattr(clf, "tokenizer", None)
    # PyABSA exposes a custom Tokenizer wrapper; unwrap to HF tokenizer if needed.
    hf_tok = getattr(tokenizer, "tokenizer", tokenizer)
    tokens_full = hf_tok.convert_ids_to_tokens(token_ids)

    # Trim trailing padding for display. Pad id = hf_tok.pad_token_id if set.
    pad_id = getattr(hf_tok, "pad_token_id", None)
    if pad_id is not None:
        keep_mask = [tid != pad_id for tid in token_ids]
    else:
        keep_mask = [t not in {"[PAD]", "<pad>"} for t in tokens_full]
    tokens = [t for t, k in zip(tokens_full, keep_mask) if k]
    scores = [s for s, k in zip(scores_full, keep_mask) if k]

    return {
        "tokens": tokens,
        "scores": scores,
        "predicted_label": _LABEL_NAMES[predicted],
        "confidence": float(probs[predicted].item()),
        "target_label": target,
    }


def render_heatmap(
    attribution: dict,
    save_to: str | Path | None = None,
    drop_special_tokens: bool = True,
    figsize: tuple[float, float] = (12.0, 1.6),
) -> Any:
    """Render a token-level attribution heatmap as a matplotlib Figure.

    Positive attributions shade teal (support the predicted label); negative
    shade red (push against it). Special tokens (``[CLS]``, ``[SEP]``, pad,
    boundary markers) are dropped by default so the visual stays focused on
    content tokens.

    If ``save_to`` is given, the figure is written to disk and closed; the
    function returns ``None`` in that case. Otherwise the Figure is returned
    for interactive display in a notebook.
    """
    import matplotlib.pyplot as plt  # type: ignore[import]
    import numpy as np  # type: ignore[import]

    tokens = list(attribution["tokens"])
    scores = list(attribution["scores"])

    if drop_special_tokens:
        keep: list[tuple[str, float]] = []
        special = {"[CLS]", "[SEP]", "[PAD]", "<s>", "</s>", "<pad>",
                   "[B-ASP]", "[E-ASP]"}
        for tok, s in zip(tokens, scores):
            if tok in special or tok.startswith("["):
                continue
            keep.append((tok, s))
        tokens = [t for t, _ in keep]
        scores = [s for _, s in keep]

    if not tokens:
        # Nothing to plot — render a placeholder so the notebook doesn't break.
        tokens = ["(no content tokens)"]
        scores = [0.0]

    fig, ax = plt.subplots(figsize=figsize)
    arr = np.array([scores])
    im = ax.imshow(arr, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=45, ha="right", fontsize=9)
    ax.set_yticks([])
    ax.set_title(
        f"Token attribution \u2014 predicted "
        f"{attribution['predicted_label']} "
        f"(p={attribution['confidence']:.2f})",
        fontsize=10,
    )
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="IG score")
    fig.tight_layout()

    if save_to is not None:
        save_to = Path(save_to)
        save_to.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return None
    return fig
