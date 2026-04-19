"""Captum Integrated Gradients token-level attribution for PyABSA APC.

Runs Layer Integrated Gradients over the underlying transformer's embedding
layer so we can surface *which tokens* in a review drove the predicted
aspect-polarity label. Complements the aspect-delta ranking (coarse-grained,
post-hoc) with a gradient-based, token-level explanation (fine-grained,
model-intrinsic) per the WM9B7 AIDL interpretability criterion.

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
- PyABSA wraps a HuggingFace transformer with a custom aspect-boundary tagging
  scheme. Captum attributes the transformer inputs (token embeddings), not any
  downstream PyABSA bookkeeping. That is the correct target for token-level
  interpretability but it will NOT surface the learned aspect marker tokens as
  "important" in the visual heatmap (they're model scaffolding, not content).
- Requires CUDA for practical runtime on a typical review (50 IG steps
  × full-sequence forward). CPU fallback works but is ~20\u00d7 slower.
- PyABSA 2.x internals are not a stable public API; if an upgrade breaks
  ``classifier.model`` / ``classifier.tokenizer`` accessors, this module will
  raise ``AttributeError`` at import time of the classifier.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["compute_attributions", "render_heatmap"]


_LABEL_NAMES = ("negative", "neutral", "positive")


def _get_pyabsa_internals(checkpoint: str = "english") -> tuple[Any, Any, Any]:
    """Load PyABSA classifier and extract the underlying HF model + tokenizer."""
    from pyabsa import AspectPolarityClassification as APC  # type: ignore[import]

    clf = APC.SentimentClassifier(checkpoint, auto_device=True)

    # PyABSA 2.x exposes the wrapped model as `.model` and tokenizer as `.tokenizer`.
    # These are not part of a documented public API, so guard with clear errors.
    model = getattr(clf, "model", None)
    tokenizer = getattr(clf, "tokenizer", None)
    if model is None or tokenizer is None:
        raise AttributeError(
            "Could not locate model/tokenizer on PyABSA classifier. "
            "This module targets PyABSA 2.x internals and may need updating "
            "for the installed version."
        )
    return clf, model, tokenizer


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
        Raw review text.
    aspect : str
        Aspect keyword present in ``text`` (e.g. ``"battery"``). The keyword is
        wrapped with PyABSA's ``[B-ASP]...[E-ASP]`` boundary tags before
        tokenisation, mirroring how the classifier is normally called.
    target_label : int | None
        Label index to attribute against: 0=negative, 1=neutral, 2=positive.
        If ``None`` (default) the model's predicted class is used.
    checkpoint : str
        PyABSA checkpoint name. ``"english"`` = FAST-LSA-T-V2 (project default).
    n_steps : int
        Number of IG interpolation steps. 50 is the Sundararajan et al. default.
    device : str | None
        ``"cuda"``, ``"cpu"``, or ``None`` to auto-detect.

    Returns
    -------
    dict with keys:
        - ``tokens``: list[str] of word-piece tokens (from the tokenizer).
        - ``scores``: list[float] of per-token attribution (signed, normalised
          to [-1, 1] by max absolute magnitude).
        - ``predicted_label``: "negative" | "neutral" | "positive".
        - ``confidence``: softmax probability of the predicted label.
        - ``target_label``: the label index attribution was computed against.
    """
    import torch  # type: ignore[import]
    from captum.attr import LayerIntegratedGradients  # type: ignore[import]

    _, model, tokenizer = _get_pyabsa_internals(checkpoint)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    # Inject PyABSA aspect boundary tags so the tokenised sequence matches the
    # distribution the classifier was trained on. Replace only the first match.
    tagged = text.replace(aspect, f"[B-ASP]{aspect}[E-ASP]", 1)
    enc = tokenizer(tagged, return_tensors="pt", truncation=True, max_length=512)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    def forward_fn(ids: "torch.Tensor") -> "torch.Tensor":
        out = model(input_ids=ids, attention_mask=attention_mask)
        # transformers models return ModelOutput with .logits, or a tuple
        return out.logits if hasattr(out, "logits") else out[0]

    with torch.no_grad():
        logits = forward_fn(input_ids)
    predicted = int(logits.argmax(dim=-1).item())
    probs = torch.softmax(logits.squeeze(0), dim=-1)
    target = int(target_label) if target_label is not None else predicted

    # LayerIntegratedGradients over the embedding layer. The zeroed-embedding
    # baseline is conventional for text classification; an alternative is to
    # use the `[PAD]` / `<pad>` token embedding as the baseline, which gives
    # smoother attributions — toggle by passing baselines= the pad token ids.
    lig = LayerIntegratedGradients(forward_fn, model.get_input_embeddings())
    attributions = lig.attribute(
        inputs=input_ids,
        baselines=torch.zeros_like(input_ids),
        target=target,
        n_steps=n_steps,
    )

    # Reduce embedding dim \u2192 signed per-token score; then normalise.
    token_attrs = attributions.sum(dim=-1).squeeze(0)
    max_abs = float(token_attrs.abs().max().item()) or 1.0
    scores = (token_attrs / max_abs).detach().cpu().tolist()
    tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0).tolist())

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
