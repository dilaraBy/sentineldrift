"""Run Captum IG on the three demo reviews and dump the per-token scores
as JSON for the presentation tutorial slide.

Output: results/explainability/ig_demo_tokens.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.explain.captum_ig import compute_attributions

DEMOS = [
    ("The battery dies after only 2 hours. I need to charge it constantly.", "battery"),
    ("The camera is still excellent; photos look great in daylight.",        "camera"),
    ("Software update made everything slower and the phone restarts randomly.", "software"),
]

SPECIAL = {"[CLS]", "[SEP]", "[PAD]", "<s>", "</s>", "<pad>", "[B-ASP]", "[E-ASP]"}


def clean(tokens: list[str], scores: list[float]) -> tuple[list[str], list[float]]:
    keep: list[tuple[str, float]] = []
    for tok, s in zip(tokens, scores):
        if tok in SPECIAL or tok.startswith("["):
            continue
        keep.append((tok, s))
    return [t for t, _ in keep], [s for _, s in keep]


def main() -> None:
    out = []
    for text, aspect in DEMOS:
        attr = compute_attributions(text=text, aspect=aspect, n_steps=50)
        tokens, scores = clean(attr["tokens"], attr["scores"])
        out.append({
            "aspect": aspect,
            "text": text,
            "predicted_label": attr["predicted_label"],
            "confidence": round(attr["confidence"], 3),
            "tokens": tokens,
            "scores": [round(s, 3) for s in scores],
        })
        print(f"{aspect:>10}  ->  {attr['predicted_label']:>8}  "
              f"(p={attr['confidence']:.2f})  "
              f"tokens={len(tokens)}")

    out_path = ROOT / "results" / "explainability" / "ig_demo_tokens.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
