# Branch Comparison: ABSA Phase 1

> Alex's branch (`alexs-branch`) vs Dilara's branch (`feature/absa-phase1`)
> Reviewed by: Claude Opus 4.6, GPT 5.4, Gemini 3.1 Pro
> Date: 3 April 2026

---

## Purpose

Both branches implement Phase 1 (Aspect-Based Sentiment Analysis) independently. This document compares the approaches so the team can decide what to keep, merge, or discard before moving to Phase 2.

---

## Side-by-Side Comparison

| Dimension | Alex (`alexs-branch`) | Dilara (`feature/absa-phase1`) |
|-----------|----------------------|-------------------------------|
| **DL Model** | FAST-LSA-T-V2 APC (DeBERTa-v3-base) -- running on CUDA, HF fallback available with BF16 | FAST-LCF-ATEPC (joint extraction + classification), multilingual checkpoint |
| **ML Baseline** | TF-IDF word+char (10K+5K features) + LR pair classifier | TF-IDF (50K features, unigrams+bigrams) + LR |
| **Stretch Goal** | None | Qwen2.5-7B via Ollama (zero-shot LLM extraction) |
| **Aspect Count** | 9 (battery, camera, display, software, build, performance, connectivity, audio, charging) | 8 (battery, camera, display, software, build_quality, 5g, fingerprint, speaker) |
| **Aspect Detection** | Regex longest-match-first on synonym dict, dedup to first mention | Substring matching on keyword lists |
| **Text Input** | `review_text_combined` (title + body), sentence-level context (±1 neighbor via NLTK) | Sentence-level, truncated at 1500 chars to keep within BERT's 512-token window |
| **Preprocessing** | Uses Phase 0 clean parquet directly | 8-stage cleaning pipeline in her own EDA notebook |
| **Gold Labels** | Star-rating proxy (130 reviews evaluated) | Star-rating proxy (planned 400+ manual annotation, not done yet) |
| **Inference Scope** | Full corpus: 146,669 reviews, all 331 dense products | Case study ASINs only initially; full corpus deferred |
| **Source Modules** | Fully implemented `pyabsa_runner.py` (359 lines) + `tfidf_baseline.py` (335 lines) | Stubs with `NotImplementedError`; all logic lives in notebook |
| **Model Artifacts** | Saved: TF-IDF+LR to `models/absa/tfidf_lr/` with SHA256 integrity, PyABSA checkpoints via Git LFS | Saved: `tfidf_lr_asc.joblib` (2.9 MB sklearn pipeline) |
| **Results** | `results/absa/metrics.json` + 5 PNGs | 3 PNGs (data overview, confusion matrix, model comparison) |
| **DL Macro F1** | **0.883** CV (PyABSA APC, 203 gold triplets, 5-fold CV) | Not yet computed |
| **ML Macro F1** | 0.314 (43 test triplets, human-corrected labels) | ~0.34 (val set during grid search) |

---

## What Dilara Does That We Should Consider

### 1. Sentence-Level Truncation (Strong idea)

Dilara truncates reviews at sentence boundaries to 1500 chars, keeping within BERT's 512-token window without cutting mid-sentence. Our approach passes the full combined text, which the HF pipeline silently truncates at 512 tokens. For long reviews, this means we may lose the end of the review entirely. For PyABSA (if we fix it), the `$T$` tags could be truncated away.

**Multi-model consensus:** Sentence-level processing is better for aspect-sentiment pairing because it narrows the context to the sentence containing the aspect. This addresses Gemini's concern about our 80-char window being too small (because you'd pass the full sentence instead).

**Recommendation:** Adopt sentence-level aspect detection in a future iteration. For now, increasing the aspect window from 80 to 200+ chars is a simpler fix.

### 2. Joint Extraction + Classification (ATEPC)

Dilara uses FAST-LCF-ATEPC which does both Aspect Term Extraction and Aspect Polarity Classification jointly. This means the model can discover aspect terms that aren't in the synonym dictionary. Our approach requires the synonym dictionary to find aspects first, then classifies sentiment separately.

**Multi-model consensus:** ATEPC is more powerful in theory, but the multilingual checkpoint was trained on restaurant/laptop data and may hallucinate smartphone aspects. The synonym dictionary approach is more controllable and interpretable for a deadline project.

**Recommendation:** Keep our synonym-based approach for the submission. Note ATEPC as a future improvement in the report.

### 3. Fingerprint and 5G as Separate Aspects

Dilara tracks "fingerprint" (biometric unlock) and "5g" (connectivity generation) as standalone aspects. We fold fingerprint into "build" and 5g into "connectivity".

**Multi-model consensus:** "Fingerprint" is a legitimate user-experience aspect that might drift independently (e.g., if a software update breaks the fingerprint sensor). "5G" is more binary (has it or doesn't) and less sentiment-bearing.

**Recommendation:** Consider adding "fingerprint" as a 10th aspect if coverage data supports it. Keep "5g" under "connectivity".

### 4. Planned 400+ Manual Annotation Protocol

Dilara has a documented plan for 400+ manual (review, aspect, sentiment) triplets with a suggested Qwen2.5-7B pre-labelling workflow to save time. We have not started manual annotation either, but her protocol is more detailed.

**Recommendation:** Adopt her annotation protocol structure. The suggested minimum of 50 per aspect is sound.

---

## What Our Branch Does Better

### 1. Full Corpus Inference (Done)

We have run inference on all 146,669 dense-product reviews for both models. Dilara has only run on case study ASINs. Phase 2 requires full-corpus results.

**Impact:** Our branch is immediately ready for Phase 2 aggregation. Dilara's would need a full inference pass first.

### 2. Modular Source Code

Our ABSA logic lives in proper Python modules (`pyabsa_runner.py`, `tfidf_baseline.py`) that are importable, testable, and reusable. Dilara's logic is entirely in the notebook with source modules containing only `NotImplementedError` stubs.

**Impact:** Phase 2 and Phase 3 notebooks can `from src.absa import ...` and reuse our code. Dilara's approach would require copy-pasting from notebook cells.

### 3. Model Integrity Checks

Our TF-IDF+LR save/load includes SHA256 checksums, path containment validation, and symlink rejection. This prevents silent model corruption.

### 4. Aspect Taxonomy Coverage

9 aspects (vs 8) with "charging" as a dedicated aspect. Charging behaviour is a frequent review topic and could drift independently (e.g., after a USB-C standard change or charger recall).

### 5. Longer Synonym Lists with Overlap Prevention

Our synonym dictionary has more entries per aspect and uses longest-match-first regex to prevent overlaps. Dilara's substring matching is simpler but prone to false positives (e.g., "5g" matching in "long" if not careful with boundaries).

---

## Multi-Model Consensus: Which Decisions Are Stronger?

| Decision | Stronger Approach | Why |
|----------|------------------|-----|
| Aspect detection method | **Alex** (regex + longest-match) | Dilara's substring matching has no word boundary checks |
| Text input strategy | **Both** (Alex adopted sentence-level) | Alex now uses ±1 sentence context via NLTK, similar to Dilara's approach |
| DL model choice | **Draw** | Both use PyABSA variants; both fall back to simpler models |
| ML baseline architecture | **Draw** | Both have the same fundamental limitation (can't link sentiment to aspect) |
| Source code modularity | **Alex** (proper modules) | Importable, testable, maintainable |
| Inference completeness | **Alex** (full corpus done) | Phase 2 ready |
| Annotation planning | **Dilara** (more detailed protocol) | Better documented, includes pre-labelling workflow |
| Aspect taxonomy | **Alex** (9 vs 8, charging included) | Better coverage of review topics |
| Output schema | **Alex** (more complete) | Includes review_pk, confidence, source_model |

---

## Outcome: Alex's Branch Selected as Canonical Phase 1

**Decision date:** 3 April 2026 | **Reviewed by:** Claude Opus 4.6, GPT 5.4, Gemini 3.1 Pro

### What was adopted from each branch

| Improvement | Origin | Status |
|-------------|--------|--------|
| Sentence-level context extraction | Dilara (idea), Alex (implementation via NLTK ±1 sentence) | **DONE** |
| Annotation protocol structure | Dilara (design) | **DONE** (216 labels, single annotator) |
| Full corpus inference + modular source code | Alex | **DONE** |
| PyABSA APC on CUDA with DeBERTa patch | Alex | **DONE** |
| GPU batched inference + fprint suppression | Alex | **DONE** |
| Eval split fix (same test set for both models) | Multi-model review finding | **DONE** |
| Review scaffold export for Phase 2 | Multi-model review recommendation | **DONE** |

### What was NOT adopted

| Idea | Origin | Reason |
|------|--------|--------|
| ATEPC joint extraction | Dilara | Too complex for deadline; synonym dict is sufficient |
| Qwen2.5-7B via Ollama | Dilara | Not worth pipeline complexity; useful only for pre-annotation |
| Fingerprint as 10th aspect | Dilara | Insufficient coverage in data |
| 400+ label expansion | Dilara | 216 labels with human correction achieved 0.883 CV F1 |

### Final Phase 1 Metrics (human-corrected labels)

| Metric | DL (PyABSA APC) | ML (TF-IDF+LR) |
|--------|-----------------|-----------------|
| CV Macro F1 | **0.883** [0.826, 0.934] | 0.275 [0.219, 0.332] |
| Spearman rho | 0.478 (p=0.008) | -- |
| Eval set | 43 test triplets | 43 (same) |

### Phase 2 Downstream Contract

- Filter `review_aspect_sentiment.parquet` to `source_model == "pyabsa_apc"` only
- Use `review_scaffold.parquet` (146,669 reviews) as the full-review denominator
- Do NOT mix DL and LR signals (`sentiment_score` semantics differ)
- 9-aspect taxonomy is frozen for all downstream work

### For the Report

- PyABSA APC is a true ABSA model (aspect-aware via [B-ASP] tags), not a generic sentiment classifier
- TF-IDF baseline's architectural limitation (can't link sentiment to specific aspects) partially explains its lower F1
- Single-annotator limitation acknowledged; inter-annotator agreement not computed

---

## Appendix: Dilara's Commit History

```
feature/absa-phase1 branch
- EDA notebook with 8-stage cleaning pipeline
- 01_absa.ipynb with TF-IDF + PyABSA ATEPC integration
- PyABSA results CSV (38 sample rows from case study ASINs)
- 3 result visualizations
- Project direction and action plan documents
- Requirements: pyabsa==2.4.2, transformers>=4.30, captum, ruptures
```

---

## Appendix: Key File Locations

| What | Alex's Branch | Dilara's Branch |
|------|--------------|-----------------|
| ABSA notebook | `notebooks/01_absa.ipynb` | `notebooks/01_absa.ipynb` |
| PyABSA wrapper | `src/absa/pyabsa_runner.py` | (notebook-only) |
| TF-IDF baseline | `src/absa/tfidf_baseline.py` | (notebook-only) |
| Saved TF-IDF model | `models/absa/tfidf_lr/` | `models/tfidf_lr_asc.joblib` |
| Results | `results/absa/` | `results/` |
| Project direction | `SENTINELDRIFT_PROJECT_DIRECTION.md` | `SENTINELDRIFT_PROJECT_DIRECTION.md` + action plan |
