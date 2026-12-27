# BFFM-XGB: machine learning for shorter Big Five assessments

## Imago by [Superfive](https://superfive.co)

Imago estimates scores on the 50-item IPIP Big-Five Factor Markers questionnaire
from the 20-item Mini-IPIP, Imago Adaptive 25 or all 50 responses. One ONNX file scores all three.
The [standalone release](docs/imago-release.md) includes the questionnaires,
norms and scoring examples for Python and TypeScript.

| Task | Command |
| --- | --- |
| Package an accepted run in `output/imago/` | `make package-imago` |
| Check the model, documents and examples | `make verify-imago` |
| Preview the ten files for `slowworks/imago` offline | `make preview-hf-imago` |
| Train one new candidate | `make all-imago` |
| Inspect or resume training | `make status-imago` or `make resume-imago` |

See [training Imago on a Mac](docs/imago.md) for setup and study design.
The latest study report is in `reports/latest/REPORT.md`. Packaging uses the
last passing study in `reports/accepted/`. [Release candidates](docs/imago-release.md#review-a-release-candidate)
can be previewed offline. Publication requires a matching public final tag and an
explicit [upload command](docs/imago-release.md#publish-only-when-ready).

Plain `make all` continues to train the three research variants, `reference`,
`ablation_none` and `ablation_focused`. Imago has its own training and release commands.

## Historical reference release

Open-source pipeline for training XGBoost quantile regression models that predict Big Five personality scores from partial questionnaire responses. Trained on 422k of [~603k respondents](https://openpsychometrics.org/_rawdata) (a seed-locked 70/15/15 split) from the [IPIP-BFFM](https://ipip.ori.org/newBigFive5broadKey.htm) dataset with sparsity augmentation, the 15 predictors inside the exported ONNX file (5 domains x 3 quantiles) produce percentile scores with empirical 90% prediction intervals from as few as 20 items (validated to ~90% coverage at the 20-item operating point; no post-hoc width adjustment is applied).

**What's here:**
- **Models** — Pre-trained ONNX models, public domain, on [HuggingFace](https://huggingface.co/shawnprice/bffm-xgb)
- **Pipeline** — Reproducible end-to-end training: data download through ONNX export and publication figures
- **Inference packages** — Python and TypeScript libraries for running predictions
- **Live demo** — [big5.shawnprice.com](https://big5.shawnprice.com/)

### Comparison with the Mini-IPIP

The [Mini-IPIP](https://ipip.ori.org/MiniIPIPTable.htm) is the standard short personality test in psychology research (Donnellan et al., 2006). Both approaches use 20 items (4 per domain) to recover the full 50-item IPIP-BFFM scale scores. All *r* values are Pearson correlations with the full 50-item scale on the held-out `canonical_v1` test split (the test rows in the data counts in [docs/research.md](docs/research.md#data)). "Overall *r*" is a respondent-pooled correlation across all five domains' stacked percentile vectors (numerically ≈ the mean of the per-domain *r*).

<!-- BEGIN GENERATED: comparison-table -->
|                              | Mini-IPIP (averaging)  | BFFM-XGB-20 (XGBoost)       |
| ---------------------------- | ---------------------- | --------------------------- |
| **Items**                    | 20 (4 per domain)      | 20 (4 per domain)           |
| **Item selection**           | Expert-curated brevity | Top-4 by within-domain *r*  |
| **Scoring**                  | Simple scale averaging | XGBoost quantile regression |
| **Overall *r***              | .907                   | **.928**                    |
| **MAE (percentile pts)**     | 9.2                    | **8.1**                     |
| **90% prediction intervals** | —                      | ✓ (89.5% coverage)          |
<!-- END GENERATED: comparison-table -->

The BFFM-XGB-20 figures in the table above are the **fixed, pre-specified domain-balanced 20-item form** — the top-4 items per domain — which is the deployed web form, not a post-hoc best-of-grid selection. Evaluated instead under *random* balanced 20-item masking (the random-balanced row below), the model's general partial-response accuracy is lower. Empirical 90%-PI coverage and the paired recovery *r* at each operating point:

<!-- BEGIN GENERATED: coverage-by-regime -->
- **Deployed 20-item form (fixed top-4 per domain):** 89.5% empirical coverage (*r* = 0.93) — slightly under the nominal 90% by design.
- **Random balanced 20-item masking:** 89.8% empirical coverage (*r* = 0.911).
- **Full 50 items (self-recovery):** 92.6% empirical coverage (*r* = 0.9997).
<!-- END GENERATED: coverage-by-regime -->

Sparse-20 headline metrics are computed on a single fixed balanced mask (RNG seed 42); the reported bootstrap CI reflects respondent-sampling variance only and does not include mask-selection variance (stage-07 training averages over multiple masks).

**Per-domain accuracy at *K* = 20:**

<!-- BEGIN GENERATED: per-domain-k20 -->
| Domain                | Mini-IPIP *α* (reported) | Mini-IPIP *r* (averaging) | BFFM-XGB-20 *r* (XGBoost) |
| --------------------- | ------------------------ | ------------------------- | ------------------------- |
| Extraversion          | .77                      | .938          | **.947**        |
| Agreeableness         | .70                      | .912          | **.920**        |
| Conscientiousness     | .69                      | .910          | **.921**        |
| Emotional Stability   | .68                      | .930          | **.938**        |
| Intellect/Imagination | .65                      | .842          | **.912**        |
<!-- END GENERATED: per-domain-k20 -->

The Mini-IPIP *α* column reports the published Donnellan et al. (2006) reliabilities, not values computed on this sample — so it is not directly comparable to the same-sample recovery *r* columns (the repo's own OSPP-train Mini-IPIP alpha differ and are in `reliability.json`). The two recovery-*r* columns also use **different item sets**: the Mini-IPIP-*r* column scores the four expert-curated Mini-IPIP items per domain (simple averaging), while the BFFM-XGB-20 column scores the top-4-by-*r* items (XGBoost). So the column-to-column gap reflects *both* scoring method and item selection — not the item set held fixed. The scoring-only vs selection-only decomposition is below.

With only 15 items and XGBoost scoring (3 per domain), BFFM-XGB matches the overall recovery of the 20-item simple-averaging Mini-IPIP (the Mini-IPIP **Overall *r*** in the table above) — fewer items, though the comparison also differs in scoring method and item set. The 15-item figure and the full per-*K* curve are in [NOTES.md](notes/NOTES.md) and `artifacts/variants/reference/ml_vs_averaging_comparison.json`.

The 20-item gain combines two levers: the **scoring method** (XGBoost vs simple averaging) and the **item set** (top-4-by-*r* vs the expert-curated Mini-IPIP items). Holding the item set fixed (the domain-balanced top-4), the scoring lever alone accounts for the gains below; the remainder is item selection.

<!-- BEGIN GENERATED: decomposition -->
- **Scoring lever (item set held fixed):** XGBoost scoring alone adds roughly +0.004 to +0.008 *r* per domain over averaging (about +0.006 overall, bootstrap 95% CI [+0.0062, +0.0065]).
- **Selection lever:** the remainder of the 20-item gain is item selection (top-4-by-*r* vs the expert-curated Mini-IPIP items); for Emotional Stability the Mini-IPIP items scored with XGBoost slightly *beat* the top-4-by-*r* selection (scoring, not selection).
<!-- END GENERATED: decomposition -->

See the per-domain decomposition in [NOTES.md](notes/NOTES.md) and `artifacts/variants/reference/ml_vs_averaging_comparison.json`.

## Quick Start

| Language   | Directory                    | Install                                      | Docs                                          |
| ---------- | ---------------------------- | -------------------------------------------- | --------------------------------------------- |
| Python     | [`python/`](python/)         | `pip install onnxruntime numpy scipy pytest` | [Inference guide](docs/inference.md)          |
| TypeScript | [`typescript/`](typescript/) | `npm ci`                                     | [Inference guide](docs/inference.md)          |

Give it answers (1–5 scale, reverse-scored), get percentiles with 90% prediction intervals. See [docs/inference.md](docs/inference.md) for full code examples.

## Reproduce

```bash
make setup     # Python (uv sync), TypeScript, and web dependencies
make all  # Reproduce the earlier multi-variant study
make test      # All tests: lib, inference, and web
make lint      # Lint (ruff)
make typecheck # Static type check (basedpyright, standard mode)
```

See [docs/pipeline.md](docs/pipeline.md) for pipeline stages, training variants, hyperparameter tuning, and research evaluation.

## Directory Structure

```
bffm-xgb/
├── artifacts/          Pipeline artifacts and static reference data
├── configs/            YAML training configurations (reference + ablation variants)
├── data/               Downloaded and processed data (gitignored)
├── docs/               Documentation (inference, pipeline, research, infrastructure)
├── figures/            Generated publication figures (gitignored, regenerable)
├── infra/              Terraform configs for AWS CPU/GPU instances
├── lib/                Shared Python library
├── models/             Trained model checkpoints (gitignored)
├── notes/              Research notes (auto-generated data sections)
├── output/             Exported ONNX models by variant (reference/, ablation_*/)
├── pipeline/           Numbered pipeline scripts (01 through 13)
├── python/             Python inference package with tests
├── scripts/            Pipeline utilities (research summary, notes, provenance, backup, deployment)
├── templates/          Jinja2 templates for generated outputs
├── tests/              Unit tests for lib/ modules (pytest)
├── typescript/         TypeScript inference package with tests (vitest)
├── web/                React + Hono web assessment app (deployed to HuggingFace Spaces)
├── .env.example        Template for HF_TOKEN (required for `make upload-hf`)
├── .gitignore
├── LICENSE.md          MIT License
├── Makefile            Orchestrates the full pipeline
├── NOTICES.md          Third-party attributions (CC0, IPIP, OSPP)
├── pyproject.toml      Project metadata, dependencies, and tool config (ruff, basedpyright, pytest)
├── uv.lock             Locked, hashed dependency versions (uv)
├── .python-version     Pinned Python (uv)
└── README.md           This file
```

## Documentation

- [**Inference Guide**](docs/inference.md) — Python/TypeScript usage, code examples, reverse-scoring
- [**Pipeline Guide**](docs/pipeline.md) — Full reproduction, pipeline stages, training, research evaluation
- [**Research Notes**](docs/research.md) — Model architecture, sparsity augmentation, norms, data, limitations
- [**Infrastructure Guide**](docs/infrastructure.md) — AWS remote training (CPU/GPU, spot/on-demand)
- [**Web App**](web/README.md) — React + Hono assessment app
- [**Model Cards**](output/README.md) — ONNX model details and provenance
- [**NOTES.md**](notes/NOTES.md) — Auto-generated research notes with cross-variant evaluation data

## Limitations

- Norms are derived from self-selected online respondents (OSPP); they may not represent the general population
- Models are trained on English-language IPIP items only
- **No demographic-subgroup or measurement-invariance analysis** has been performed; accuracy may vary by gender, age, or region
- **No external / out-of-distribution validation:** every reported number is on a held-out split of the *same* OSPP dataset, so these are *score-recovery* metrics (recovering the full-scale score from a subset of its own items), not external-trait validity
- The deployed 20-item Emotional Stability subscale is composed entirely of reverse-keyed items, so it is more sensitive to acquiescence (yea-saying) and careless responding than the full 50-item assessment; the other four short-form domains mix keyed directions
- Accuracy degrades with fewer items; 20 items is the recommended minimum for reliable scoring
- **Not validated for clinical diagnosis or high-stakes selection**

## License

[MIT](LICENSE.md). See [NOTICES.md](NOTICES.md) for third-party attributions.
