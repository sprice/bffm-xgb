# Training Imago by Superfive on a Mac

The experiment asks how well a single small ONNX file recovers five ten-item
IPIP-BFFM scores from the [Mini-IPIP](https://ipip.ori.org/MiniIPIPKey.htm).
The 20 prompts and reverse keys live in [the mapping](../artifacts/mini_ipip_mapping.json).
The fourth output follows the longer inventory's Emotional Stability direction,
opposite to Neuroticism. Each person supplies four answers per trait.

For packaging a completed study, see the [release guide](imago-release.md).

## Start the run

Use a Git checkout of this project with Apple command-line tools
(Git and Make), uv, Node.js 22.12+ with npm, and the OpenMP runtime. With
Homebrew the packages are `uv`, `node` and `libomp`. Keep at least 8 GiB
free, preferably more for repeat runs. Plug in the laptop, leave the lid
open, and keep the terminal session open. The Mac uses `caffeinate -i` during
the study. Network access is needed for dependencies and the OSPP download.

From the repository root run

```sh
make all-imago
```

This starts a fresh study every time. Allow several hours or longer, depending on your hardware.
The command installs locked Python dependencies, checks native imports,
builds both JavaScript packages from their lockfiles, runs synthetic runtime
tests, downloads and checks the pinned archive, then runs the research stages.
The runner budgets all logical CPUs and limits concurrent jobs by installed memory.
On a 10-core Mac with 16 GiB, tuning and training fit five traits concurrently
with two XGBoost threads each. Trials stay in sequence so the sampler sees each
result before choosing the next trial. Cross-validation runs one fold at a time
to limit memory use. Large bootstrap samples, simulated respondents and ONNX
batches run in parallel. Downloads and some preparation and export steps may
use fewer cores. Nothing is uploaded.

Keep the checkout, Python environment and tool versions unchanged until completion.
In a second terminal you can inspect progress with

```sh
make status-imago
tail -f .compact/current/run.log
```

After an interruption, use `make resume-imago` in that checkout. It rechecks the
environment, source snapshot and completed outputs. It can reuse completed
Optuna trials, fitted predictors, complete folds and stress-test blocks.
Missing or damaged intermediate predictors, fold scores and stress blocks are
recomputed. Other interrupted stages restart from their beginning. A resumed
search seeds Optuna with 42 plus the completed trial count to avoid replaying
the same startup proposals. The seed is recorded in the trial CSV. A change
to the inputs or completed stage outputs stops recovery. Leave that run intact
for inspection and use `make all-imago` for a separate experiment.

## Read the result

- **reports/latest/REPORT.md** summarizes the last completed evaluation.
- **reports/latest/research-evidence.zip** is the file to bring back for
  analysis. It contains aggregate results, parameters, trial history, figures,
  timings, configuration and checksums. Raw answers, individual simulation
  traces, fitted models and logs stay local.
- **reports/latest/acceptance.json** lists every decision and the actual
  uncompressed graph size in bytes.
- **reports/accepted/** points to the last passing bundle. Copy the directory
  contents together, including `model.onnx` and `config.json`. To try it locally
  from the repository root after a pass, run
  `MODEL_DIR="$PWD/reports/accepted" npm --prefix web run dev`.
- **.compact/current/output/reference/** holds the current candidate even on a
  threshold miss. The links point inside `.compact/`. Preserve their targets.

A threshold miss or failed wrapper check returns a nonzero exit **after**
writing a diagnostic report and keeps the previous passing bundle. A process,
integrity or export error may stop earlier. Check `make status-imago` and the log
before assuming that `reports/latest` belongs to a new attempt.

## What the study holds fixed

Stages 01–05 keep the existing data cleaning, reverse scoring, seed-42
70/15/15 respondent split and train-only norms. The runner compares freshly
computed norms with the historical lock. It also requires the canonical split
signature to match for acceptance. This signature hashes the Parquet files, so
a serialization change can fail the check even with identical respondent IDs.

The [configuration](../configs/imago.yaml) overrides the shared defaults.
Training masks use 30% balanced 10–20, 25% exact Mini-IPIP, 20% balanced
21–35, 15% balanced 36–50 and 10% imbalanced cases. Training uses three
augmentation passes after setting aside respondents for early stopping.

1. Stage 06 uses 50,000 training rows and 200 Optuna trials. It compares the
   original 50 features with a version that adds counts, sums, means and mean
   deviations from training item means for each domain. All trials see the same
   masks. The search weights validation correlations 60% Mini-IPIP, 30% random
   balanced 20 and 10% full form, with penalties for weak traits and full scores.
2. Five finalists include the best trial of each feature type. They fit all
   three quantiles and measure serialized graph size. Interval score and
   coverage affect ranking. Within 0.001 of the best eligible composite and
   fixed-form correlations, 0.10 points of its MAE and 2% of its interval score,
   the smallest eligible graph wins. An oversize finalist can be carried forward
   for diagnosis if none fits. Final size is measured again after training.
3. Stage 07 checks three folds within training, then fits one final ensemble.
   The folds reuse the selected settings, training norms and item rankings.
   They describe stability under those choices. The validation split informed
   tuning and calibration. The test split first enters evaluation after selection.
4. Stages 08–12 retain full and sparse validation, averaging and item-selection
   comparisons, paired respondent bootstraps, the 5,000-person adaptive
   simulation, ONNX export, figures and provenance checks. The study skips
   ablation fits and publishing. `make all` is the separate earlier
   workflow and writes into the historical artifact directories.
5. The exported graph accepts 50 keyed float32 columns, using NaN for unknowns.
   The graph includes any selected feature calculations and returns 15 raw
   estimates in domain order. The wrappers use the config's norm CDF, sorted
   percentiles and interval scales. All partial patterns use the existing
   sparse calibration. Cross-runtime checks use synthetic inputs with expected
   values calculated by the Python wrapper on the actual export.

## Acceptance and interpretation

The uncompressed graph must fit 30,000,000 bytes. On Mini-IPIP the pooled
percentile correlation must reach 0.915, MAE must be at most 8.80 percentile
points, 90% interval coverage must be 89–91% and average width at most 36.7.
No domain may lose more than 0.005 correlation against the [earlier model on
these same items](../artifacts/historical_mini.json). Random balanced recovery
must reach 0.908. The paired 95% bootstrap intervals for correlation and MAE
changes must favor XGBoost over conventional Mini-IPIP scoring. The stage 07
validation gates, split checks and runtime comparisons must also pass.

For interpretation, compare the linear controls, per-trait errors, interval
widths, joint coverage, tail biases, and prediction of each domain's six
unseen items. Four answers already contribute directly to each full score.
The historical test sample has been studied before. These data measure
same-occasion score recovery in a self-selected sample. Independent,
standalone administration, retest reliability and cross-group measurement
equivalence require additional data.

The stress tests cover all 1,048,576 presence masks once each, 625 answer
combinations per domain on 32 backgrounds, all 210 four-of-ten selections per
domain, whole-domain omissions, response-dependent selection, straightlining,
one-step changes and 200,000 random or extreme profiles. There are
95,367,431,640,625 complete answer combinations, so the study samples them. Synthetic cases can expose
unstable behavior but cannot estimate population accuracy.
