VENV := .venv
# All Python execution goes through uv (never a bare `python`); `uv run` uses
# the project's .venv, synced from pyproject.toml + uv.lock by `uv sync`.
PY := uv run python

PARAMS ?=
_PARAMS_FLAG := $(if $(PARAMS),--params $(PARAMS),)
N_JOBS ?=
_N_JOBS_FLAG := $(if $(N_JOBS),--n-jobs $(N_JOBS),)
PARALLEL_TRIALS ?=
_PARALLEL_TRIALS_FLAG := $(if $(PARALLEL_TRIALS),--parallel-trials $(PARALLEL_TRIALS),)
PARALLEL_DOMAINS ?=
_PARALLEL_DOMAINS_FLAG := $(if $(PARALLEL_DOMAINS),--parallel-domains $(PARALLEL_DOMAINS),)
CV_PARALLEL_FOLDS ?= 1
_CV_PARALLEL_FOLDS_FLAG := $(if $(CV_PARALLEL_FOLDS),--cv-parallel-folds $(CV_PARALLEL_FOLDS),)
TRAIN_PARALLEL ?=
_TRAIN_PARALLEL_FLAG := $(if $(TRAIN_PARALLEL),-j$(TRAIN_PARALLEL),)
RESEARCH_EVAL_PARALLEL ?= 4
_RESEARCH_EVAL_PARALLEL_FLAG := $(if $(RESEARCH_EVAL_PARALLEL),-j$(RESEARCH_EVAL_PARALLEL),)
GPU ?=
_GPU_FLAG := $(if $(GPU),--gpu,)
# NO_GATE=1 -> stage 07 records the quality-gate outcome but saves the bundle even
# on a threshold miss (don't discard multi-day compute on a near-miss; inspect after).
NO_GATE ?=
_NO_GATE_FLAG := $(if $(filter 1,$(NO_GATE)),--no-gate,)
# REFERENCE_ONLY=1 -> scope research-summary / notes / provenance-check to the
# reference variant only, so a single-variant (reference-only) run can regenerate
# research_summary.json + a single-variant NOTES.md and pass provenance-check.
REFERENCE_ONLY ?=
_REFERENCE_ONLY_FLAG := $(if $(filter 1,$(REFERENCE_ONLY)),--reference-only,)
# STRICT_HEAD=1 -> verify-release enforces git-freshness (bundle commit must be HEAD,
# or an ancestor of HEAD with no pipeline/lib/configs drift) instead of warning.
STRICT_HEAD ?=
_STRICT_HEAD_FLAG := $(if $(filter 1,$(STRICT_HEAD)),--strict-head,)
# train-1 runs alone before train-2/3, so give it all cores (N_JOBS × TRAIN_PARALLEL)
_TRAIN1_NJOBS = $(if $(and $(TRAIN_PARALLEL),$(N_JOBS)),$(shell echo $$(( $(N_JOBS) * $(TRAIN_PARALLEL) ))),$(N_JOBS))
MODEL_DIR ?= models/reference
MODEL_DIR_NORM := $(patsubst %/,%,$(MODEL_DIR))
MODEL_NAME := $(notdir $(MODEL_DIR_NORM))
DATA_ROOT ?= data/processed
DATA_DIR ?= $(DATA_ROOT)/canonical_v1
ARTIFACTS_DIR ?= artifacts
SKIP_PROVENANCE ?=
FORCE ?=
RESET ?=
# HF_BRANCH=<name> -> upload-hf / upload-hf-reference push to that HuggingFace
# branch (created if absent) instead of the default branch (main). Lets a release
# be staged on e.g. `next` for validation before promoting it to main.
HF_BRANCH ?=
_UPLOAD_HF_DEPS := $(if $(SKIP_PROVENANCE),,provenance-check)
_RESET_FLAG := $(if $(RESET),--reset,)
_HF_REVISION_FLAG := $(if $(HF_BRANCH),--revision $(HF_BRANCH),)
ARTIFACTS_VARIANTS_DIR ?= $(ARTIFACTS_DIR)/variants
EVAL_DIR = $(ARTIFACTS_VARIANTS_DIR)/$(MODEL_NAME)
RESEARCH_SUMMARY_PATH ?= $(ARTIFACTS_DIR)/research_summary.json
# Markdown files with GENERATED fences, used by the check-docs git-diff guard.
# Single-sourced from the generator's MARKDOWN_TARGETS via its `list-targets` mode
# so the two can never drift (a hand-maintained literal would silently un-guard a
# file if a 6th fence were added on the Python side only). Override-able for tests.
MARKDOWN_DOC_TARGETS ?= $(shell $(PY) scripts/generate_doc_data.py list-targets)
LOGS_DIR ?= logs

# --- Smoke run (tiny sampled end-to-end; isolated tree, never clobbers real artifacts) ---
SMOKE_SAMPLE ?= 8000
SMOKE_DATA_DIR := $(DATA_ROOT)/smoke_v1
SMOKE_NORMS := $(ARTIFACTS_DIR)/smoke_norms.json
SMOKE_MODEL_DIR := models/smoke
SMOKE_EVAL_DIR := $(ARTIFACTS_VARIANTS_DIR)/smoke
SMOKE_OUTPUT_DIR := output/smoke

TRAIN_DATA_DIR ?= $(DATA_DIR)

TRAIN_ARGS := $(wordlist 2,$(words $(MAKECMDGOALS)),$(MAKECMDGOALS))
TRAIN_RUN := $(firstword $(TRAIN_ARGS))
TRAIN_EXTRA_ARGS := $(wordlist 2,$(words $(TRAIN_ARGS)),$(TRAIN_ARGS))
VALID_TRAIN_RUNS := 1 2 3
RESEARCH_EVAL_TARGETS := research-eval-reference research-eval-ablation-none research-eval-ablation-focused
_CALLER_PARALLEL_MAKEFLAGS = $(filter -j% -j --jobserver-auth=% --jobserver-fds=%,$(MAKEFLAGS))

.PHONY: all setup setup-python setup-typescript setup-web download load norms norms-check provenance-check provenance-check-full verify-release pull-reference prepare correlations tune train train-1 train-2 train-3 validate baselines simulate export export-all export-repo-readme export-readme export-reference export-ablation-none export-ablation-focused figures research-eval research-eval-reference research-eval-ablation-none research-eval-ablation-focused research-summary research-summary-strict notes gen-docs check-docs refresh-docs upload-hf upload-hf-reference lint format typecheck ci test test-lib test-inference test-web fixtures smoke smoke-clean archive clean restore web-setup web-dev web-build deploy-web

# Full pipeline, delegated to scripts/run-pipeline.sh -- the single source of
# truth for the stage sequence, so `make all` and the script cannot drift (the
# bug that once dropped gen-docs from this recipe). The script runs each stage as
# a sub-make in order (parallelism stays inside train / research-eval) and adds
# per-stage logging/timing, completed-stage checkpoints, and --resume. For a tuned
# or partial run (thread counts, --reference-only, --start-stage, --resume), call
# the script directly with its env vars/flags; plain `make all` is the full run.
all:
	bash scripts/run-pipeline.sh

# Isolated single-model experiment. Only the explicit upload target writes to HF.
.PHONY: all-imago resume-imago status-imago package-imago verify-imago preview-hf-imago upload-hf-imago
all-imago resume-imago:
	@command -v uv >/dev/null || { echo "Install uv first (docs/imago.md)"; exit 1; }
	@uv sync --locked
	@if [ "$$(uname -s)" = Darwin ]; then \
		exec caffeinate -i uv run --no-sync python scripts/imago_run.py $(@:-imago=); \
	else exec uv run --no-sync python scripts/imago_run.py $(@:-imago=); fi

status-imago:
	uv run --no-sync python scripts/imago_run.py status

# Use environment variables for optional RUN_ID and IMAGO_VERSION.
# These targets cannot trigger training, dependency downloads or the legacy uploader.
package-imago verify-imago preview-hf-imago:
	uv run --offline --no-sync python scripts/imago_release.py $@

upload-hf-imago:
	uv run --offline --no-sync python scripts/publish_imago.py

setup: setup-python setup-typescript setup-web

setup-python:
	uv sync

setup-typescript:
	cd typescript && npm ci

setup-web:
	cd web && npm ci

download:
	$(PY) pipeline/01_download.py

load:
	$(PY) pipeline/02_load_sqlite.py

norms:
	$(PY) pipeline/03_compute_norms.py

norms-check:
	$(PY) pipeline/03_compute_norms.py --check

provenance-check:
	$(MAKE) norms-check
	$(PY) scripts/check_provenance.py --strict $(_REFERENCE_ONLY_FLAG)

provenance-check-full:
	$(MAKE) norms-check
	$(PY) scripts/check_provenance.py --strict --full $(_REFERENCE_ONLY_FLAG)

# Clone-side release verification: runs ONLY the provenance checker (NO norms-check,
# so no SQLite DB / no retrain needed on a fresh clone). Auto-detects reference-only
# from the published summary. STRICT_HEAD=1 enforces git-freshness.
#
# Reconciling a WARN without retraining (the bundle legitimately predates HEAD when
# release/refresh commits sit on top of the generation commit):
#   - model card (README only):                  make export-readme MODEL_DIR=models/reference
#   - provenance.json:                           make export-reference  (full export re-runs
#                                                build_provenance + rewrites provenance.json;
#                                                export-readme writes ONLY README.md)
#   - item_info lock (cosmetic re-stamp WARN):   restore data/processed/<variant>/item_info.json
#                                                to the locked training-time bytes (the lock SHA
#                                                is written by stage 07 into training_report.json;
#                                                export-readme does NOT re-stamp it)
#   - notes / research_summary:                  make notes
#   - figures:                                   make figures
# The historical pipeline (`make all`) rebuilds the release model. See check_provenance.py
# module docstring for the per-WARN reconcile mapping.
verify-release:
	$(PY) scripts/check_provenance.py --strict $(_STRICT_HEAD_FLAG) $(_REFERENCE_ONLY_FLAG)

# Fetch the published model.onnx from HF into output/reference/ (sha256-verified,
# fail-closed) so a fresh clone can verify the model bytes too.
pull-reference:
	$(PY) scripts/pull_reference.py

prepare:
	$(PY) pipeline/04_prepare_data.py --output-dir $(DATA_DIR)

correlations:
	$(PY) pipeline/05_compute_correlations.py --data-dir $(DATA_DIR)

tune:
	$(PY) pipeline/06_tune.py --config configs/reference.yaml --data-dir $(DATA_DIR) --artifacts-dir $(ARTIFACTS_DIR) $(_N_JOBS_FLAG) $(_PARALLEL_TRIALS_FLAG) $(_GPU_FLAG)

train:
ifneq ($(strip $(TRAIN_EXTRA_ARGS)),)
	@echo "Too many train run arguments: $(TRAIN_ARGS). Use: make train [1|2|3]"
	@exit 2
else ifeq ($(TRAIN_RUN),)
	@$(MAKE) train-1 PARAMS="$(PARAMS)" N_JOBS="$(_TRAIN1_NJOBS)"
	@$(MAKE) $(_TRAIN_PARALLEL_FLAG) train-2 train-3 PARAMS="$(PARAMS)" N_JOBS="$(N_JOBS)"
else ifeq ($(filter $(TRAIN_RUN),$(VALID_TRAIN_RUNS)),$(TRAIN_RUN))
	@$(MAKE) train-$(TRAIN_RUN) PARAMS="$(PARAMS)" N_JOBS="$(N_JOBS)"
else
	@echo "Invalid train run index: $(TRAIN_RUN). Use: make train [1|2|3]"
	@exit 2
endif

train-1:
	@mkdir -p $(LOGS_DIR)
	@$(PY) scripts/run_labeled.py --label "train reference" --log-file "$(LOGS_DIR)/train-reference.log" -- \
		$(PY) pipeline/07_train.py --config configs/reference.yaml --data-dir $(TRAIN_DATA_DIR) --artifacts-dir $(ARTIFACTS_DIR) $(_PARAMS_FLAG) $(_N_JOBS_FLAG) $(_PARALLEL_DOMAINS_FLAG) $(_CV_PARALLEL_FOLDS_FLAG) $(_GPU_FLAG) $(_NO_GATE_FLAG)

train-2:
	@mkdir -p $(LOGS_DIR)
	@$(PY) scripts/run_labeled.py --label "train ablation_none" --log-file "$(LOGS_DIR)/train-ablation-none.log" -- \
		$(PY) pipeline/07_train.py --config configs/ablation_none.yaml --data-dir $(TRAIN_DATA_DIR) --artifacts-dir $(ARTIFACTS_DIR) $(_PARAMS_FLAG) $(_N_JOBS_FLAG) $(_PARALLEL_DOMAINS_FLAG) $(_CV_PARALLEL_FOLDS_FLAG) $(_GPU_FLAG) $(_NO_GATE_FLAG)

train-3:
	@mkdir -p $(LOGS_DIR)
	@$(PY) scripts/run_labeled.py --label "train ablation_focused" --log-file "$(LOGS_DIR)/train-ablation-focused.log" -- \
		$(PY) pipeline/07_train.py --config configs/ablation_focused.yaml --data-dir $(TRAIN_DATA_DIR) --artifacts-dir $(ARTIFACTS_DIR) $(_PARAMS_FLAG) $(_N_JOBS_FLAG) $(_PARALLEL_DOMAINS_FLAG) $(_CV_PARALLEL_FOLDS_FLAG) $(_GPU_FLAG) $(_NO_GATE_FLAG)

validate:
	@mkdir -p $(EVAL_DIR)
	$(PY) pipeline/08_validate.py --model-dir $(MODEL_DIR_NORM) --data-dir $(DATA_DIR) --artifacts-dir $(EVAL_DIR)

baselines:
	@mkdir -p $(EVAL_DIR)
	$(PY) pipeline/09_baselines.py --model-dir $(MODEL_DIR_NORM) --data-dir $(DATA_DIR) --artifacts-dir $(EVAL_DIR) --bootstrap-n 1000

simulate:
	@mkdir -p $(EVAL_DIR)
	$(PY) pipeline/10_simulate.py --model-dir $(MODEL_DIR_NORM) --data-dir $(DATA_DIR) --artifacts-dir $(EVAL_DIR) --n-sample 5000

export:
	$(PY) pipeline/11_export_onnx.py --model-dir $(MODEL_DIR_NORM) --data-dir $(DATA_DIR) --artifacts-dir $(EVAL_DIR) --output-dir output/$(MODEL_NAME)

export-all: export-reference export-ablation-none export-ablation-focused export-repo-readme

export-repo-readme:
	$(PY) pipeline/11_export_onnx.py --repo-readme --output-dir output

# Regenerate only the per-variant model card (README.md) from the existing
# config.json -- no ONNX re-export. Use after editing the card generator in
# 11_export_onnx.py (e.g. prose/provenance fixes) to avoid rewriting model.onnx.
export-readme:
	$(PY) pipeline/11_export_onnx.py --readme-only --model-dir $(MODEL_DIR_NORM) --artifacts-dir $(EVAL_DIR) --output-dir output/$(MODEL_NAME)

export-reference:
	$(MAKE) export MODEL_DIR=models/reference DATA_DIR=$(DATA_DIR)

export-ablation-none:
	$(MAKE) export MODEL_DIR=models/ablation_none DATA_DIR=$(DATA_DIR)

export-ablation-focused:
	$(MAKE) export MODEL_DIR=models/ablation_focused DATA_DIR=$(DATA_DIR)

figures:
	$(PY) pipeline/12_generate_figures.py --artifacts-dir $(EVAL_DIR)

research-eval:
	@if [ -n "$(_CALLER_PARALLEL_MAKEFLAGS)" ]; then \
		"$${MAKE:-make}" $(RESEARCH_EVAL_TARGETS); \
	else \
		"$${MAKE:-make}" $(_RESEARCH_EVAL_PARALLEL_FLAG) $(RESEARCH_EVAL_TARGETS); \
	fi

research-eval-reference:
	@mkdir -p $(LOGS_DIR)
	@$(PY) scripts/run_labeled.py --label "eval reference" --log-file "$(LOGS_DIR)/eval-reference.log" -- \
		"$${MAKE:-make}" validate baselines simulate MODEL_DIR=models/reference DATA_DIR=$(DATA_DIR)

research-eval-ablation-none:
	@mkdir -p $(LOGS_DIR)
	@$(PY) scripts/run_labeled.py --label "eval ablation_none" --log-file "$(LOGS_DIR)/eval-ablation-none.log" -- \
		"$${MAKE:-make}" validate baselines simulate MODEL_DIR=models/ablation_none DATA_DIR=$(DATA_DIR)

research-eval-ablation-focused:
	@mkdir -p $(LOGS_DIR)
	@$(PY) scripts/run_labeled.py --label "eval ablation_focused" --log-file "$(LOGS_DIR)/eval-ablation-focused.log" -- \
		"$${MAKE:-make}" validate baselines simulate MODEL_DIR=models/ablation_focused DATA_DIR=$(DATA_DIR)

research-summary:
	$(PY) scripts/build_research_summary.py --output $(RESEARCH_SUMMARY_PATH) --artifacts-variants-dir $(ARTIFACTS_VARIANTS_DIR) $(_REFERENCE_ONLY_FLAG)

research-summary-strict:
	$(PY) scripts/build_research_summary.py --strict --output $(RESEARCH_SUMMARY_PATH) --artifacts-variants-dir $(ARTIFACTS_VARIANTS_DIR) $(_REFERENCE_ONLY_FLAG)

notes:
	$(MAKE) research-summary-strict REFERENCE_ONLY=$(REFERENCE_ONLY)
	$(PY) scripts/generate_notes_data.py $(_REFERENCE_ONLY_FLAG)

# Regenerate the doc-data surfaces (reference variant) from the source-of-truth
# artifacts: web/.../repo-facts.generated.ts (MECHANISM 1) + GENERATED markdown
# fences (MECHANISM 2). research-summary-strict refreshes the single source of
# truth first so the generated outputs can never lag behind the artifacts.
gen-docs:
	$(MAKE) research-summary-strict REFERENCE_ONLY=$(REFERENCE_ONLY)
	$(PY) scripts/generate_doc_data.py all

# Fail if the committed generated docs are stale relative to the artifacts.
# All gates run against committed/force-tracked artifacts only — no retrain, no
# rebuild of research_summary.json — so this is cheap and safe in CI:
#   1. Non-destructive `--check` gates: re-derive each generated surface from the
#      tracked artifacts and report STALE *without writing*. Covers
#      repo-facts.generated.ts + the GENERATED markdown fences (generate_doc_data)
#      and notes/NOTES.md (generate_notes_data). This catches hand-edits to a
#      generated surface even when no artifact changed — the write-then-diff gate
#      alone would silently self-heal such edits by overwriting them.
#   2. Model-card tripwire: the reference card + repo readme are generated by
#      pipeline/11 from per-variant artifacts that are GITIGNORED, so they cannot
#      be regenerated-and-diffed here. tests/test_model_card_consistency.py instead
#      asserts their committed headline numbers still match research_summary.json
#      (the tracked SoT), catching a retrain that skipped `make refresh-docs`.
#   3. git-diff gate: diffs working tree vs HEAD for the regenerable surfaces
#      (repo-facts.generated.ts + GENERATED fences + notes/NOTES.md) so a
#      staged-but-stale output is caught locally; in CI the index equals HEAD.
# MARKDOWN_DOC_TARGETS MUST list every injected .md.
check-docs:
	@$(PY) scripts/generate_doc_data.py all --check \
		|| { echo "ERROR: generated docs are stale or hand-edited (do not match the artifacts). Run 'make gen-docs' and commit the result." >&2; exit 1; }
	@$(PY) scripts/generate_notes_data.py --check \
		|| { echo "ERROR: notes/NOTES.md is stale or hand-edited (does not match the artifacts). Run 'make notes' and commit the result." >&2; exit 1; }
	@$(PY) -m pytest tests/test_model_card_consistency.py -q \
		|| { echo "ERROR: committed model cards (output/reference/README.md, output/README.md) disagree with the tracked artifacts. Run 'make refresh-docs' and commit the result." >&2; exit 1; }
	@git diff --exit-code HEAD -- web/src/client/learn/content/repo-facts.generated.ts $(MARKDOWN_DOC_TARGETS) notes/NOTES.md \
		|| { echo "ERROR: generated docs are stale (or the regenerated refactor is uncommitted). Run 'make gen-docs' and commit the result." >&2; exit 1; }

# One-shot regeneration of EVERY model-derived output from the CURRENT artifacts:
# per-variant model cards (re-rendered via --readme-only, NO ONNX re-export),
# the repo readme, NOTES.md, the README/docs GENERATED fences + web repoFacts,
# and figures. NO retrain, NO re-eval (08/09/10), NO data prep. Run this after a
# pipeline re-run, after pulling fresh artifacts, or after editing a generator, to
# auto-update all model values everywhere. A full `make all` already performs the
# equivalent regeneration at the end, so this is for partial/standalone refreshes.
# Use REFERENCE_ONLY=1 when only the reference variant has been trained (the
# ablation cards require their config.json to exist).
#   make refresh-docs                   # reference + both ablations
#   make refresh-docs REFERENCE_ONLY=1  # reference only
# Then `git diff` and commit; `make check-docs` (CI) fails if you forget.
# NOTE: figures regenerate from the artifacts; matplotlib embeds non-deterministic
# PDF metadata, so figures/manifest.json PDF SHAs can change even when no data did.
ifeq ($(strip $(REFERENCE_ONLY)),1)
refresh-docs:
	$(MAKE) export-readme MODEL_DIR=models/reference
	$(MAKE) export-repo-readme
	$(MAKE) notes REFERENCE_ONLY=1
	$(MAKE) gen-docs REFERENCE_ONLY=1
	$(MAKE) figures
else
refresh-docs:
	$(MAKE) export-readme MODEL_DIR=models/reference
	$(MAKE) export-readme MODEL_DIR=models/ablation_none
	$(MAKE) export-readme MODEL_DIR=models/ablation_focused
	$(MAKE) export-repo-readme
	$(MAKE) notes
	$(MAKE) gen-docs
	$(MAKE) figures
endif

upload-hf: $(_UPLOAD_HF_DEPS)
	$(PY) pipeline/13_upload_hf.py $(_RESET_FLAG) $(_HF_REVISION_FLAG)

upload-hf-reference: $(_UPLOAD_HF_DEPS)
	$(PY) pipeline/13_upload_hf.py --variant reference $(_RESET_FLAG) $(_HF_REVISION_FLAG)

lint:
	uv run ruff check .

format:
	uv run ruff format pipeline lib scripts python

typecheck:
	uv run basedpyright --outputjson | $(PY) scripts/typecheck_gate.py

test: test-lib test-inference test-web

test-lib:
	$(PY) -m pytest tests/ -v --tb=short

test-inference:
	$(PY) -m pytest python/ -v
	cd typescript && npx vitest run

test-web:
	cd web && npx vitest run

# Run every check that CI (.github/workflows/ci.yml) runs, in one shot, fail-fast
# (make aborts on the first failing step). Assumes deps are installed (`make setup`);
# CI installs them in each job, so `make ci` runs the CHECKS, not the installs. Mirrors
# the lint, typecheck, check-docs, provenance, Python (incl. the 3.11 floor job), and
# TypeScript/web jobs, including the REQUIRE_ARTIFACTS / MODEL_DIR env CI sets.
ci:
	$(MAKE) lint
	$(MAKE) typecheck
	$(MAKE) check-docs
	$(MAKE) verify-release
	REQUIRE_ARTIFACTS=1 $(PY) -m pytest tests/ python/ --tb=short
	REQUIRE_ARTIFACTS=1 uv run --python 3.11 python -m pytest tests/ python/ --tb=short
	cd typescript && npm run build && REQUIRE_ARTIFACTS=1 npx vitest run
	cd web && npm run typecheck && npm run build && \
		MODEL_DIR=$(CURDIR)/tests/fixtures/golden REQUIRE_ARTIFACTS=1 npx vitest run

# Regenerate the committed test-fixture bundle (tests/fixtures/golden/): a tiny
# deterministic ONNX model + config + golden vectors used by the tri-runtime
# parity tests. Run after an intentional xgboost/onnx/onnxmltools bump.
fixtures:
	$(PY) scripts/build_test_fixture.py

# Tiny sampled end-to-end run that exercises stages 03-12 + all the A4 analysis
# code (reliability, raw_crossing_rate, paired/subset bootstraps, SEM sim, export,
# figures) locally in minutes, to de-risk the real run. Everything is namespaced
# under *smoke* / smoke_v1 so it NEVER touches the canonical artifacts. Tune runs
# (tiny trials) to exercise stage 06; train uses tiny --params (cli_params_override,
# so the strict-data-hash lock is bypassed). Requires the sqlite DB (`make load`).
smoke:
	$(PY) pipeline/03_compute_norms.py --sample $(SMOKE_SAMPLE) --output $(SMOKE_NORMS)
	$(PY) pipeline/04_prepare_data.py --sample $(SMOKE_SAMPLE) --norms $(SMOKE_NORMS) --output-dir $(SMOKE_DATA_DIR)
	$(PY) pipeline/05_compute_correlations.py --data-dir $(SMOKE_DATA_DIR)
	$(PY) pipeline/06_tune.py --config configs/smoke.yaml --data-dir $(SMOKE_DATA_DIR) --artifacts-dir $(ARTIFACTS_DIR) --trials 3 --output $(ARTIFACTS_DIR)/smoke_tuned_params.json
	$(PY) pipeline/07_train.py --config configs/smoke.yaml --params configs/smoke_params.json --data-dir $(SMOKE_DATA_DIR) --artifacts-dir $(ARTIFACTS_DIR)
	@mkdir -p $(SMOKE_EVAL_DIR)
	$(PY) pipeline/08_validate.py --model-dir $(SMOKE_MODEL_DIR) --data-dir $(SMOKE_DATA_DIR) --artifacts-dir $(SMOKE_EVAL_DIR) --bootstrap-n 50
	$(PY) pipeline/09_baselines.py --model-dir $(SMOKE_MODEL_DIR) --data-dir $(SMOKE_DATA_DIR) --artifacts-dir $(SMOKE_EVAL_DIR) --bootstrap-n 50 --random-trials 2
	$(PY) pipeline/10_simulate.py --model-dir $(SMOKE_MODEL_DIR) --data-dir $(SMOKE_DATA_DIR) --artifacts-dir $(SMOKE_EVAL_DIR) --n-sample 500
	$(PY) pipeline/11_export_onnx.py --model-dir $(SMOKE_MODEL_DIR) --data-dir $(SMOKE_DATA_DIR) --artifacts-dir $(SMOKE_EVAL_DIR) --output-dir $(SMOKE_OUTPUT_DIR)
	$(PY) pipeline/12_generate_figures.py --artifacts-dir $(SMOKE_EVAL_DIR) --output-dir figures/smoke
	@echo "make smoke OK — stages 03-12 + A4 analysis ran on a $(SMOKE_SAMPLE)-respondent sample"

# $(ARTIFACTS_DIR)/smoke_*.json mirrors the .gitignore pattern so every smoke
# sidecar (smoke_norms.json + .meta.json, smoke_tuned_params.json + .original.json)
# is removed, not just the two primary files.
smoke-clean:
	rm -rf $(SMOKE_DATA_DIR) $(SMOKE_MODEL_DIR) $(SMOKE_EVAL_DIR) $(SMOKE_OUTPUT_DIR) figures/smoke $(ARTIFACTS_DIR)/smoke_*.json

archive:
	git archive --format=zip HEAD -o data/bffm-xgb-src.zip -- . ':!output/*.onnx'

clean:
	$(PY) scripts/manage_backup.py clean $(if $(filter 1,$(FORCE)),--force,)

restore:
	$(PY) scripts/manage_backup.py restore $(if $(filter 1,$(FORCE)),--force,)

ifneq ($(filter train,$(firstword $(MAKECMDGOALS))),)
ifneq ($(strip $(TRAIN_ARGS)),)
.PHONY: $(TRAIN_ARGS)
$(TRAIN_ARGS):
	@:
endif
endif

# ---------------------------------------------------------------------------
# Web app targets
# ---------------------------------------------------------------------------

web-setup:
	cd web && npm ci

web-dev:
	cd web && npm run dev

web-build:
	cd web && npm run build

deploy-web: web-build
	$(PY) scripts/deploy_web.py

# ---------------------------------------------------------------------------
# Remote AWS targets
# ---------------------------------------------------------------------------
SSH_KEY       ?= ~/.ssh/id_rsa
SSH_OPTS       = -i $(SSH_KEY) -o StrictHostKeyChecking=no -o ConnectTimeout=10
CPU_USER      := ec2-user
CPU_HOST       = $(shell cd infra/cpu && terraform output -raw instance_ip 2>/dev/null | grep -m1 -E '^[0-9]+(\.[0-9]+){3}$$')
CPU_REMOTE_NJOBS = $(shell cd infra/cpu && terraform output -raw remote_njobs 2>/dev/null | grep -m1 -E '^[0-9]+$$')
CPU_DIR        = /home/$(CPU_USER)/bffm-xgb
CPU_SSH        = ssh $(SSH_OPTS) $(CPU_USER)@$(CPU_HOST)
CPU_RSYNC      = rsync -avz --progress -e "ssh $(SSH_OPTS)"
GPU_USER      := ubuntu
GPU_HOST       = $(shell cd infra/gpu && terraform output -raw instance_ip 2>/dev/null | grep -m1 -E '^[0-9]+(\.[0-9]+){3}$$')
GPU_REMOTE_NJOBS = $(shell cd infra/gpu && terraform output -raw remote_njobs 2>/dev/null | grep -m1 -E '^[0-9]+$$')
GPU_DIR        = /home/$(GPU_USER)/bffm-xgb
GPU_SSH        = ssh $(SSH_OPTS) $(GPU_USER)@$(GPU_HOST)
GPU_RSYNC      = rsync -avz --progress -e "ssh $(SSH_OPTS)"
CPU_RSYNC_DELETE = rsync -avz --delete --progress -e "ssh $(SSH_OPTS)"
# Backward compat defaults (point to CPU)
REMOTE_USER   ?= $(CPU_USER)
REMOTE_HOST    = $(CPU_HOST)
SSH            = $(CPU_SSH)
RSYNC          = $(CPU_RSYNC)
RSYNC_DELETE   = $(CPU_RSYNC_DELETE)
REMOTE_DIR     = $(CPU_DIR)
REMOTE_NJOBS  ?= $(if $(CPU_REMOTE_NJOBS),$(CPU_REMOTE_NJOBS),96)
REMOTE_POLL_MAX ?= 360
REMOTE_PARALLEL_TRIALS ?= 4
REMOTE_PARALLEL_DOMAINS ?= 5
REMOTE_CV_PARALLEL_FOLDS ?= 2
REMOTE_RESEARCH_EVAL_PARALLEL ?= $(RESEARCH_EVAL_PARALLEL)

FILE ?=

.PHONY: infra-up infra-down infra-ssh infra-cpu-up infra-cpu-down infra-cpu-ssh infra-gpu-up infra-gpu-down infra-gpu-ssh remote-push remote-push-data remote-pull remote-pull-reference remote-reference-preflight remote-setup remote-tune remote-train remote-research-eval remote-attach remote-status remote-all remote-reference remote-all-1 remote-all-2 remote-1-gpu remote-2-cpu

infra-cpu-up:
	@echo "==> Initializing and applying Terraform (CPU)..."
	cd infra/cpu && terraform init -input=false && terraform apply -auto-approve
	@echo "==> Waiting for SSH to become available..."
	@IP=$$(cd infra/cpu && terraform output -raw instance_ip); \
	SSH_OK=0; \
	for i in $$(seq 1 30); do \
		ssh -i $(SSH_KEY) -o StrictHostKeyChecking=no -o ConnectTimeout=10 $(CPU_USER)@$$IP exit 2>/dev/null && SSH_OK=1 && break; \
		echo "    Attempt $$i/30 — waiting 10s..."; \
		sleep 10; \
	done; \
	if [ "$$SSH_OK" -ne 1 ]; then \
		echo "ERROR: SSH not available after 30 attempts. Aborting."; \
		exit 1; \
	fi; \
	echo "==> SSH available. Waiting for user-data (cloud-init) to finish..."; \
	SETUP_OK=0; \
	for i in $$(seq 1 60); do \
		ssh -i $(SSH_KEY) -o StrictHostKeyChecking=no -o ConnectTimeout=10 $(CPU_USER)@$$IP \
			'test -f /home/$(CPU_USER)/.setup-done' 2>/dev/null && SETUP_OK=1 && break; \
		echo "    cloud-init attempt $$i/60 — waiting 5s..."; \
		sleep 5; \
	done; \
	if [ "$$SETUP_OK" -ne 1 ]; then \
		echo "ERROR: user-data setup did not complete after 60 attempts. Aborting."; \
		exit 1; \
	fi; \
	echo ""; \
	echo "==> Instance ready!"; \
	echo "    IP:  $$IP"; \
	echo "    SSH: ssh -i $(SSH_KEY) $(CPU_USER)@$$IP"; \
	echo ""

infra-cpu-down:
	@echo "==> Destroying CPU infrastructure..."
	cd infra/cpu && terraform destroy -auto-approve

infra-cpu-ssh:
	$(CPU_SSH) -t

infra-gpu-up:
	@echo "==> Initializing and applying Terraform (GPU)..."
	cd infra/gpu && terraform init -input=false && terraform apply -auto-approve
	@echo "==> Waiting for SSH to become available..."
	@IP=$$(cd infra/gpu && terraform output -raw instance_ip); \
	SSH_OK=0; \
	for i in $$(seq 1 30); do \
		ssh -i $(SSH_KEY) -o StrictHostKeyChecking=no -o ConnectTimeout=10 $(GPU_USER)@$$IP exit 2>/dev/null && SSH_OK=1 && break; \
		echo "    Attempt $$i/30 — waiting 10s..."; \
		sleep 10; \
	done; \
	if [ "$$SSH_OK" -ne 1 ]; then \
		echo "ERROR: SSH not available after 30 attempts. Aborting."; \
		exit 1; \
	fi; \
	echo "==> SSH available. Waiting for user-data (cloud-init) to finish..."; \
	SETUP_OK=0; \
	for i in $$(seq 1 60); do \
		ssh -i $(SSH_KEY) -o StrictHostKeyChecking=no -o ConnectTimeout=10 $(GPU_USER)@$$IP \
			'test -f /home/$(GPU_USER)/.setup-done' 2>/dev/null && SETUP_OK=1 && break; \
		echo "    cloud-init attempt $$i/60 — waiting 5s..."; \
		sleep 5; \
	done; \
	if [ "$$SETUP_OK" -ne 1 ]; then \
		echo "ERROR: user-data setup did not complete after 60 attempts. Aborting."; \
		exit 1; \
	fi; \
	echo ""; \
	echo "==> GPU instance ready!"; \
	echo "    IP:  $$IP"; \
	echo "    SSH: ssh -i $(SSH_KEY) $(GPU_USER)@$$IP"; \
	echo ""

infra-gpu-down:
	@echo "==> Destroying GPU infrastructure..."
	cd infra/gpu && terraform destroy -auto-approve

infra-gpu-ssh:
	$(GPU_SSH) -t

# Backward compat aliases
infra-up: infra-cpu-up
infra-down: infra-cpu-down
infra-ssh: infra-cpu-ssh

remote-push:
ifdef FILE
	@echo "==> Uploading $(FILE) to $(REMOTE_HOST):$(REMOTE_DIR)/$(FILE)..."
	$(RSYNC) ./$(FILE) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/$(FILE)
else
	@printf '%s\n' '$(shell git rev-parse HEAD 2>/dev/null || echo unknown)' > .git-hash
	@echo "==> Uploading project to $(REMOTE_HOST):$(REMOTE_DIR)..."
	$(RSYNC) \
		--exclude='/.compact' \
		--exclude='/reports' \
		--exclude='.venv/' \
		--exclude='__pycache__/' \
		--exclude='node_modules/' \
		--exclude='.git/' \
		--exclude='*.pyc' \
		--exclude='.terraform/' \
		--exclude='*.tfstate' \
		--exclude='*.tfstate.backup' \
		--exclude='.terraform.lock.hcl' \
		--exclude='terraform.tfvars' \
		--exclude='.env' \
		--exclude='.DS_Store' \
		--exclude='.claude/settings.local.json' \
		--exclude='data/' \
		--exclude='artifacts/variants/' \
		--exclude='artifacts/ipip_bffm_norms.meta.json' \
		--exclude='artifacts/research_summary.json' \
		--exclude='output/' \
		--exclude='figures/' \
		--exclude='notes/' \
		--exclude='.backup/' \
		--exclude='$(LOGS_DIR)/' \
		--exclude='web/' \
		--exclude='.pytest_cache/' \
		./ $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/
endif
	@echo "==> Upload complete."

remote-push-data:
	@echo "==> Uploading data/ to $(REMOTE_HOST):$(REMOTE_DIR)/data/..."
	@$(SSH) 'mkdir -p $(REMOTE_DIR)/data'
	$(RSYNC) ./data/ $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/data/
	@echo "==> Data upload complete."

remote-pull:
ifdef FILE
	@echo "==> Downloading $(FILE) from $(REMOTE_HOST)..."
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/$(FILE) ./$(FILE)
else
	@echo "==> Downloading results from $(REMOTE_HOST)..."
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/data/ ./data/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/models/ ./models/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/artifacts/tuned_params.json ./artifacts/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/artifacts/tuned_params.original.json ./artifacts/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/artifacts/ipip_bffm_norms.json ./artifacts/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/artifacts/ipip_bffm_norms.meta.json ./artifacts/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/artifacts/variants/ ./artifacts/variants/ 2>/dev/null || true
	$(RSYNC) --exclude='/imago' --exclude='/compact' $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/output/ ./output/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/artifacts/research_summary.json ./artifacts/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/notes/ ./notes/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/figures/ ./figures/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/$(LOGS_DIR)/ ./$(LOGS_DIR)/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/pipeline.log ./pipeline.log 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/pipeline-timing.log ./pipeline-timing.log 2>/dev/null || true
endif
	@echo "==> Download complete."

remote-pull-reference:
	@echo "==> Downloading reference-only results from $(REMOTE_HOST)..."
	@mkdir -p ./artifacts ./artifacts/variants ./data/raw ./data/processed ./models/reference ./output ./logs ./figures
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/data/raw/ ./data/raw/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/data/processed/ipip_bffm.db ./data/processed/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/data/processed/load_metadata.json ./data/processed/ 2>/dev/null || true
	$(RSYNC_DELETE) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/data/processed/canonical_v1/ ./data/processed/canonical_v1/ 2>/dev/null || true
	$(RSYNC_DELETE) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/models/reference/ ./models/reference/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/artifacts/tuned_params.json ./artifacts/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/artifacts/tuned_params.original.json ./artifacts/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/artifacts/ipip_bffm_norms.json ./artifacts/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/artifacts/ipip_bffm_norms.meta.json ./artifacts/ 2>/dev/null || true
	$(RSYNC_DELETE) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/artifacts/variants/reference/ ./artifacts/variants/reference/ 2>/dev/null || true
	$(RSYNC_DELETE) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/output/reference/ ./output/reference/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/output/README.md ./output/ 2>/dev/null || true
	$(RSYNC_DELETE) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/figures/ ./figures/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/$(LOGS_DIR)/train-reference.log ./$(LOGS_DIR)/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/$(LOGS_DIR)/eval-reference.log ./$(LOGS_DIR)/ 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/pipeline.log ./pipeline.log 2>/dev/null || true
	$(RSYNC) $(REMOTE_USER)@$(REMOTE_HOST):$(REMOTE_DIR)/pipeline-timing.log ./pipeline-timing.log 2>/dev/null || true
	@echo "==> Download complete."

remote-reference-preflight:
	@$(PY) scripts/manage_reference_only_workspace.py $(if $(filter 1,$(FORCE)),--force,)

remote-setup:
	@echo "==> Installing dependencies on $(REMOTE_HOST)..."
	$(SSH) -t 'cd $(REMOTE_DIR) && make setup-python'

remote-tune:
	@echo "==> Running 'make tune' on $(REMOTE_HOST)..."
	@echo "    Logs stream live. If disconnected, run: make remote-attach"
	$(SSH) -t 'tmux kill-session -t pipeline 2>/dev/null; \
		cd $(REMOTE_DIR) && \
		tmux new-session -s pipeline \
			"make tune N_JOBS=$(REMOTE_NJOBS) PARALLEL_TRIALS=$(REMOTE_PARALLEL_TRIALS) 2>&1; \
			 echo; echo \">>> Done. Press Enter to close.\"; read"'

REMOTE_TRAIN_PARALLEL ?= 2
REMOTE_TRAIN_NJOBS = $(shell echo $$(( $(REMOTE_NJOBS) / $(REMOTE_TRAIN_PARALLEL) )) )

remote-train:
	@echo "==> Running 'make train' on $(REMOTE_HOST)..."
	@echo "    Config 1 first, then 2-3 in parallel. Domains train concurrently."
	@echo "    train-1: $(REMOTE_NJOBS) cores (all), train-2/3: $(REMOTE_TRAIN_NJOBS) each ($(REMOTE_NJOBS)/$(REMOTE_TRAIN_PARALLEL)), $(REMOTE_PARALLEL_DOMAINS) parallel domains, $(REMOTE_CV_PARALLEL_FOLDS) parallel CV folds"
	@echo "    If disconnected, run: make remote-attach"
	$(SSH) -t 'tmux kill-session -t pipeline 2>/dev/null; \
		cd $(REMOTE_DIR) && \
		tmux new-session -s pipeline \
			"make train N_JOBS=$(REMOTE_TRAIN_NJOBS) PARALLEL_DOMAINS=$(REMOTE_PARALLEL_DOMAINS) CV_PARALLEL_FOLDS=$(REMOTE_CV_PARALLEL_FOLDS) TRAIN_PARALLEL=$(REMOTE_TRAIN_PARALLEL) 2>&1; \
			 echo; echo \">>> Done. Press Enter to close.\"; read"'

remote-research-eval:
	@echo "==> Running 'make research-eval' on $(REMOTE_HOST)..."
	@echo "    Variant parallelism: $(REMOTE_RESEARCH_EVAL_PARALLEL)"
	@echo "    Logs stream live. If disconnected, run: make remote-attach"
	$(SSH) -t 'tmux kill-session -t pipeline 2>/dev/null; \
		cd $(REMOTE_DIR) && \
		tmux new-session -s pipeline \
			"make research-eval RESEARCH_EVAL_PARALLEL=$(REMOTE_RESEARCH_EVAL_PARALLEL) 2>&1; \
			 echo; echo \">>> Done. Press Enter to close.\"; read"'

remote-attach:
	@echo "==> Attaching to tmux session on $(REMOTE_HOST)..."
	$(SSH) -t 'tmux attach -t pipeline'

remote-status:
	@echo "==> Instance status:"
	@$(SSH) 'uptime && echo && ps aux | head -20'

remote-all: remote-push remote-setup
	@echo "==> Starting full pipeline on $(REMOTE_HOST) (detached tmux)..."
	$(SSH) 'rm -f $(REMOTE_DIR)/.pipeline-exit-code && rm -rf $(REMOTE_DIR)/.pipeline-checkpoints && \
		tmux kill-session -t pipeline 2>/dev/null || true && \
		tmux new-session -d -s pipeline \
				"cd $(REMOTE_DIR) && \
				 TUNE_N_JOBS=$(REMOTE_NJOBS) \
				 TRAIN_N_JOBS=$(REMOTE_TRAIN_NJOBS) \
				 PARALLEL_TRIALS=$(REMOTE_PARALLEL_TRIALS) \
				 PARALLEL_DOMAINS=$(REMOTE_PARALLEL_DOMAINS) \
				 CV_PARALLEL_FOLDS=$(REMOTE_CV_PARALLEL_FOLDS) \
				 RESEARCH_EVAL_PARALLEL=$(REMOTE_RESEARCH_EVAL_PARALLEL) \
				 TRAIN_PARALLEL=$(REMOTE_TRAIN_PARALLEL) \
				 bash scripts/run-pipeline.sh; echo \$$? > .pipeline-exit-code"'
	@echo "==> Attaching to live pipeline output (Ctrl+B D to detach)..."
	@sleep 2
	-$(SSH) -t 'tmux attach -t pipeline'
	@echo "==> Polling for completion every 60s (timeout: $(REMOTE_POLL_MAX) min)..."
	@POLL_N=0; \
	CHECKPOINTS="norms prepare correlations tune train research-eval figures"; \
	PULLED_CHECKPOINTS=""; \
	while true; do \
			for STAGE in $$CHECKPOINTS; do \
				case " $$PULLED_CHECKPOINTS " in *" $$STAGE "*) continue ;; esac; \
				if $(SSH) 'test -f $(REMOTE_DIR)/.pipeline-checkpoints/'"$$STAGE"'.done' 2>/dev/null; then \
					echo "==> Checkpoint '$$STAGE' reached. Pulling intermediate results..."; \
					if "$${MAKE:-make}" remote-pull; then \
						PULLED_CHECKPOINTS="$$PULLED_CHECKPOINTS $$STAGE"; \
					else \
						echo "==> WARNING: Intermediate pull for '$$STAGE' failed. Will retry."; \
					fi; \
				fi; \
		done; \
		if $(SSH) 'test -f $(REMOTE_DIR)/.pipeline-exit-code' 2>/dev/null; then \
			break; \
		fi; \
		POLL_N=$$((POLL_N + 1)); \
		if [ "$$POLL_N" -ge "$(REMOTE_POLL_MAX)" ]; then \
			echo "==> ERROR: Polling timed out after $(REMOTE_POLL_MAX) minutes."; \
			echo "    Instance still running — check: make infra-ssh"; \
			exit 1; \
		fi; \
		sleep 60; \
	done
	@EXIT_CODE=$$($(SSH) 'cat $(REMOTE_DIR)/.pipeline-exit-code'); \
	if [ "$$EXIT_CODE" != "0" ]; then \
		echo "==> ERROR: Pipeline failed (exit code $$EXIT_CODE)."; \
		echo "    Check: make infra-ssh, then: cat $(REMOTE_DIR)/pipeline.log"; \
		exit 1; \
	fi
	@echo "==> Pipeline succeeded. Pulling results..."
	@"$${MAKE:-make}" remote-pull
	@echo "==> Tearing down infrastructure..."
	@"$${MAKE:-make}" infra-down
	@echo "==> Done. Infrastructure destroyed."

remote-reference: remote-reference-preflight remote-push remote-setup
	@echo "==> Starting reference-only pipeline on $(REMOTE_HOST) (detached tmux)..."
	$(SSH) 'rm -f $(REMOTE_DIR)/.pipeline-exit-code && rm -rf $(REMOTE_DIR)/.pipeline-checkpoints && \
		rm -rf $(REMOTE_DIR)/models/reference $(REMOTE_DIR)/artifacts/variants/reference $(REMOTE_DIR)/output/reference $(REMOTE_DIR)/figures && \
		rm -f $(REMOTE_DIR)/output/README.md $(REMOTE_DIR)/artifacts/research_summary.json $(REMOTE_DIR)/notes/NOTES.md $(REMOTE_DIR)/$(LOGS_DIR)/train-reference.log $(REMOTE_DIR)/$(LOGS_DIR)/eval-reference.log && \
		mkdir -p $(REMOTE_DIR)/models/reference $(REMOTE_DIR)/artifacts/variants/reference $(REMOTE_DIR)/output/reference $(REMOTE_DIR)/figures $(REMOTE_DIR)/$(LOGS_DIR) $(REMOTE_DIR)/data/processed/canonical_v1 && \
		: > $(REMOTE_DIR)/output/README.md && : > $(REMOTE_DIR)/$(LOGS_DIR)/train-reference.log && : > $(REMOTE_DIR)/$(LOGS_DIR)/eval-reference.log && \
		tmux kill-session -t pipeline 2>/dev/null || true && \
		tmux new-session -d -s pipeline \
				"cd $(REMOTE_DIR) && \
				 TUNE_N_JOBS=$(REMOTE_NJOBS) \
				 TRAIN_N_JOBS=$(REMOTE_NJOBS) \
				 PARALLEL_TRIALS=$(REMOTE_PARALLEL_TRIALS) \
				 PARALLEL_DOMAINS=$(REMOTE_PARALLEL_DOMAINS) \
				 CV_PARALLEL_FOLDS=$(REMOTE_CV_PARALLEL_FOLDS) \
				 RESEARCH_EVAL_PARALLEL=$(REMOTE_RESEARCH_EVAL_PARALLEL) \
				 bash scripts/run-pipeline.sh --reference-only; echo \$$? > .pipeline-exit-code"'
	@echo "==> Attaching to live pipeline output (Ctrl+B D to detach)..."
	@sleep 2
	-$(SSH) -t 'tmux attach -t pipeline'
	@echo "==> Polling for completion every 60s (timeout: $(REMOTE_POLL_MAX) min)..."
	@POLL_N=0; \
	CHECKPOINTS="norms prepare correlations tune train research-eval figures"; \
	PULLED_CHECKPOINTS=""; \
	while true; do \
			for STAGE in $$CHECKPOINTS; do \
				case " $$PULLED_CHECKPOINTS " in *" $$STAGE "*) continue ;; esac; \
				if $(SSH) 'test -f $(REMOTE_DIR)/.pipeline-checkpoints/'"$$STAGE"'.done' 2>/dev/null; then \
					echo "==> Checkpoint '$$STAGE' reached. Pulling intermediate results..."; \
					if "$${MAKE:-make}" remote-pull-reference; then \
						PULLED_CHECKPOINTS="$$PULLED_CHECKPOINTS $$STAGE"; \
					else \
						echo "==> WARNING: Intermediate pull for '$$STAGE' failed. Will retry."; \
					fi; \
				fi; \
		done; \
		if $(SSH) 'test -f $(REMOTE_DIR)/.pipeline-exit-code' 2>/dev/null; then \
			break; \
		fi; \
		POLL_N=$$((POLL_N + 1)); \
		if [ "$$POLL_N" -ge "$(REMOTE_POLL_MAX)" ]; then \
			echo "==> ERROR: Polling timed out after $(REMOTE_POLL_MAX) minutes."; \
			echo "    Instance still running — check: make infra-ssh"; \
			exit 1; \
		fi; \
		sleep 60; \
	done
	@EXIT_CODE=$$($(SSH) 'cat $(REMOTE_DIR)/.pipeline-exit-code'); \
	if [ "$$EXIT_CODE" != "0" ]; then \
		echo "==> ERROR: Reference-only pipeline failed (exit code $$EXIT_CODE)."; \
		echo "    Check: make infra-ssh, then: cat $(REMOTE_DIR)/pipeline.log"; \
		exit 1; \
	fi
	@echo "==> Reference-only pipeline succeeded. Pulling results..."
	@"$${MAKE:-make}" remote-pull-reference
	@echo "==> Tearing down infrastructure..."
	@"$${MAKE:-make}" infra-down
	@echo "==> Done. Infrastructure destroyed."

remote-all-1: remote-push remote-setup
	@echo "==> Starting phase 1 (download through tune) on $(REMOTE_HOST)..."
	$(SSH) 'rm -f $(REMOTE_DIR)/.pipeline-exit-code && \
		tmux kill-session -t pipeline 2>/dev/null || true && \
		tmux new-session -d -s pipeline \
				"cd $(REMOTE_DIR) && \
				 TUNE_N_JOBS=$(REMOTE_NJOBS) \
				 TRAIN_N_JOBS=$(REMOTE_TRAIN_NJOBS) \
				 PARALLEL_TRIALS=$(REMOTE_PARALLEL_TRIALS) \
				 PARALLEL_DOMAINS=$(REMOTE_PARALLEL_DOMAINS) \
				 CV_PARALLEL_FOLDS=$(REMOTE_CV_PARALLEL_FOLDS) \
				 RESEARCH_EVAL_PARALLEL=$(REMOTE_RESEARCH_EVAL_PARALLEL) \
				 TRAIN_PARALLEL=$(REMOTE_TRAIN_PARALLEL) \
				 bash scripts/run-pipeline.sh --end-stage tune; echo \$$? > .pipeline-exit-code"'
	@echo "==> Attaching to live pipeline output (Ctrl+B D to detach)..."
	@sleep 2
	-$(SSH) -t 'tmux attach -t pipeline'
	@echo "==> Polling for completion every 60s (timeout: $(REMOTE_POLL_MAX) min)..."
	@POLL_N=0; \
	while true; do \
		sleep 60; \
		POLL_N=$$((POLL_N + 1)); \
		if $(SSH) 'test -f $(REMOTE_DIR)/.pipeline-exit-code' 2>/dev/null; then \
			break; \
		fi; \
		if [ "$$POLL_N" -ge "$(REMOTE_POLL_MAX)" ]; then \
			echo "==> ERROR: Polling timed out after $(REMOTE_POLL_MAX) minutes."; \
			echo "    Instance still running — check: make infra-ssh"; \
			exit 1; \
		fi; \
	done
	@EXIT_CODE=$$($(SSH) 'cat $(REMOTE_DIR)/.pipeline-exit-code'); \
	if [ "$$EXIT_CODE" != "0" ]; then \
		echo "==> ERROR: Phase 1 failed (exit code $$EXIT_CODE)."; \
		echo "    Check: make infra-ssh, then: cat $(REMOTE_DIR)/pipeline.log"; \
		exit 1; \
	fi
	@echo "==> Phase 1 complete. Pulling results..."
	@"$${MAKE:-make}" remote-pull
	@echo "==> Tearing down infrastructure..."
	@"$${MAKE:-make}" infra-down
	@echo "==> Phase 1 done. Infrastructure destroyed."
	@echo "    To continue: make infra-up && make remote-all-2"

remote-all-2:
	@echo "==> Starting phase 2 (train through figures) on $(REMOTE_HOST)..."
	$(SSH) 'rm -f $(REMOTE_DIR)/.pipeline-exit-code && \
		tmux kill-session -t pipeline 2>/dev/null || true && \
		tmux new-session -d -s pipeline \
				"cd $(REMOTE_DIR) && \
				 TUNE_N_JOBS=$(REMOTE_NJOBS) \
				 TRAIN_N_JOBS=$(REMOTE_TRAIN_NJOBS) \
				 PARALLEL_TRIALS=$(REMOTE_PARALLEL_TRIALS) \
				 PARALLEL_DOMAINS=$(REMOTE_PARALLEL_DOMAINS) \
				 CV_PARALLEL_FOLDS=$(REMOTE_CV_PARALLEL_FOLDS) \
				 RESEARCH_EVAL_PARALLEL=$(REMOTE_RESEARCH_EVAL_PARALLEL) \
				 TRAIN_PARALLEL=$(REMOTE_TRAIN_PARALLEL) \
				 bash scripts/run-pipeline.sh --start-stage train; echo \$$? > .pipeline-exit-code"'
	@echo "==> Attaching to live pipeline output (Ctrl+B D to detach)..."
	@sleep 2
	-$(SSH) -t 'tmux attach -t pipeline'
	@echo "==> Polling for completion every 60s (timeout: $(REMOTE_POLL_MAX) min)..."
	@POLL_N=0; \
	while true; do \
		sleep 60; \
		POLL_N=$$((POLL_N + 1)); \
		if $(SSH) 'test -f $(REMOTE_DIR)/.pipeline-exit-code' 2>/dev/null; then \
			break; \
		fi; \
		if [ "$$POLL_N" -ge "$(REMOTE_POLL_MAX)" ]; then \
			echo "==> ERROR: Polling timed out after $(REMOTE_POLL_MAX) minutes."; \
			echo "    Instance still running — check: make infra-ssh"; \
			exit 1; \
		fi; \
	done
	@EXIT_CODE=$$($(SSH) 'cat $(REMOTE_DIR)/.pipeline-exit-code'); \
	if [ "$$EXIT_CODE" != "0" ]; then \
		echo "==> ERROR: Phase 2 failed (exit code $$EXIT_CODE)."; \
		echo "    Check: make infra-ssh, then: cat $(REMOTE_DIR)/pipeline.log"; \
		exit 1; \
	fi
	@echo "==> Phase 2 succeeded. Pulling results..."
	@"$${MAKE:-make}" remote-pull
	@echo "==> Tearing down infrastructure..."
	@"$${MAKE:-make}" infra-down
	@echo "==> Done. Infrastructure destroyed."

# ---------------------------------------------------------------------------
# Two-phase GPU/CPU workflow
# ---------------------------------------------------------------------------

remote-1-gpu:
	@echo "==> Phase 1 (GPU): Pushing source + artifacts to GPU instance..."
	@printf '%s\n' '$(shell git rev-parse HEAD 2>/dev/null || echo unknown)' > .git-hash
	$(GPU_RSYNC) \
		--exclude='/.compact' \
		--exclude='/reports' \
		--exclude='.venv/' \
		--exclude='__pycache__/' \
		--exclude='node_modules/' \
		--exclude='.git/' \
		--exclude='*.pyc' \
		--exclude='.terraform/' \
		--exclude='*.tfstate' \
		--exclude='*.tfstate.backup' \
		--exclude='.terraform.lock.hcl' \
		--exclude='terraform.tfvars' \
		--exclude='.env' \
		--exclude='.DS_Store' \
		--exclude='.claude/settings.local.json' \
		--exclude='data/' \
		--exclude='artifacts/variants/' \
		--exclude='artifacts/ipip_bffm_norms.meta.json' \
		--exclude='artifacts/research_summary.json' \
		--exclude='output/' \
		--exclude='figures/' \
		--exclude='notes/' \
		--exclude='.backup/' \
		--exclude='$(LOGS_DIR)/' \
		--exclude='web/' \
		--exclude='.pytest_cache/' \
		./ $(GPU_USER)@$(GPU_HOST):$(GPU_DIR)/
	@echo "==> Setting up venv on GPU instance..."
	$(GPU_SSH) -t 'cd $(GPU_DIR) && make setup-python'
	@echo "==> Starting pipeline (download through train, GPU) in tmux..."
	$(GPU_SSH) 'rm -f $(GPU_DIR)/.pipeline-exit-code && \
		tmux kill-session -t pipeline 2>/dev/null || true && \
		tmux new-session -d -s pipeline \
				"cd $(GPU_DIR) && \
				 GPU=1 \
				 PARALLEL_TRIALS=1 \
				 PARALLEL_DOMAINS=1 \
				 CV_PARALLEL_FOLDS=1 \
				 TRAIN_PARALLEL=1 \
				 bash scripts/run-pipeline.sh --end-stage train --gpu; echo \$$? > .pipeline-exit-code"'
	@echo "==> Attaching to live pipeline output (Ctrl+B D to detach)..."
	@sleep 2
	-$(GPU_SSH) -t 'tmux attach -t pipeline'
	@echo "==> Polling for completion every 60s (timeout: $(REMOTE_POLL_MAX) min)..."
	@POLL_N=0; \
	while true; do \
		sleep 60; \
		POLL_N=$$((POLL_N + 1)); \
		if $(GPU_SSH) 'test -f $(GPU_DIR)/.pipeline-exit-code' 2>/dev/null; then \
			break; \
		fi; \
		if [ "$$POLL_N" -ge "$(REMOTE_POLL_MAX)" ]; then \
			echo "==> ERROR: Polling timed out after $(REMOTE_POLL_MAX) minutes."; \
			echo "    Instance still running — check: make infra-gpu-ssh"; \
			exit 1; \
		fi; \
	done
	@EXIT_CODE=$$($(GPU_SSH) 'cat $(GPU_DIR)/.pipeline-exit-code'); \
	if [ "$$EXIT_CODE" != "0" ]; then \
		echo "==> ERROR: GPU pipeline failed (exit code $$EXIT_CODE)."; \
		echo "    Instance left running for debugging: make infra-gpu-ssh"; \
		exit 1; \
	fi
	@echo "==> GPU pipeline succeeded. Pulling models and artifacts..."
	$(GPU_RSYNC) $(GPU_USER)@$(GPU_HOST):$(GPU_DIR)/models/ ./models/
	$(GPU_RSYNC) $(GPU_USER)@$(GPU_HOST):$(GPU_DIR)/artifacts/tuned_params.json ./artifacts/ 2>/dev/null || true
	$(GPU_RSYNC) $(GPU_USER)@$(GPU_HOST):$(GPU_DIR)/artifacts/tuned_params.original.json ./artifacts/ 2>/dev/null || true
	$(GPU_RSYNC) $(GPU_USER)@$(GPU_HOST):$(GPU_DIR)/artifacts/ipip_bffm_norms.json ./artifacts/ 2>/dev/null || true
	$(GPU_RSYNC) $(GPU_USER)@$(GPU_HOST):$(GPU_DIR)/$(LOGS_DIR)/ ./$(LOGS_DIR)/ 2>/dev/null || true
	$(GPU_RSYNC) $(GPU_USER)@$(GPU_HOST):$(GPU_DIR)/pipeline.log ./pipeline-gpu.log 2>/dev/null || true
	$(GPU_RSYNC) $(GPU_USER)@$(GPU_HOST):$(GPU_DIR)/pipeline-timing.log ./pipeline-timing-gpu.log 2>/dev/null || true
	@echo "==> Tearing down GPU infrastructure..."
	@"$${MAKE:-make}" infra-gpu-down
	@echo "==> Phase 1 (GPU) complete. Models and artifacts pulled locally."
	@echo "    Continue with: make infra-cpu-up && make remote-2-cpu"

remote-2-cpu: remote-push remote-setup
	@echo "==> Phase 2 (CPU): Starting eval + export pipeline..."
	$(SSH) 'rm -f $(REMOTE_DIR)/.pipeline-exit-code && \
		tmux kill-session -t pipeline 2>/dev/null || true && \
		tmux new-session -d -s pipeline \
				"cd $(REMOTE_DIR) && \
				 . .venv/bin/activate && \
				 make download load norms norms-check prepare correlations && \
				 make research-eval RESEARCH_EVAL_PARALLEL=$(REMOTE_RESEARCH_EVAL_PARALLEL) && \
				 make export-all notes figures; \
				 echo \$$? > .pipeline-exit-code"'
	@echo "==> Attaching to live pipeline output (Ctrl+B D to detach)..."
	@sleep 2
	-$(SSH) -t 'tmux attach -t pipeline'
	@echo "==> Polling for completion every 60s (timeout: $(REMOTE_POLL_MAX) min)..."
	@POLL_N=0; \
	while true; do \
		sleep 60; \
		POLL_N=$$((POLL_N + 1)); \
		if $(SSH) 'test -f $(REMOTE_DIR)/.pipeline-exit-code' 2>/dev/null; then \
			break; \
		fi; \
		if [ "$$POLL_N" -ge "$(REMOTE_POLL_MAX)" ]; then \
			echo "==> ERROR: Polling timed out after $(REMOTE_POLL_MAX) minutes."; \
			echo "    Instance still running — check: make infra-cpu-ssh"; \
			exit 1; \
		fi; \
	done
	@EXIT_CODE=$$($(SSH) 'cat $(REMOTE_DIR)/.pipeline-exit-code'); \
	if [ "$$EXIT_CODE" != "0" ]; then \
		echo "==> ERROR: CPU pipeline failed (exit code $$EXIT_CODE)."; \
		echo "    Instance left running for debugging: make infra-cpu-ssh"; \
		exit 1; \
	fi
	@echo "==> CPU pipeline succeeded. Pulling results..."
	@"$${MAKE:-make}" remote-pull
	@echo "==> Tearing down CPU infrastructure..."
	@"$${MAKE:-make}" infra-cpu-down
	@echo "==> Phase 2 (CPU) complete. All results pulled locally."
