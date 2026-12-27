# Build and publish Imago by Superfive

The release contains one optimized 50-input ONNX graph for the full BFFM-50, the fixed 20-item Mini-IPIP and Imago Adaptive 25. The new public model repository is `slowworks/imago`. The multi-variant research release remains in `shawnprice/bffm-xgb`.

## Build from a completed experiment

Use the same checkout that contains the accepted study. Packaging requires the intact local `.compact/<run-id>/` including the frozen training evidence and all three response splits. The research ZIP alone has no test responses. On a fresh development machine, install the locked Python and Node dependencies with `make setup` first. See the [Mac setup guide](imago.md) for prerequisites.

```sh
make package-imago
make preview-hf-imago
```

Both commands are offline. They need no Hugging Face credentials. The first build resolves `reports/accepted` once, checks the recorded study outputs and creates a temporary release. It converts the accepted graph to ONNX-ML 5, shares feature calculations, normalizes missing-value routes and packs integer attributes. It checks every tree, compares every raw prediction on the Mini-IPIP, full, balanced random 20, fixed 25 and adaptive 25 test inputs, repeats the stress study, measures all three supported forms and tests the public examples. After verification, it installs the public files in `output/imago/` and the local evidence in `reports/imago/`.

The accepted run can differ from `reports/latest` when a later study fails. Pin the run and release version explicitly for a repeatable release. For example, run these commands from the repository root in one shell.

```sh
export RUN_ID=20261214-121352-3b0cb5
export IMAGO_VERSION=1.0.0
make package-imago
make verify-imago
make preview-hf-imago
```

The default version is `1.0.0`. Use a new numeric version such as `1.0.1` for changes to a published release. Repeating a build with the same inputs, run and version verifies the existing files and reruns both examples. A change to the build inputs triggers a fresh local build, even when preparing the same unpublished version. Packaging refuses to overwrite a newer version or locally edited files. Only a fresh build runs the full comparison and stress suite.

The two directories hold one release at a time. A new run or version replaces the previous release after the new files pass verification. The original studies remain in `.compact/`. To keep an older package or recover from local edits, move both directories elsewhere before building.

For a new training study, use `make all-imago`, `make status-imago` and `make resume-imago`. Plain `make all` runs the original multi-variant pipeline. Neither workflow publishes anything.

## Reuse an earlier study

The [original Imago training snapshot](https://github.com/sprice/bffm-xgb/tree/imago-training-20261214-121352-3b0cb5)
preserves the 160 inputs from run `20261214-121352-3b0cb5` and its separate norms lock.
The study recorded Git HEAD `c6ff14e`, but 17 frozen inputs differed from that commit.
Use the snapshot's checksum instructions to verify the exact training files. Its
historical Compact names and Make targets apply only to that snapshot. The release
tag identifies the later evaluation and packaging code. The model card links to
the training snapshot only when the study's input manifest matches its SHA-256.
The archive excludes respondent data and trained weights. A fresh training run
may produce different results.

The training store stays in `.compact/` so existing run IDs and the `reports/accepted` link keep working.
A study completed before the Imago rename retains its original labels and hashes.
Packaging reads that study directly. It leaves all historical files intact and creates
the new Imago distribution separately. An interrupted study still requires the exact
training source and environment it started with.

## How follow-ups are selected

Every person answers the same 20 Mini-IPIP questions first. A single routing decision assigns exactly five more questions, then a second inference scores all 25. The package generates the following data during a fresh build.

1. Using 4,096 reproducibly sampled training profiles, measure all 63 nonempty subsets of the six remaining items in each domain with the other domains held at four answers. Rank all six by comparing all 720 orders. Minimize the weighted sum of full-score percentile errors after each additional item, halving the weight at every step. The sixth position has the same error for every order.
2. Use 20,000 validation profiles to estimate mean error reduction for each ranked prefix of zero through five items, grouping respondents by initial prediction interval width within each trait. Width bins use inclusive decile boundaries on the displayed endpoints in tenths. The table stores cumulative gains in ten-thousandths of a percentile point. This approximates effects across traits as additive.
3. On the remaining validation profiles, simulate all three policies with a limit of two, three or five extra questions per trait. Choose the smallest limit within one paired standard error of the best observed mean absolute error. Five allows any allocation of the budget. Break allocation ties by ascending counts in config domain order.
4. Freeze the policy before measuring test performance. Compare conventional Mini-IPIP scoring, Imago 20, one fixed addition per trait, Imago Adaptive 25 and full-form inference. The local verification report includes trait metrics, large errors, validation results and allocation counts. Only aggregate rules and synthetic examples ship with the release.

The public examples return five question IDs in rank order interleaved across traits and a scoring function bound to the first 20 answers. If an initial answer changes, repeat selection. See the generated card for usage. Short-form results simulate a single 50-question sitting. Evaluate completion rates, question order effects and performance across groups in a separate prospective study.

## Inspect the distribution

```text
output/imago/
  README.md
  model.onnx
  config.json
  questionnaire.json
  adaptive.json
  example.py
  example.ts
  test-vectors.json
  LICENSE
  NOTICES.md

reports/imago/
  release.json           run, version, build inputs and SHA-256 checksums
  verification.json      structure, parity, test metrics and stress hash
```

Only the ten files in `output/imago/` go to the root of the Imago model repository. The research uploader and `make clean` skip this directory. Copy it elsewhere to experiment, since extra files will cause verification to fail.

The distributed examples accept **original** integer answers keyed by item ID. They handle reverse scoring and use the frozen norms and interval scales from the public configuration. Direct graph callers must provide **keyed** values in the 50 input positions. The graph emits raw estimates. The 30 non-Mini positions are NaN on Mini-IPIP. See the generated card for the full contract. The original research wrappers use the original research config from `reports/accepted/`, which has a different layout.

To edit the card, change [the Markdown template](../templates/imago/README.md). Empty named sections are filled by [the release generator](../lib/imago_release.py). Change [the notices](../templates/imago/NOTICES.md) and [the example sources](../examples/imago/) in the repository. The TypeScript CDF implementation and its license notice are inlined during packaging. Do not edit the generated files.

## Review a release candidate

Keep the numeric model version fixed during review. The `RELEASE_CANDIDATE` setting in
[imago_identity.py](../lib/imago_identity.py) controls the model card heading and GitHub
source link. For example, candidate 1 of version 1.0.0 links to `imago-v1.0.0-rc.1`.
For each new review snapshot, increment the candidate number, rebuild, verify and preview.
Commit the reviewed sources and push the matching annotated tag on that commit.
Keep earlier candidate tags intact. Stop at the offline preview during review.
The publisher rejects candidates before reading Hugging Face credentials.

## Publish only when ready

After approval, set `RELEASE_CANDIDATE` to `None` and repeat the build, verification and
preview with the same run and model version. Check the file hashes against the candidate.
For a change limited to removing the candidate label and updating the source link, only
`README.md` should differ. Commit and push the final sources and matching annotated tag
(for example, `imago-v1.0.0`). Confirm the card's GitHub link opens the reviewed commit
before uploading. Run the publisher from that commit with no staged or unstaged
changes to tracked files. It checks the final card link and anonymously resolves
the exact final tag through the GitHub API. A missing, unreachable or mismatched tag
stops the upload. The upload command writes to the public repository.

Review the preview, measured performance and license notices. The project uses CC0 for the model artifacts and MIT for example code and documentation. The original OSPP dataset is excluded. Its research-use statement is separate from our license. Confirm any commercial deployment claims independently.

The publisher targets the existing [slowworks/imago](https://huggingface.co/slowworks/imago) repository. Leave the research project's `HF_REPO_ID` unchanged. Sign in with `hf auth login` using a token with read and write access to this repository, or supply `HF_TOKEN` through a secret manager. The Imago uploader does not load `.env`. Keep credentials out of source, command arguments and chat. Use the same pinned run and version that you reviewed.

**The following command publishes the verified files to slowworks/imago.**

```sh
make upload-hf-imago
```

Publication reruns local verification and requires an existing public, ungated repository. It sends the checked bytes in one commit, then checks the exact file list and downloads all ten files anonymously at that commit. Hugging Face's `.gitattributes` is allowed alongside the release files. Each download bypasses the local cache.

The uploader ignores the research project's destination, branch and reset options. It refuses unrelated files, unknown layouts, changed content at an existing version and version downgrades. It never deletes repositories or remote files. If a network error interrupts verification after a commit, retry with the same run and version. The retry verifies the existing release anonymously without a second commit. Use a newer version to publish different content.
