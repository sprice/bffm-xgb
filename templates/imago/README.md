---
language: en
license: cc0-1.0
pipeline_tag: tabular-regression
tags:
  - imago
  - superfive
  - personality
  - onnx
  - onnxruntime
  - xgboost
  - big-five
  - mini-ipip
  - ipip
  - psychometrics
---

<!-- BEGIN:identity -->
<!-- END:identity -->

Imago estimates scores on the 50-item IPIP Big-Five Factor Markers questionnaire from 20, 25 or 50 responses. The model runs locally in a single ONNX file. Scoring requires no network connection, so answers can stay on the device.

<!-- BEGIN:release_facts -->
<!-- END:release_facts -->

## Overview

For each trait, Imago returns an estimated percentile and a prediction interval. With 20 or 25 answers, it estimates the scores a person might have received on the 50-item questionnaire. With all 50 answers, you can also calculate the conventional scores directly.

**Who is the comparison group?** Imago compares scores with people who chose to take an online personality test at the [Open-Source Psychometrics Project (OSPP)](https://openpsychometrics.org/_rawdata/). This self-selected sample does not represent the general population.

## Quick start

<!-- BEGIN:download -->
<!-- END:download -->

<!-- BEGIN:quickstart -->
<!-- END:quickstart -->

Each command checks synthetic profiles against `test-vectors.json` and prints the first result. Keep `model.onnx`, `config.json`, `questionnaire.json` and `adaptive.json` together with your chosen example. For integration, pin the repository revision so that the files stay in sync.

## Supported assessments

<!-- BEGIN:forms -->
<!-- END:forms -->
- `adaptive_25` starts with the same Mini-IPIP items and selects five follow-ups from the remaining 30 questions.

Use the form ID that matches the questions you asked. All three forms use the same model file.

## Scoring responses

For adaptive scoring, start with `mini_ipip`. Read the selected form's item IDs in presentation order from `questionnaire.json`. Look up each prompt in `items` by ID. Ask for one integer per question on the five-point scale, with **1 = Disagree, 3 = Neutral, 5 = Agree**. Keep original answers and reject duplicate IDs during collection. Give the example scorer a complete map of IDs to answers. It handles key direction and input order.

In Python, replace the sample responses with your own dictionary.

```python
import json
from pathlib import Path
from example import Imago

scorer = Imago()
case = json.loads(Path("test-vectors.json").read_text())[0]
print(scorer.predict(case["form"], case["responses"]))
```

In a Node.js TypeScript file in the same folder, load the session once and reuse the returned function.

```typescript
import { readFileSync } from "node:fs";
import { loadImago } from "./example.ts";

const predict = await loadImago();
const [sample] = JSON.parse(readFileSync("test-vectors.json", "utf8"));
console.log(await predict(sample.form, sample.responses));
```

## Adaptive 25

After the first 20 answers, the scorer returns five question IDs in presentation order. Look up their prompts in `questionnaire.json`. Pass just those five new answers to the returned function. Keep this function within the current assessment. If an initial response changes, restart selection and collect the new follow-ups.

Try the two calls using the first adaptive example in `test-vectors.json` with the setup above.

```python
sample = next(c for c in json.loads(Path("test-vectors.json").read_text()) if c["form"] == "adaptive_25")
ids, finish = scorer.start_adaptive(sample["responses"])
print(ids)
print(finish(sample["followups"]))
```

```typescript
const cases = JSON.parse(readFileSync("test-vectors.json", "utf8"));
const adaptive = cases.find((c: { form: string }) => c.form === "adaptive_25");
const { ids, finish } = await predict.startAdaptive(adaptive.responses);
console.log(ids);
console.log(await finish(adaptive.followups));
```

Within each trait the follow-up order is fixed. The first model call estimates interval widths. For each trait, subtract the rounded lower endpoint from the rounded upper endpoint in tenths of a percentile point. Use the first inclusive upper bound in `adaptive.json` that covers this width, or the last row for larger widths. Each row gives estimated error reductions for zero through five additional questions in units of 0.0001 percentile points.

Choose the allocation with the highest sum of gains subject to the budget and per-trait cap. Break ties by the lexicographically smallest count vector in configuration domain order. Ask each selected trait's first question in domain order, then its second if allocated, and continue by rank. The second model call scores all 25 answers.

## Understanding results

<!-- BEGIN:result -->
<!-- END:result -->

When displaying a percentile, name the comparison group next to the score. For example, **“Your estimated Extraversion score is around the 80th percentile compared with online volunteers in Imago’s training sample.”**

Imago estimates percentiles using a normal distribution fitted to the training sample. An 80th percentile estimate does not mean that exactly 80% of respondents scored lower. Avoid claims about how someone ranks among all people or among your own users. Higher Emotional Stability points in the opposite direction to Neuroticism.

The bounds estimate where the full questionnaire score might fall. The model targets 90% coverage for **each trait**. Individual estimates can be imprecise, and all five intervals need not cover at once.

## Performance and validation

### How close are the estimates?

Mean absolute error is the average distance from the conventional score in percentile points. Smaller is better. With all 50 responses, you can calculate that score directly by averaging each trait's ten keyed answers and applying its percentile conversion. Imago learns an approximation of this formula.

**Mini-IPIP baseline.** We averaged the four keyed answers per trait, scoring Emotional Stability in the direction of the 50-item questionnaire. For this comparison, we converted those averages to percentiles using a normal distribution fitted to each trait's four-item scores in Imago's training sample. Imago 20 uses the same questions and predicts the full questionnaire's percentiles.

<!-- BEGIN:performance -->
<!-- END:performance -->

### How often does the predicted range contain the score?

Interval coverage measures how often the conventional score falls between the predicted lower and upper bounds. The target is 90% per trait. Suppose Imago estimates 70.0 with a range of 69.9–70.1. A conventional score of 70.2 falls outside that range even though the estimate is only 0.2 points away.

The examples round estimates and bounds to one decimal place. The table compares both versions against the same unrounded conventional scores. Width and coverage use unrounded predictions unless marked otherwise.

<!-- BEGIN:intervals -->
<!-- END:intervals -->

### What the comparison measures

We ranked follow-ups on a training subsample and used separate validation subsets to estimate gains and select the cap. We simulated the shorter forms by selecting answers from one 50-question sitting. Those answers contribute to the comparison score, which raises agreement. Standalone administration and adaptive question order require prospective validation. The same test split has been examined in earlier studies.

These results measure agreement with the full questionnaire. They cannot establish how accurately the questionnaire captures someone's underlying personality.

## Technical specification

<!-- BEGIN:interface -->
<!-- END:interface -->

Use the examples as the reference implementation for sorting, calibration and rounding. Test your implementation against the synthetic vectors before using real data. The published examples target Python and Node.js on CPU. Other runtimes need independent compatibility checks.

## Intended use and limitations

Designed for voluntary self-reflection and low-stakes feedback in English. Avoid diagnosis, hiring, screening or other consequential decisions. The reference sample may differ from your audience. Independent test-retest reliability, performance in other languages and equivalence across groups have not been established. Keep responses private and make storage and transmission choices clear to respondents.

## Research and methodology

Imago uses XGBoost to estimate three quantiles for each of the five trait scores. Training used the [Open-Source Psychometrics Project's IPIP Big Five Factor Markers dataset](https://openpsychometrics.org/_rawdata/), specifically the [November 8, 2018 release](https://openpsychometrics.org/_rawdata/IPIP-FFM-data-8Nov2018.zip) (`IPIP-FFM-data-8Nov2018.zip`).

All three assessments use the same reference group. The means and standard deviations in `config.json` come from full 50-item scores in the training split. Validation and test respondents were excluded from these calculations.

<!-- BEGIN:source -->
<!-- END:source -->

See also the [original research models](https://huggingface.co/shawnprice/bffm-xgb), [Mini-IPIP key](https://ipip.ori.org/MiniIPIPKey.htm) and [full questionnaire key](https://ipip.ori.org/newBigFive5broadKey.htm).

## License and attribution

The model, configuration and synthetic test vectors use CC0 1.0. The examples and documentation use the MIT license. See [NOTICES.md](NOTICES.md) and [LICENSE](LICENSE) for attribution, the dataset's separate terms and third-party notices.

## About Superfive

[Superfive](https://superfive.co) uses Imago to help people explore their Big Five personality traits.
