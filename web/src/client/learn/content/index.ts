import type { Chapter } from "../types";
import { callout } from "./helpers";

import { chapter01Orientation } from "./chapters/ch01-orientation";
import { chapter02Psychometrics } from "./chapters/ch02-psychometrics";
import { chapter03Stats } from "./chapters/ch03-stats";
import { chapter04Map } from "./chapters/ch04-map";
import { chapter05DataPipeline } from "./chapters/ch05-data-pipeline";
import { chapter06ItemAnalysis } from "./chapters/ch06-item-analysis";
import { chapter07Xgboost } from "./chapters/ch07-xgboost";
import { chapter08Tuning } from "./chapters/ch08-tuning";
import { chapter09Training } from "./chapters/ch09-training";
import { chapter10Evaluation } from "./chapters/ch10-eval";
import { chapter11Runtime } from "./chapters/ch11-runtime";
import { chapter12SafeChanges } from "./chapters/ch12-safe-changes";

const compactNotes: Record<number, string> = {
  1: "The assessment now asks the published Mini-IPIP questions. The earlier study selected four questions per trait by correlation. Both forms use 20 answers, but their accuracy figures are specific to their questions.",
  2: "Four of the ten answers used to score each trait are already known. We also measure how well the model predicts the mean of the six unseen answers. This helps separate direct overlap from useful prediction.",
  4: "On this branch, make all runs one study in an isolated directory. It produces one ONNX bundle and a separate research report. Publishing is a separate decision.",
  8: "The compact search prioritizes Mini-IPIP recovery and also scores random balanced and complete inputs. It measures the size of finalist graphs after training all three quantiles. The objective below describes the older search.",
  9: "The compact study increases exposure to the Mini-IPIP mask and tests the fixed form in each training fold. It compares item inputs alone with a version that also computes counts, totals and means inside ONNX.",
  10: "Compare the two scorers on identical Mini-IPIP responses. The report measures error and interval coverage on held-out respondents. Synthetic answer patterns test behavior where there is no observed full score.",
  11: "The compact bundle accepts the original 50 positions, including missing answers. Read config.primary_form for the Mini-IPIP IDs. A successful local run places the bundle under reports/accepted.",
  12: "Use make status to inspect progress and make resume after an interruption. If a candidate misses a threshold, the report names the failed checks and the previous accepted model stays available.",
};

export const chapters: Chapter[] = [
  chapter01Orientation,
  chapter02Psychometrics,
  chapter03Stats,
  chapter04Map,
  chapter05DataPipeline,
  chapter06ItemAnalysis,
  chapter07Xgboost,
  chapter08Tuning,
  chapter09Training,
  chapter10Evaluation,
  chapter11Runtime,
  chapter12SafeChanges,
].sort((a, b) => a.order - b.order).map((chapter) => ({
  ...chapter,
  content: callout(
    "repo",
    "Compact Mini-IPIP study",
    (compactNotes[chapter.order] ?? "The compact experiment uses the fixed Mini-IPIP questions.") +
      " The figures below describe the historical reference run.",
  ) + chapter.content,
}));
