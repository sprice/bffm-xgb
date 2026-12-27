// Imago by Superfive. Offline Big Five scoring for Node.js. Run this file to check all synthetic examples.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { deepStrictEqual } from "node:assert/strict";
import * as ort from "onnxruntime-node";
import { standardNormalCDF } from "../../typescript/erf.ts";

type Form = "mini_ipip" | "bffm_50";
type Scores = Record<string, { percentile: number; lower: number; upper: number }>;
const here = fileURLToPath(new URL(".", import.meta.url));
const read = (path: string) => JSON.parse(readFileSync(path, "utf8"));

export async function loadImago(directory = here) {
  const config = read(join(directory, "config.json"));
  const questions = readFileSync(join(directory, "questionnaire.json"));
  if (createHash("sha256").update(questions).digest("hex") !== config.questionnaire_sha256) {
    throw new Error("questionnaire.json does not match config.json");
  }
  const questionnaire = JSON.parse(questions.toString("utf8"));
  const bytes = readFileSync(join(directory, "model.onnx"));
  if (createHash("sha256").update(bytes).digest("hex") !== config.model_sha256) {
    throw new Error("model.onnx does not match config.json");
  }
  const rules = readFileSync(join(directory, "adaptive.json"));
  if (createHash("sha256").update(rules).digest("hex") !== config.adaptive_sha256) {
    throw new Error("adaptive.json does not match config.json");
  }
  const policy = JSON.parse(rules.toString("utf8"));
  const model = await ort.InferenceSession.create(bytes, {
    interOpNumThreads: 1, intraOpNumThreads: 1,
    executionMode: "sequential", executionProviders: ["cpu"],
  });

  async function predict(form: Form, responses: Record<string, number>): Promise<Scores> {
    if (!Object.hasOwn(questionnaire.forms, form)) throw new Error("Unknown form");
    return score(form, responses, questionnaire.forms[form].items);
  }

  async function score(form: Form | "adaptive_25", responses: Record<string, number>, required: string[]): Promise<Scores> {
    if (Object.keys(responses).length !== required.length ||
        required.some(id => !Object.hasOwn(responses, id))) {
      throw new Error("Supply exactly the required item IDs");
    }
    const x = new Float32Array(50).fill(NaN);
    config.input.feature_names.forEach((id: string, i: number) => {
      if (!Object.hasOwn(responses, id)) return;
      const answer = responses[id];
      if (!Number.isInteger(answer) || answer < 1 || answer > 5) {
        throw new Error(`Expected an integer from 1 to 5 for ${id}`);
      }
      x[i] = questionnaire.items[id].reverse_keyed ? 6 - answer : answer;
    });
    const output = await model.run({ input: new ort.Tensor("float32", x, [1, 50]) }, ["scores"]);
    const raw = Array.from(output.scores.data as Float32Array);
    if (raw.length !== 15 || !raw.every(Number.isFinite)) throw new Error("Invalid model output");
    const result: Scores = {};
    const round = (x: number) => Number(x.toFixed(1));
    config.domains.forEach((d: string, i: number) => {
      const { mean, sd } = config.norms[d];
      let [lo, mid, hi] = raw.slice(3 * i, 3 * i + 3)
        .map(v => 100 * standardNormalCDF((v - mean) / sd)).sort((a, b) => a - b);
      const scale = config.interval_scales[form][d];
      if (scale !== 1) {
        const half = (hi - lo) * scale / 2;
        lo = Math.max(0, mid - half);
        hi = Math.min(100, mid + half);
      }
      result[d] = { percentile: round(mid), lower: round(lo), upper: round(hi) };
    });
    return result;
  }

  async function startAdaptive(responses: Record<string, number>) {
    const first = { ...responses };
    const initial = await predict("mini_ipip", first);
    const domains: string[] = config.domains;
    const gains = domains.map(d => {
      const rule = policy.traits[d];
      const width = Math.round(10 * (initial[d].upper - initial[d].lower));
      const bin = rule.upper_bounds.filter((bound: number) => bound < width).length;
      return rule.gains[bin];
    });
    let best = -Infinity;
    let counts: number[] = [];
    function search(prefix: number[], left: number, gain: number) {
      if (prefix.length === domains.length) {
        if (left === 0 && gain > best) {
          best = gain;
          counts = prefix;
        }
        return;
      }
      for (let n = 0; n <= Math.min(left, policy.cap); n++) {
        search([...prefix, n], left - n, gain + gains[prefix.length][n]);
      }
    }
    search([], policy.budget, 0);
    const ids: string[] = [];
    for (let j = 0; j < policy.cap; j++) {
      domains.forEach((d, i) => {
        if (counts[i] > j) ids.push(policy.traits[d].ranked[j]);
      });
    }
    async function finish(extra: Record<string, number>) {
      if (Object.keys(extra).length !== ids.length || ids.some(id => !Object.hasOwn(extra, id))) {
        throw new Error("Supply exactly the five selected follow-up answers");
      }
      return score("adaptive_25", { ...first, ...extra }, [...Object.keys(first), ...ids]);
    }
    return { ids: Object.freeze(ids), finish };
  }
  return Object.assign(predict, { startAdaptive });
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const predict = await loadImago();
  const cases = read(join(here, "test-vectors.json"));
  for (const test of cases) {
    if (test.form === "adaptive_25") {
      const { ids, finish } = await predict.startAdaptive(test.responses);
      deepStrictEqual(ids, Object.keys(test.followups), test.name);
      deepStrictEqual(await finish(test.followups), test.expected, test.name);
    } else {
      deepStrictEqual(await predict(test.form, test.responses), test.expected, test.name);
    }
  }
  console.log(JSON.stringify(cases[0].expected, null, 2));
  console.log(`Verified ${cases.length} synthetic profiles`);
}
