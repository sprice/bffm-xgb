import { ITEMS } from "../client/items";
import { existsSync, readFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, it, expect, beforeAll, afterAll } from "vitest";
import { IPIPBFFMPredictor } from "./predictor";
import { reverseScore } from "./reverse-score";

const __dirname = dirname(fileURLToPath(import.meta.url));

// Model lives in web/model (symlink or copy) or fallback to output/reference.
// In CI, MODEL_DIR is set to the committed tests/fixtures/golden bundle.
const MODEL_DIR =
  process.env.MODEL_DIR ||
  resolve(__dirname, "..", "..", "model");
const HAS_MODEL = existsSync(resolve(MODEL_DIR, "config.json"));

// REQUIRE_ARTIFACTS=1 (set in CI) turns a missing model into a hard failure, so
// these real-inference tests can never silently vanish into a green skip.
if (process.env.REQUIRE_ARTIFACTS === "1" && !HAS_MODEL) {
  throw new Error(
    `REQUIRE_ARTIFACTS=1 but no model.config.json found at MODEL_DIR=${MODEL_DIR}`
  );
}

// The committed golden fixture is trained on synthetic data, so directional
// "high input -> high percentile" assertions (which encode the REAL model's
// learned personality structure) are meaningful only against the real model.
const IS_FIXTURE =
  HAS_MODEL &&
  JSON.parse(readFileSync(resolve(MODEL_DIR, "config.json"), "utf-8"))
    ?.provenance?.git_hash === "fixture";

const DOMAINS = ["ext", "agr", "csn", "est", "opn"] as const;
const QUANTILES = ["q05", "q50", "q95"] as const;

// 20-item assessment matching web/src/client/items.ts
const ALL_HIGH = Object.fromEntries(ITEMS.map(({id}) => [id, 5]));
const ALL_LOW = Object.fromEntries(ITEMS.map(({id}) => [id, 1]));
const MIXED = Object.fromEntries(ITEMS.map(({id}, i) => [id, 1 + i % 5]));

let predictor: IPIPBFFMPredictor;

beforeAll(async () => {
  if (!HAS_MODEL) return;
  predictor = await IPIPBFFMPredictor.create(MODEL_DIR);
}, 30_000);

afterAll(() => {
  predictor?.dispose();
});

describe.skipIf(!HAS_MODEL)("Web scoring pipeline", () => {
  it("all percentiles are in [0, 100]", async () => {
    for (const input of [ALL_HIGH, ALL_LOW, MIXED]) {
      const scored = reverseScore(input);
      const result = await predictor.predict(scored);
      for (const domain of DOMAINS) {
        for (const q of QUANTILES) {
          expect(result[domain].percentile[q]).toBeGreaterThanOrEqual(0);
          expect(result[domain].percentile[q]).toBeLessThanOrEqual(100);
        }
      }
    }
  });

  it("quantile ordering: q05 <= q50 <= q95", async () => {
    for (const input of [ALL_HIGH, ALL_LOW, MIXED]) {
      const scored = reverseScore(input);
      const result = await predictor.predict(scored);
      for (const domain of DOMAINS) {
        expect(result[domain].percentile.q05).toBeLessThanOrEqual(
          result[domain].percentile.q50
        );
        expect(result[domain].percentile.q50).toBeLessThanOrEqual(
          result[domain].percentile.q95
        );
      }
    }
  });

  // Directional behavior reflects the REAL model's learned structure; skip
  // against the synthetic golden fixture (which has no meaningful direction).
  it.skipIf(IS_FIXTURE)("correctly keyed extremes move every trait in the expected direction", async () => {
    for (const high of [false, true]) {
      const responses = Object.fromEntries(ITEMS.map(item =>
        [item.id, high !== item.isReverseKeyed ? 5 : 1]));
      const result = await predictor.predict(reverseScore(responses));
      for (const domain of DOMAINS) {
        if (high) expect(result[domain].percentile.q50).toBeGreaterThan(50);
        else expect(result[domain].percentile.q50).toBeLessThan(50);
      }
    }
  });

  it("results contain all five domains", async () => {
    const scored = reverseScore(MIXED);
    const result = await predictor.predict(scored);
    for (const domain of DOMAINS) {
      expect(result[domain]).toBeDefined();
      expect(result[domain].raw).toBeDefined();
      expect(result[domain].percentile).toBeDefined();
    }
  });

  it("raw scores are finite numbers", async () => {
    const scored = reverseScore(MIXED);
    const result = await predictor.predict(scored);
    for (const domain of DOMAINS) {
      for (const q of QUANTILES) {
        expect(Number.isFinite(result[domain].raw[q])).toBe(true);
        expect(Number.isFinite(result[domain].percentile[q])).toBe(true);
      }
    }
  });
});
