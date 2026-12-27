/**
 * Locks the deployed 20-item web form (items.ts) to the canonical evaluated
 * item set. canonical_items.json is the committed source of truth (the
 * Mini-IPIP selection + reverse-key flags from
 * lib.constants.REVERSE_KEYED), shared with the Python/TS runtime tests. If the
 * pipeline's item selection ever drifts from the hand-maintained items.ts, this
 * fails.
 */

import { readFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, it, expect, vi } from "vitest";
import { clearResultsHash, loadResultsHash, saveResultsHash } from "./hooks/use-assessment";
import { ITEMS } from "./items";

const __dirname = dirname(fileURLToPath(import.meta.url));
// web/src/client -> repo root is three levels up.
const canonical = JSON.parse(
  readFileSync(
    resolve(__dirname, "..", "..", "..", "tests", "fixtures", "golden", "canonical_items.json"),
    "utf-8"
  )
) as { mini_ipip_20: string[]; reverse_keyed: Record<string, boolean> };

describe("deployed 20-item form vs canonical set", () => {
  it("keeps saved results separate from the previous questionnaire", () => {
    const storage = new Map([["bffm-results", "previous"]]);
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => storage.get(key) ?? null,
      setItem: (key: string, value: string) => storage.set(key, value),
      removeItem: (key: string) => storage.delete(key),
    });
    try {
      expect(loadResultsHash()).toBeNull();
      saveResultsHash("current");
      expect(loadResultsHash()).toBe("current");
      clearResultsHash();
      expect(loadResultsHash()).toBeNull();
      expect(storage.get("bffm-results")).toBe("previous");
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("has exactly 20 items", () => {
    expect(ITEMS).toHaveLength(20);
    expect(canonical.mini_ipip_20).toHaveLength(20);
  });

  it("item id set equals the canonical Mini-IPIP set", () => {
    const webIds = new Set(ITEMS.map((i) => i.id));
    const canonicalIds = new Set(canonical.mini_ipip_20);
    expect(webIds).toEqual(canonicalIds);
  });

  it("each item's reverse-key flag matches lib.constants.REVERSE_KEYED", () => {
    for (const item of ITEMS) {
      expect(item.isReverseKeyed).toBe(canonical.reverse_keyed[item.id]);
    }
  });
});
