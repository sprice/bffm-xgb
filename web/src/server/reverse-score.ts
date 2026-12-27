/**
 * Reverse-scoring for IPIP-BFFM items.
 *
 * The model was trained on data where reverse-keyed items were pre-transformed
 * (6 - raw_value) in pipeline/02_load_sqlite.py. The server must apply the same
 * transform before inference.
 *
 * Source of truth: lib/constants.py REVERSE_KEYED
 */

const REVERSE_KEYED_ITEMS = new Set([
  // EXT: 2, 4, 6, 8, 10
  "ext2", "ext4", "ext6", "ext8", "ext10",
  // AGR: 1, 3, 5, 7
  "agr1", "agr3", "agr5", "agr7",
  // CSN: 2, 4, 6, 8
  "csn2", "csn4", "csn6", "csn8",
  // EST: 1, 3, 5, 6, 7, 8, 9, 10
  "est1", "est3", "est5", "est6", "est7", "est8", "est9", "est10",
  // OPN: 2, 4, 6
  "opn2", "opn4", "opn6",
]);

// Keep the server form in sync with the client mapping via the canonical fixture.
// Production serves the built server without the training artifacts directory.
const MINI_IPIP = new Set([
  "ext1", "ext7", "ext2", "ext4", "agr4", "agr9", "agr7", "agr5",
  "csn5", "csn7", "csn6", "csn4", "est8", "est6", "est2", "est4",
  "opn3", "opn2", "opn4", "opn6",
]);

export function isMiniIpip(keys: string[]): boolean {
  return keys.length === MINI_IPIP.size && [...MINI_IPIP].every(key => keys.includes(key));
}

export function reverseScore(
  responses: Record<string, number>
): Record<string, number> {
  const result: Record<string, number> = Object.create(null);
  for (const [key, value] of Object.entries(responses)) {
    result[key] = REVERSE_KEYED_ITEMS.has(key) ? 6 - value : value;
  }
  return result;
}
