import mapping from "../../../artifacts/mini_ipip_mapping.json";
import { DOMAIN_LABELS, type Item } from "./types";

// The mapping uses the full-scale Emotional Stability orientation.
export const ITEMS: Item[] = mapping.items.map(({id, text, reverse_keyed}) => {
  const domainCode = id.slice(0, 3);
  return {id, text, domainCode, domain: DOMAIN_LABELS[domainCode], isReverseKeyed: reverse_keyed};
});
