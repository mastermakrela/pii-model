// Public API. In a browser, prefer the bundled Web Worker (dist/worker.js) so detection stays off the main thread.
import { Tagger } from "./tagger";

export { detect, type Found } from "./detect";
export { mask, maskMany, restore, type Mapping } from "./mask";
export { Txt } from "./pyre";
export { Tagger, type Span } from "./tagger";

/** Loads the model from a directory (URL, or a path relative to the page) holding manifest.json, weights.bin and gazetteer.bloom (this package's model/). */
export async function loadTagger(base: string | URL, fetchFn: typeof fetch = fetch) {
  const root = new URL(base, globalThis.location?.href), file = async (f: string) => {
    const url = new URL(f, root), r = await fetchFn(url);
    if (!r.ok) throw new Error(`could not load ${url}: HTTP ${r.status}`);
    return r;
  };
  const [man, weights, gaz] = await Promise.all([file("manifest.json").then((r) => r.json().catch((e) => { throw new Error("manifest.json is not JSON", { cause: e }); })), file("weights.bin").then((r) => r.arrayBuffer()),
    file("gazetteer.bloom").then((r) => r.arrayBuffer())]);
  return new Tagger(man, weights, gaz);
}
