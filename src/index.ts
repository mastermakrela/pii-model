// Public API. In a browser, prefer the bundled Web Worker (dist/worker.js) so detection stays off the main thread.
import { Tagger } from "./tagger";

export { detect, type Found } from "./detect";
export { mask, maskMany, restore, type Mapping } from "./mask";
export { Txt } from "./pyre";
export { Tagger, type Span } from "./tagger";

/** Loads the model from a directory (URL, or a path relative to the page) holding manifest.json, weights.bin and gazetteer.bloom (this package's model/). */
export async function loadTagger(base: string | URL, fetchFn: typeof fetch = fetch) {
  const root = new URL(base, globalThis.location?.href), file = (f: string) => fetchFn(new URL(f, root));
  const [man, weights, gaz] = await Promise.all([file("manifest.json").then((r) => r.json()), file("weights.bin").then((r) => r.arrayBuffer()),
    file("gazetteer.bloom").then((r) => r.arrayBuffer())]);
  return new Tagger(man, weights, gaz);
}
