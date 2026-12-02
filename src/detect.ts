// demo/server.py detect(): normalise, split on "\n---\n", tag + validators + post rule + merge per document, mask with one numbering.
import rules from "../model/rules.json";
import { mask, maskMany, restore } from "./mask";
import { cpLen, Txt } from "./pyre";
import { find, merge, refine } from "./rules";
import { normalize, Tagger, type Span } from "./tagger";

export type Found = Span & { text: string; source: "model" | "validator" };

export function detect(tagger: Tagger, raw: string, shared = true) {
  const t0 = performance.now(), text = normalize(raw), sep = rules.doc_sep;
  const docs = text.split(sep), docSpans: Span[][] = [], spans: Found[] = [];
  let offset = 0;
  for (const doc of docs) {
    const T = new Txt(doc), { parts, tags } = tagger.run(T);
    const [model, validators] = refine(T, parts, tags, find(T, tagger.man.validators), tagger.man.post, tagger.man.labels);
    const fromValidator = new Set(validators.map((v) => `${v.start},${v.end},${v.label}`));
    const found = merge(model, validators);
    docSpans.push(found);
    for (const s of found)
      spans.push({ ...s, start: s.start + offset, end: s.end + offset, text: T.sl(s.start, s.end),
        source: fromValidator.has(`${s.start},${s.end},${s.label}`) ? "validator" : "model" });
    offset += T.n + cpLen(sep);
  }
  const masks = shared ? maskMany(docs, docSpans) : docs.map((d, i) => mask(d, docSpans[i]));
  const masked = masks.map(([m]) => m).join(sep), restored = masks.map(([m, mp]) => restore(m, mp)).join(sep);
  return { text, spans, masked, restored, roundtrip: restored === text, ms: performance.now() - t0, mappings: masks.map(([, mp]) => mp) };
}
