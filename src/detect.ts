// demo/server.py detect(): normalise, split on "\n---\n", tag + validators + post rule + merge per document, mask with one numbering.
import rules from "../model/rules.json";
import { mask, maskMany, outsidePlaceholders, restore, type Mapping } from "./mask";
import { cpLen, Txt } from "./pyre";
import { find, merge, refine } from "./rules";
import { compose, normalize, Tagger, type Span } from "./tagger";

/** score: how sure the model is, for its own spans only (mean over the parts of best entity logit minus the O logit) */
export type Found = Span & { text: string; source: "model" | "validator"; score?: number };

/** A model span from this score on makes containsPII "yes". Chosen on dev sets, so it may move with the model. */
const SURE_SCORE = 3;

/** Offsets are code points of the returned `text`: the input with composed umlauts and without invisible characters. */
export function detect(tagger: Tagger, raw: string, shared = true) {
  const t0 = performance.now(), text = compose(raw), sep = rules.doc_sep, nt = tagger.man.tags.length;
  const docs: string[] = [], seps: string[] = [], docSpans: Span[][] = [], spans: Found[] = [];
  let offset = 0, u = 0; // code points, UTF-16 units; normalize() changes neither count
  for (const doc of normalize(text).split(sep)) {
    const T = new Txt(doc), { parts, tags, logits } = tagger.run(T);
    const [model, validators] = refine(T, parts, tags, find(T, tagger.man.validators), tagger.man.post, tagger.man.labels);
    const fromValidator = new Set(validators.map((v) => `${v.start},${v.end},${v.label}`));
    const found = outsidePlaceholders(T, merge(model, validators));
    const end = u + doc.length, original = new Txt(text.slice(u, end));
    docs.push(original.s); seps.push(text.slice(end, end + sep.length)); docSpans.push(found);
    let p = 0;
    const score = (s: Span) => { // called in text order, so p only moves forward
      while (parts[p][1] <= s.start) p++;
      let sum = 0, q = p;
      for (; q < parts.length && parts[q][0] < s.end; q++) sum += Math.max(...logits.subarray(q * nt + 1, (q + 1) * nt)) - logits[q * nt];
      return sum / (q - p);
    };
    for (const s of found)
      spans.push({ ...s, start: s.start + offset, end: s.end + offset, text: original.sl(s.start, s.end),
        ...(fromValidator.has(`${s.start},${s.end},${s.label}`) ? { source: "validator" } : { source: "model", score: score(s) }) });
    offset += T.n + cpLen(sep);
    u = end + sep.length;
  }
  const masks = shared ? maskMany(docs, docSpans) : docs.map((d, i) => mask(d, docSpans[i]));
  const join = (part: (m: string, mp: Mapping) => string) => masks.map(([m, mp], i) => part(m, mp) + seps[i]).join("");
  const masked = join((m) => m), restored = join((m, mp) => restore(m, mp, m));
  const mappings = masks.map(([, mp]) => mp), mapping: Mapping = {};
  if (shared || docs.length === 1)
    for (const mp of mappings) for (const [ph, surfaces] of Object.entries(mp)) (mapping[ph] ??= []).push(...surfaces);
  const containsPII: "yes" | "maybe" | "no" = !spans.length ? "no"
    : spans.some((s) => s.source === "validator" || s.score! >= SURE_SCORE) ? "yes" : "maybe";
  return { text, spans, containsPII, masked, restored, roundtrip: restored === text, ms: performance.now() - t0,
    /** for the whole text; empty when several documents are numbered on their own (then use `mappings`) */
    mapping, mappings };
}
