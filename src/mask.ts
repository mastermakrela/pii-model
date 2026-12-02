// scripts/mask.py with its defaults (propagate_names=True, strict_person=False): spans -> numbered placeholders and back.
import rules from "../model/rules.json";
import { casefold, cpLen, cps, isUpper, pySplit, Re, re, S, translate, Txt, W } from "./pyre";
import type { Span } from "./tagger";

const STRUCTURED = new Set(rules.structured), NOT_NAME = new Set(rules.not_name);
const TOKEN = re(rules.patterns.mask._TOKEN as [string, boolean]);
const PLACEHOLDER = re(rules.patterns.mask._PLACEHOLDER as [string, boolean]);
const STRUCT_SEP = new RegExp(translate("[\\s\\-/.()]"), "gu");
const WORD = new RegExp(`^[${W}]$`, "u");

export type Mapping = Record<string, string[]>;

const norm = (label: string, surface: string) =>
  STRUCTURED.has(label) ? casefold(surface.replace(STRUCT_SEP, "")) : casefold(pySplit(surface).join(" "));
const tokens = (s: string) => TOKEN.all(s).map((m) => m[0]);

function checked(T: Txt, spans: Span[]) {
  const out = [...spans].sort((a, b) => a.start - b.start || a.end - b.end);
  let prev = 0;
  for (const s of out) {
    if (!(0 <= s.start && s.start < s.end && s.end <= T.n)) throw new Error(`span out of range: ${JSON.stringify(s)}`);
    if (s.start < prev) throw new Error(`overlapping spans at ${JSON.stringify(s)}`);
    prev = s.end;
  }
  return out;
}

const esc = (s: string) => s.replace(/[\^$\\.*+?()[\]{}|/]/g, "\\$&");
function pattern(surface: string, isName: boolean) {
  const body = isName ? pySplit(surface).map(esc).join(`[${S}]+`) : esc(surface), c = cps(surface);
  return new Re((WORD.test(c[0]) ? `(?<![${W}])` : "") + body + (WORD.test(c[c.length - 1]) ? `(?![${W}])` : ""), false, true);
}

function bisectRight(a: number[], x: number) {
  let lo = 0, hi = a.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (x < a[mid]) hi = mid; else lo = mid + 1; }
  return lo;
}

/** spans + the other occurrences of every found entity; non-overlapping, sorted */
export function propagate(T: Txt, spans: Span[]): Span[] {
  const base = checked(T, spans);
  const patterns = new Map<string, [string, string, boolean]>();
  const add = (label: string, surface: string, isName: boolean) => {
    const k = JSON.stringify([label, surface, isName]);
    if (!patterns.has(k)) patterns.set(k, [label, surface, isName]);
  };
  for (const s of base) {
    const surface = T.sl(s.start, s.end);
    if (s.label !== "PERSON") { add(s.label, surface, false); continue; }
    if (pySplit(surface).length) add("PERSON", pySplit(surface).join(" "), true);
    for (const tok of tokens(surface)) if (cpLen(tok) >= 3 && isUpper(cps(tok)[0]) && !NOT_NAME.has(casefold(tok))) add("PERSON", tok, true);
  }
  const cands: Span[] = [];
  for (const [label, surface, isName] of patterns.values())
    for (const m of pattern(surface, isName).all(T.s)) { const [start, end] = T.span(m); cands.push({ start, end, label }); }
  // existing spans first, then the longest candidates, so a full name beats its own tokens
  const starts = base.map((s) => s.start), ends = base.map((s) => s.end), out = [...base];
  cands.sort((a, b) => a.start - a.end - (b.start - b.end) || a.start - b.start);
  for (const c of cands) {
    const i = bisectRight(starts, c.start);
    if ((i > 0 && ends[i - 1] > c.start) || (i < starts.length && starts[i] < c.end)) continue;
    starts.splice(i, 0, c.start); ends.splice(i, 0, c.end); out.push(c);
  }
  return out.sort((a, b) => a.start - b.start);
}

type Key = { id: string; set: Set<string> };
const subset = (a: Key, b: Key) => a.set.size < b.set.size && [...a.set].every((x) => b.set.has(x));

export function mask(text: string, spans: Span[]): [string, Mapping] {
  const T = new Txt(text);
  const all = propagate(T, spans), surfaces = all.map((s) => T.sl(s.start, s.end));
  // PERSON: a mention whose name tokens are a subset of exactly one maximal longer known name joins that name
  const personKey = (surface: string): Key => {
    const toks = [...new Set(tokens(surface).map(casefold))].filter((t) => !NOT_NAME.has(t));
    const set = new Set(toks.length ? toks : ["\0" + norm("PERSON", surface)]);
    return { id: [...set].sort().join("\u0001"), set };
  };
  const known = new Map<string, Key>();
  all.forEach((s, i) => { if (s.label === "PERSON") { const k = personKey(surfaces[i]); known.set(k.id, k); } });
  const canonical = (key: Key) => {
    const supers = [...known.values()].filter((k) => subset(key, k));
    const maximal = supers.filter((k) => !supers.some((o) => subset(k, o)));
    return maximal.length === 1 ? maximal[0] : key;
  };
  const numbers = new Map<string, number>(), perLabel = new Map<string, number>(), mapping: Mapping = {};
  let out = "", pos = 0;
  all.forEach((s, i) => {
    const ident = s.label === "PERSON" ? canonical(personKey(surfaces[i])).id : norm(s.label, surfaces[i]);
    const k = s.label + "\u0002" + ident;
    if (!numbers.has(k)) { perLabel.set(s.label, (perLabel.get(s.label) ?? 0) + 1); numbers.set(k, perLabel.get(s.label)!); }
    const ph = `[${s.label}_${numbers.get(k)}]`;
    (mapping[ph] ??= []).push(surfaces[i]);
    out += T.sl(pos, s.start) + ph;
    pos = s.end;
  });
  return [out + T.sl(pos, T.n), mapping];
}

/** mask() over several documents with one numbering; one (masked, mapping) per document */
export function maskMany(texts: string[], spansPerText: Span[][]): [string, Mapping][] {
  const sep = "\n\0\n"; // \0 is not \w, so no name pattern or word boundary reaches across documents
  if (texts.some((t) => t.includes(sep))) throw new Error("a document contains the internal separator \\n\\0\\n");
  const shifted: Span[] = [];
  let offset = 0;
  texts.forEach((t, i) => {
    const T = new Txt(t);
    for (const s of checked(T, spansPerText[i])) shifted.push({ ...s, start: s.start + offset, end: s.end + offset });
    offset += T.n + sep.length;
  });
  const [masked, mapping] = mask(texts.join(sep), shifted);
  const used = new Map<string, number>();
  return masked.split(sep).map((part) => {
    const own: Mapping = {};
    for (const ph of PLACEHOLDER.all(part).map((m) => m[0]))
      if (Object.hasOwn(mapping, ph)) { const u = used.get(ph) ?? 0; (own[ph] ??= []).push(mapping[ph][u]); used.set(ph, u + 1); }
    return [part, own];
  });
}

/** placeholders back; an answer with another count of a placeholder gets its longest surface everywhere */
export function restore(masked: string, mapping: Mapping) {
  const seen = new Map<string, number>(), used = new Map<string, number>();
  for (const m of PLACEHOLDER.all(masked)) seen.set(m[0], (seen.get(m[0]) ?? 0) + 1);
  return PLACEHOLDER.sub(masked, (ph) => {
    const surfaces = Object.hasOwn(mapping, ph) ? mapping[ph] : undefined;
    if (!surfaces) return ph;
    if (seen.get(ph) === surfaces.length) { const u = (used.get(ph) ?? 0) + 1; used.set(ph, u); return surfaces[u - 1]; }
    return surfaces.reduce((best, s) => (cpLen(s) > cpLen(best) ? s : best));
  });
}
