// scripts/mask.py with its defaults (propagate_names=True, strict_person=False): spans -> numbered placeholders and back.
import rules from "../model/rules.json";
import { casefold, cpLen, cps, isAlnum, isUpper, pySplit, Re, re, S, translate, Txt, W } from "./pyre";
import { normalize, type Span } from "./tagger";

const STRUCTURED = new Set(rules.structured), NOT_NAME = new Set(rules.not_name);
const TOKEN = re(rules.patterns.mask._TOKEN as [string, boolean]);
const PLACEHOLDER = re(rules.patterns.mask._PLACEHOLDER as [string, boolean]);
const EXISTING = re(rules.patterns.mask._EXISTING as [string, boolean]);
const STRUCT_SEP = new RegExp(translate("[\\s\\-/.()]"), "gu");
const WORD = new RegExp(`^[${W}]$`, "u");

export type Mapping = Record<string, string[]>;

const norm = (label: string, surface: string) =>
  STRUCTURED.has(label) ? casefold(surface.replace(STRUCT_SEP, "")) : casefold(pySplit(surface).join(" "));
const tokens = (s: string) => TOKEN.all(s).map((m) => m[0]);

const canonical = (m: string) => m.replaceAll("\\", "").replaceAll(" ", "_").toUpperCase();

/** placeholders the text already contains */
const existing = (T: Txt) => PLACEHOLDER.all(T.s).filter((m) => EXISTING.all(m[0].replaceAll("\\", "")).length).map((m) => T.span(m));

/** the spans without the placeholders the text already contains */
export const outsidePlaceholders = <S extends Span>(T: Txt, spans: S[]) => outside(T, spans, existing(T));

/** the spans without the (sorted) holes; what is left of a cut span must hold a letter or digit */
export function outside<S extends Span>(T: Txt, spans: S[], holes: (readonly [number, number])[]): S[] {
  return spans.flatMap((s) => {
    const inside = holes.filter(([a, b]) => a < s.end && s.start < b);
    if (!inside.length) return [s];
    const edges = [s.start, ...inside.flat(), s.end], out: S[] = [];
    for (let i = 0; i < edges.length; i += 2) {
      let a = edges[i], b = edges[i + 1];
      while (a < b && !isAlnum(T.ch(a))) a++;
      while (a < b && !isAlnum(T.ch(b - 1))) b--;
      if (a < b) out.push({ ...s, start: a, end: b });
    }
    return out;
  });
}

function checked(T: Txt, spans: Span[]) {
  const out = [...spans].sort((a, b) => a.start - b.start || a.end - b.end);
  let prev = 0;
  for (const s of out) {
    if (!(0 <= s.start && s.start < s.end && s.end <= T.n)) throw new Error(`span out of range: ${JSON.stringify(s)}`);
    if (s.start < prev) throw new Error(`overlapping spans at ${JSON.stringify(s)}`);
    prev = s.end;
  }
  return outsidePlaceholders(T, out);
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
  const taken = [...base.map((s) => [s.start, s.end] as const), ...existing(T)].sort((a, b) => a[0] - b[0]);
  const starts = taken.map(([a]) => a), ends = taken.map(([, b]) => b), out = [...base];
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

/** Matches on normalize(text) and cuts from `text`, so everything outside the masked parts stays as it was. */
export function mask(text: string, spans: Span[]): [string, Mapping] {
  const T = new Txt(text), N = new Txt(normalize(text));
  const all = propagate(N, spans), surfaces = all.map((s) => N.sl(s.start, s.end));
  // PERSON: a mention whose name tokens are a subset of exactly one maximal longer known name joins that name
  const personKey = (surface: string): Key => {
    const toks = [...new Set(tokens(surface).map(casefold))].filter((t) => !NOT_NAME.has(t));
    const set = new Set(toks.length ? toks : ["\0" + norm("PERSON", surface)]);
    return { id: [...set].sort().join("\u0001"), set };
  };
  const known = new Map<string, Key>();
  all.forEach((s, i) => { if (s.label === "PERSON") { const k = personKey(surfaces[i]); known.set(k.id, k); } });
  const fullName = (key: Key) => {
    const supers = [...known.values()].filter((k) => subset(key, k));
    const maximal = supers.filter((k) => !supers.some((o) => subset(k, o)));
    return maximal.length === 1 ? maximal[0] : key;
  };
  const numbers = new Map<string, number>(), perLabel = new Map<string, number>(), mapping: Mapping = {};
  for (const m of PLACEHOLDER.all(text)) { // numbers start above the highest one the text already uses
    const [, label, n] = canonical(m[0]).match(/^\[(.+)_(\d+)\]$/)!;
    if (n.length <= 3) perLabel.set(label, Math.max(perLabel.get(label) ?? 0, +n)); // as EXISTING: "[Phone 17612345]" is a phone number
  }
  let out = "", pos = 0;
  all.forEach((s, i) => {
    const ident = s.label === "PERSON" ? fullName(personKey(surfaces[i])).id : norm(s.label, surfaces[i]);
    const k = s.label + "\u0002" + ident;
    if (!numbers.has(k)) { perLabel.set(s.label, (perLabel.get(s.label) ?? 0) + 1); numbers.set(k, perLabel.get(s.label)!); }
    const ph = `[${s.label}_${numbers.get(k)}]`;
    (mapping[ph] ??= []).push(T.sl(s.start, s.end));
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
    for (const ph of PLACEHOLDER.all(part).map((m) => canonical(m[0])))
      if (Object.hasOwn(mapping, ph)) { const u = used.get(ph) ?? 0; (own[ph] ??= []).push(mapping[ph][u]); used.set(ph, u + 1); }
    return [part, own];
  });
}

/**
 * Placeholders back, in the masked text itself or in an LLM's answer. The masked text gets the exact surface of each
 * occurrence; in an answer each placeholder becomes its longest surface. Pass `masked` to tell the two apart; without it,
 * a text that holds every placeholder as often as the mapping does is taken for the masked text.
 */
export function restore(text: string, mapping: Mapping, masked?: string) {
  const seen = new Map<string, number>(), used = new Map<string, number>();
  for (const m of PLACEHOLDER.all(text)) { const ph = canonical(m[0]); seen.set(ph, (seen.get(ph) ?? 0) + 1); }
  const exact = masked !== undefined ? text === masked : Object.entries(mapping).every(([ph, s]) => seen.get(ph) === s.length);
  return PLACEHOLDER.sub(text, (m) => {
    const ph = canonical(m), surfaces = Object.hasOwn(mapping, ph) ? mapping[ph] : undefined;
    if (!surfaces) return m;
    if (exact) { const u = (used.get(ph) ?? 0) + 1; used.set(ph, u); return surfaces[u - 1]; }
    return surfaces.reduce((best, s) => (cpLen(s) > cpLen(best) ? s : best));
  });
}
