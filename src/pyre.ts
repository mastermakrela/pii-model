// Python str/re semantics in JS. Offsets everywhere are code points, as in Python; Txt maps them to UTF-16.
import rules from "../model/rules.json";

// Python's \w and \s (str patterns); equal to Python's tables up to its Unicode version (rules.unicode.unidata_version)
export const W = "\\p{L}\\p{N}_";
export const S = "\\t\\n\\v\\f\\r \\x1c-\\x1f\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const KEEP_IN_CLASS = "\\]^-[";
const KEEP_OUTSIDE = "^$\\.*+?()[]{}|/";

/** Python re source -> JS (u flag) source. Throws on anything it does not know, rather than guessing. */
export function translate(p: string): string {
  let out = "", inClass = false;
  for (let i = 0; i < p.length; i++) {
    const c = p[i];
    if (!inClass && c === "[") {
      if (p.startsWith("[^\\W\\d_]", i)) { out += "[\\p{L}\\p{Nl}\\p{No}]"; i += 7; continue; }
      if (p.startsWith("[^\\W_]", i)) { out += "[\\p{L}\\p{N}]"; i += 5; continue; }
      inClass = true; out += c; continue;
    }
    if (inClass && c === "]") { inClass = false; out += c; continue; }
    if (!inClass && c === "$") { out += "(?=\\n?$)"; continue; }
    if (!inClass && c === ".") { out += "[^\\n]"; continue; }
    if (c !== "\\") { out += c; continue; }
    const n = p[++i];
    if (n === "w") out += inClass ? W : `[${W}]`;
    else if (n === "d") out += "\\p{Nd}";
    else if (n === "D") out += "\\P{Nd}";
    else if (n === "s") out += inClass ? S : `[${S}]`;
    else if (n === "W" && !inClass) out += `[^${W}]`;
    else if (n === "S" && !inClass) out += `[^${S}]`;
    else if (n === "b" && !inClass) out += `(?:(?<=[${W}])(?![${W}])|(?<![${W}])(?=[${W}]))`;
    else if (n === "Z" && !inClass) out += "$";
    else if ("ntrfv123456789".includes(n)) out += "\\" + n;
    else if (/[A-Za-z0-9]/.test(n)) throw new Error(`unsupported escape \\${n} in ${p}`);
    else out += ((inClass ? KEEP_IN_CLASS : KEEP_OUTSIDE).includes(n) ? "\\" : "") + n;
  }
  return out;
}

/** A compiled Python pattern: search / match(pos) / fullmatch / finditer on UTF-16 strings. */
export class Re {
  private re: RegExp; private g: RegExp; private y: RegExp; private f: RegExp;
  constructor(src: string, private icase = false, js = false) {
    const t = js ? src : translate(src), f = icase ? "ui" : "u";
    this.re = new RegExp(t, f); this.g = new RegExp(t, f + "g"); this.y = new RegExp(t, f + "y");
    this.f = new RegExp(`^(?:${t})$`, f); // lets the pattern backtrack to the end, as fullmatch does; a match() of full length does not
  }
  // Python's re.I also equates i with dotless ı and dotted İ (JS case folding does not); same length, so offsets hold
  private src(s: string) { return this.icase ? s.replace(/[İı]/g, "i") : s; }
  search(s: string) { return this.re.exec(this.src(s)); }
  test(s: string) { return this.re.test(this.src(s)); }
  match(s: string, u = 0) { this.y.lastIndex = u; return this.y.exec(this.src(s)); }
  full(s: string) { return this.f.test(this.src(s)); }
  all(s: string) { return [...this.src(s).matchAll(this.g)]; }
  sub(s: string, f: (m: string) => string) { if (this.icase) throw new Error("sub on re.I"); return s.replace(this.g, f); }
}

export const re = (p: [string, boolean]) => new Re(p[0], p[1]);

/** A text indexed by code points. */
export class Txt {
  readonly n: number;
  private c2u: Int32Array | null = null;
  private u2c: Int32Array | null = null;
  constructor(readonly s: string) {
    if (!/[\uD800-\uDFFF]/.test(s)) { this.n = s.length; return; }
    const c2u = new Int32Array(s.length + 1), u2c = new Int32Array(s.length + 1);
    let cp = 0, u = 0;
    while (u < s.length) {
      c2u[cp] = u; u2c[u] = cp;
      const pair = s.charCodeAt(u) >= 0xd800 && s.charCodeAt(u) < 0xdc00 && u + 1 < s.length && (s.charCodeAt(u + 1) & 0xfc00) === 0xdc00;
      if (pair) u2c[u + 1] = cp;
      u += pair ? 2 : 1; cp++;
    }
    c2u[cp] = u; u2c[u] = cp;
    this.n = cp; this.c2u = c2u.subarray(0, cp + 1); this.u2c = u2c;
  }
  u(cp: number) { return this.c2u ? this.c2u[cp] : cp; }
  c(u: number) { return this.u2c ? this.u2c[u] : u; }
  sl(a: number, b: number) {
    const cl = (x: number) => Math.min(Math.max(x, 0), this.n);
    return this.s.slice(this.u(cl(a)), this.u(cl(b)));
  }
  ch(i: number) { return this.sl(i, i + 1); }
  /** [start, end) in code points of a match on this.s */
  span(m: RegExpExecArray | RegExpMatchArray) { return [this.c(m.index!), this.c(m.index! + m[0].length)] as const; }
}

export const cps = (s: string) => Array.from(s);
export const cpLen = (s: string) => { let n = 0; for (const _ of s) n++; return n; };
export const pySplit = (s: string) => s.split(new RegExp(`[${S}]+`, "u")).filter(Boolean);

const FOLD: Record<string, string> = rules.unicode.casefold;
export const casefold = (s: string) => { let o = ""; for (const ch of s) o += FOLD[ch.codePointAt(0)!] ?? ch.toLowerCase(); return o; };

const DIGIT_EXTRA = new Set<number>(rules.unicode.digit_not_decimal);
const ZEROS: number[] = rules.unicode.decimal_zeros;
const ND = /^\p{Nd}$/u, ALPHA = /^\p{L}$/u, UPPER = /^\p{Uppercase}$/u, ALNUM = /^[\p{L}\p{N}]$/u;
export const isDigit = (ch: string) => ND.test(ch) || DIGIT_EXTRA.has(ch.codePointAt(0)!);
export const isAlpha = (ch: string) => ALPHA.test(ch);
export const isUpper = (ch: string) => UPPER.test(ch);
export const isAlnum = (ch: string) => ALNUM.test(ch);
export const isDigitStr = (s: string) => s.length > 0 && cps(s).every(isDigit);
/** Python int() of a decimal digit (any script): decimal digits come in runs of ten from a zero. */
export const digit = (ch: string) => {
  const cp = ch.codePointAt(0)!;
  if (cp >= 48 && cp <= 57) return cp - 48;
  let z = 0;
  for (const x of ZEROS) if (x <= cp) z = x;
  return cp - z;
};
export const pyInt = (s: string) => cps(s).reduce((v, ch) => v * 10 + digit(ch), 0);
