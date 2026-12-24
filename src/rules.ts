// scripts/baseline.py (+ de_ids checksums), postprocess.refine for the shipped rules, and evaluate.merge.
import rules from "../model/rules.json";
import { cpLen, cps, digit, isAlnum, isAlpha, isDigit, isDigitStr, pyInt, pySplit, re, type Re, Txt } from "./pyre";
import { outside } from "./mask";
import { decode, type Span } from "./tagger";

const B = rules.patterns.baseline, PP = rules.patterns.postprocess;
const [BUSINESS_BEFORE, ID_KEYWORD, CARD_BEFORE, PHONE_KEYWORD, SERVICE_NUMBER, LOOSE_PHONE, DATE_LIKE, EMAIL, IBAN_HEAD,
  IPV4, IPV6, VERSION_BEFORE, CARD, STEUER, SV, AHV, AT_SVNR, ICAO, ID_TOKEN, SV_LOOSE, PLATE_KEYWORD, PLATE_AFTER_KEYWORD,
  PLATE, PHONE, IBAN_TAIL, MAESTRO12, ID_BEFORE, CUE_ID, CUE_ID_TOKEN, CUE_ID2, CUE_VERTRAG2, CUE_NOT_ID, VERTRAG_NOT_ID] = [B.BUSINESS_BEFORE, B.ID_KEYWORD, B.CARD_BEFORE, B.PHONE_KEYWORD,
  B.SERVICE_NUMBER, B.LOOSE_PHONE, B.DATE_LIKE, B.EMAIL, B.IBAN_HEAD, B.IPV4, B.IPV6, B.VERSION_BEFORE, B.CARD, B.STEUER,
  B.SV, B.AHV, B.AT_SVNR, B.ICAO, B.ID_TOKEN, B.SV_LOOSE, B.PLATE_KEYWORD, B.PLATE_AFTER_KEYWORD, B.PLATE, B.PHONE,
  B.IBAN_TAIL, B.MAESTRO12, B.ID_BEFORE, B.CUE_ID, B.CUE_ID_TOKEN, B.CUE_ID2, B.CUE_VERTRAG2, B.CUE_NOT_ID, B.VERTRAG_NOT_ID].map((p) => re(p as [string, boolean]));
const [FLEX_IBAN, FLEX_CARD, FLEX_STEUER, FLEX_SV, FLEX_AT_SVNR, FLEX_IBAN_TAIL, KVNR, BREAK, WIDE_GAP, CARD_CUE, SV_CUE, ID_CUE, GROUP4_BEFORE,
  GROUP4_AFTER] = [B.FLEX_IBAN, B.FLEX_CARD, B.FLEX_STEUER, B.FLEX_SV, B.FLEX_AT_SVNR, B.FLEX_IBAN_TAIL, B.KVNR, B.BREAK, B.WIDE_GAP, B.CARD_CUE,
  B.SV_CUE, B.ID_CUE, B.GROUP4_BEFORE, B.GROUP4_AFTER].map((p) => re(p as [string, boolean]));
const [SECRET_PEM, SECRET_JWT, SECRET_KEY, SECRET_URL, SECRET_CLI, SECRET_LOGIN, SECRET_QUOTED, SECRET_CODES, SECRET_AUTH, SECRET_PIN, SECRET_PIN_BARE,
  SECRET_CVV, SECRET_CUE, SECRET_VALUE, SECRET_DIGITS, SECRET_PLAIN, SECRET_SIGNAL, SECRET_WORD, SECRET_NOT, LINE_END, LINE_BREAK, YEAR] = [B.SECRET_PEM,
  B.SECRET_JWT, B.SECRET_KEY, B.SECRET_URL, B.SECRET_CLI, B.SECRET_LOGIN, B.SECRET_QUOTED, B.SECRET_CODES, B.SECRET_AUTH, B.SECRET_PIN,
  B.SECRET_PIN_BARE, B.SECRET_CVV, B.SECRET_CUE, B.SECRET_VALUE, B.SECRET_DIGITS, B.SECRET_PLAIN, B.SECRET_SIGNAL, B.SECRET_WORD, B.SECRET_NOT,
  B.LINE_END, B.LINE_BREAK, B.YEAR].map((p) => re(p as [string, boolean]));
const [FIELD_BEFORE, CELL_BEFORE, CELL_AFTER, STREET_GAP, STREET_BEFORE, STREET_NOUN, WORD_BEFORE, TIME, SYSLOG, HEX, CODE, UNIT, PORT] = [PP.FIELD_BEFORE, PP.CELL_BEFORE, PP.CELL_AFTER, PP.STREET_GAP, PP.STREET_BEFORE,
  PP.STREET_NOUN, PP.WORD_BEFORE, PP.TIME, PP.SYSLOG, PP.HEX, PP.CODE, PP.UNIT, PP.PORT].map((p) => re(p as [string, boolean]));
const IBAN_LEN: Record<string, number> = rules.iban_len;
const GENERIC_MAILBOX = new Set(rules.generic_mailbox), NOT_A_PLATE = new Set(rules.not_a_plate);

const ASCII_ALNUM = /^[A-Za-z0-9]$/;
const nonDigits = (s: string) => s.replace(/\P{Nd}/gu, "");

const luhn = (d: string) =>
  cps(d).reverse().reduce((tot, c, i) => { const x = digit(c) * (i % 2 ? 2 : 1); return tot + (x > 9 ? x - 9 : x); }, 0) % 10 === 0;
const ean13 = (d: string) => {
  const c = cps(d);
  return (10 - (c.slice(0, 12).reduce((s, ch, i) => s + digit(ch) * (i % 2 ? 3 : 1), 0) % 10)) % 10 === digit(c[12]);
};
function steuerValid(d: string[]) {
  let product = 10;
  for (const ch of d.slice(0, 10)) product = (((digit(ch) + product) % 10 || 10) * 2) % 11;
  return (11 - product) % 10 === digit(d[10]);
}
function steuerOk(s: string) {
  const d = cps(s), counts = new Map<string, number>();
  for (const c of d.slice(0, 10)) counts.set(c, (counts.get(c) ?? 0) + 1);
  const first = [...counts.values()].sort((a, b) => b - a);
  return steuerValid(d) && (first[0] === 2 || first[0] === 3) && (first.length < 2 || first[1] === 1)
    && !d.slice(0, 10).some((_, i) => i < 8 && d[i] === d[i + 1] && d[i + 1] === d[i + 2]);
}
function svCheck(s: string[]) {
  const nums = [...s.slice(0, 8).map(digit), ...String(s[8].codePointAt(0)! - 64).padStart(2, "0").split("").map(Number), ...s.slice(9, 11).map(digit)];
  const w = [2, 1, 2, 5, 7, 1, 2, 1, 2, 1, 2, 1];
  return nums.reduce((t, n, i) => t + Math.floor((n * w[i]) / 10) + ((n * w[i]) % 10), 0) % 10;
}
const icaoCheck = (s: string[]) =>
  s.reduce((t, c, i) => t + (isDigit(c) ? digit(c) : c.codePointAt(0)! - 55) * [7, 3, 1][i % 3], 0) % 10;
function ibanValid(iban: string) {
  const s = iban.replaceAll(" ", ""), r = s.slice(4) + s.slice(0, 4);
  let mod = 0;
  for (const c of r) for (const d of String(parseInt(c, 36))) mod = (mod * 10 + +d) % 97;
  return mod === 1;
}

/** ipaddress.IPv6Address(s) succeeds; only for strings of hex digits and colons (all IPV6 can match) */
export function ipv6Ok(s: string) {
  const parts = s.split(":");
  if (parts.length < 3 || parts.length > 9) return false;
  let skip: number | null = null;
  for (let i = 1; i < parts.length - 1; i++) if (!parts[i]) { if (skip !== null) return false; skip = i; }
  let lo: number, hi: number;
  if (skip !== null) {
    lo = skip; hi = parts.length - skip - 1;
    if (!parts[0]) { lo--; if (lo) return false; }
    if (!parts[parts.length - 1]) { hi--; if (hi) return false; }
    if (lo + hi > 7) return false;
  } else {
    if (parts.length !== 8 || !parts[0] || !parts[7]) return false;
    lo = 8; hi = 0;
  }
  return [...parts.slice(0, lo), ...parts.slice(parts.length - hi)].every((h) => /^[0-9a-fA-F]{1,4}$/.test(h));
}

type Cand = [Span, number];

/** baseline._kvnr_ok */
const kvnrOk = (s: string) =>
  [...String(s.charCodeAt(0) - 64).padStart(2, "0"), ...s.slice(1, 9)].reduce((t, c, i) => { const x = +c * (1 + (i % 2)); return t + (x > 9 ? x - 9 : x); }, 0) % 10 === +s[9];
/** baseline._at_svnr_ok, on 10 digits */
function atSvnrOk(c: string[]) {
  const check = c.reduce((t, x, i) => t + digit(x) * [3, 7, 9, 0, 5, 8, 4, 2, 1, 6][i], 0) % 11, day = pyInt(c[4] + c[5]), month = pyInt(c[6] + c[7]);
  return 1 <= day && day <= 31 && 1 <= month && month <= 12 && check === digit(c[3]) && c[0] !== "0";
}

/** baseline._flex */
function flex(T: Txt, business: (pos: number) => boolean, add: (m: RegExpMatchArray, label: string, prio: number) => void) {
  const raw = (m: RegExpMatchArray) => T.sl(...T.span(m)); // m[0] of an ignore-case pattern has its ı as i
  const alnum = (m: RegExpMatchArray) => raw(m).replace(/[^0-9A-Za-z]/g, "").toUpperCase();
  const cued = (m: RegExpMatchArray, cue: Re) => { const [start] = T.span(m); return cue.test(T.sl(start - 60, start)); };
  const whole = (m: RegExpMatchArray, cue: Re) => BREAK.all(m[0]).length <= 1 && !business(T.span(m)[0]) && (!WIDE_GAP.test(m[0]) || cued(m, cue));
  for (const m of FLEX_IBAN.all(T.s)) if (/^[\0-\x7f]*$/.test(raw(m)) && ibanValid(alnum(m))) add(m, "IBAN", 0);
  for (const m of FLEX_CARD.all(T.s)) {
    const [start] = T.span(m), before = T.sl(start - 8, start);
    const row = GROUP4_BEFORE.test(before) || !!GROUP4_AFTER.match(T.s, m.index! + m[0].length);
    if (whole(m, CARD_CUE) && luhn(alnum(m)) && !FLEX_IBAN_TAIL.test(before) && (!row || cued(m, CARD_CUE))) add(m, "PAYMENT_CARD", 1);
  }
  for (const m of FLEX_STEUER.all(T.s)) if (whole(m, ID_CUE) && steuerOk(alnum(m))) add(m, "ID_NUMBER", 0);
  for (const m of FLEX_SV.all(T.s)) {
    const s = alnum(m), day = +s.slice(2, 4), month = +s.slice(4, 6);
    if (whole(m, ID_CUE) && s.length === 12 && 1 <= day && day <= 81 && 1 <= month && month <= 12 && svCheck([...s.slice(0, 11)]) === +s[11]) add(m, "ID_NUMBER", 0);
  }
  for (const m of FLEX_AT_SVNR.all(T.s)) if (cued(m, SV_CUE) && whole(m, SV_CUE) && atSvnrOk([...alnum(m)])) add(m, "ID_NUMBER", 0);
  for (const m of KVNR.all(T.s)) if (cued(m, ID_CUE) && !business(T.span(m)[0]) && kvnrOk(m[0])) add(m, "ID_NUMBER", 0);
}

const lastGroup = (m: RegExpMatchArray) => m.slice(1).findLast((g) => g !== undefined)!;

/** baseline._secrets: [start, end) of every credential value, in UTF-16 units */
function secrets(s: string): [number, number][] {
  const out: [number, number][] = [];
  for (const pat of [SECRET_PEM, SECRET_JWT, SECRET_KEY, SECRET_URL, SECRET_CLI, SECRET_LOGIN, SECRET_QUOTED, SECRET_CODES, SECRET_AUTH, SECRET_PIN,
    SECRET_PIN_BARE, SECRET_CVV])
    for (const m of pat.all(s)) {
      const v = lastGroup(m), end = m.index! + m[0].length;
      if (([SECRET_URL, SECRET_CLI, SECRET_QUOTED].includes(pat) && SECRET_NOT.full(v)) || (pat === SECRET_AUTH && !SECRET_SIGNAL.test(v))) continue;
      if ((pat === SECRET_PIN || pat === SECRET_CVV) && m[0].includes("\n") && !LINE_BREAK.match(s, end)) continue; // "PIN:\n10115 Berlin"
      out.push([end - v.length, end]);
    }
  for (const m of SECRET_CUE.all(s)) {
    const t = SECRET_VALUE.match(s, m.index! + m[0].length);
    if (!t) continue;
    let v = lastGroup(t);
    const link = m[1], start = t.index + t[0].length - v.length, assign = link.includes("="), quoted = t[1] !== undefined;
    if (!quoted) v = (assign ? v.split(/[;&,]/)[0] : v).replace(/[.,;:)\]}"'”“]+$/, "");
    const allDigits = isDigitStr(v);
    v = (allDigits && SECRET_DIGITS.match(s, start)?.[0]) || v;
    if (cpLen(v) < 3 || SECRET_NOT.full(v)) continue;
    const signal = SECRET_SIGNAL.test(v), plain = SECRET_PLAIN.test(m[0]);
    if (isDigitStr(v) && !plain && cpLen(v) < 6) continue;
    const after = start + v.length;
    const ok = /[:=]|lautet/.test(link)
      ? signal || (plain && !link.includes("\n") && (assign || quoted || !!LINE_END.match(s, after) || (link.includes("lautet") && SECRET_WORD.full(v))))
      : (plain && (quoted || (SECRET_WORD.full(v) && !!LINE_BREAK.match(s, after)))) || (signal && !YEAR.full(v) && !DATE_LIKE.match(v));
    if (link.split("\n").length > 2 && !LINE_END.match(s, after)) continue; // below a blank line the value stands alone
    if (ok) out.push([start, start + v.length]);
  }
  return out;
}

function candidates(T: Txt, extra: readonly string[]): Cand[] {
  const s = T.s, out: Cand[] = [];
  const before = (pos: number, n: number) => T.sl(Math.max(0, pos - n), pos);
  const business = (pos: number) => BUSINESS_BEFORE.test(before(pos, 30));
  const span = (m: RegExpExecArray | RegExpMatchArray, label: string, strong: boolean): Span => {
    const [start, end] = T.span(m);
    return { start, end, label, strong };
  };
  for (const m of IBAN_HEAD.all(s)) {
    const n = IBAN_LEN[m[0].slice(0, 2).toUpperCase()];
    if (!n) continue;
    const [start] = T.span(m);
    let i = start, count = 0;
    while (i < T.n && count < n) {
      const c = T.ch(i);
      if (ASCII_ALNUM.test(c)) count++;
      else if (!(c === " " && count % 4 === 0 && count)) break;
      i++;
    }
    if (count === n && !(i < T.n && ASCII_ALNUM.test(T.ch(i))) && ibanValid(T.sl(start, i)))
      out.push([{ start, end: i, label: "IBAN", strong: true }, 0]);
  }
  if (extra.includes("flex")) flex(T, business, (m, label, prio) => out.push([span(m, label, label === "IBAN"), prio]));
  if (extra.includes("secret")) for (const [a, b] of secrets(s)) out.push([{ start: T.c(a), end: T.c(b), label: "SECRET", strong: true }, 0]);
  for (const m of EMAIL.all(s))
    if (extra.includes("email_all") || !GENERIC_MAILBOX.has(m[0].split("@")[0].toLowerCase())) out.push([span(m, "EMAIL", true), 0]);
  for (const m of IPV4.all(s)) {
    const b = before(T.span(m)[0], 40);
    if (!ID_BEFORE.test(b) && !VERSION_BEFORE.test(b)) out.push([span(m, "IP_ADDRESS", true), 0]);
  }
  for (const m of IPV6.all(s)) if (ipv6Ok(m[0])) out.push([span(m, "IP_ADDRESS", true), 0]);
  for (const m of CARD.all(s)) {
    const digits = nonDigits(m[0]), n = cpLen(digits), [start] = T.span(m);
    if (business(start) || IBAN_TAIL.test(before(start, 5))) continue;
    const eanLike = n === 13 && isDigitStr(m[0]) && (digits.startsWith("756") || ean13(digits));
    if (!(12 <= n && n <= 19) || (eanLike && !CARD_BEFORE.test(before(start, 20)))) continue;
    const ok = luhn(digits);
    if (n === 12 && !(ok && MAESTRO12.match(digits))) continue;
    if (ok || "23456".includes(cps(digits)[0]) || n >= 16) out.push([span(m, "PAYMENT_CARD", ok), 1]);
  }
  for (const m of STEUER.all(s))
    if (steuerOk(nonDigits(m[0])) && !business(T.span(m)[0])) out.push([span(m, "ID_NUMBER", true), 0]);
  for (const m of SV.all(s)) {
    const c = cps(m[0].replaceAll(" ", ""));
    if (svCheck(c.slice(0, 11)) === digit(c[11])) out.push([span(m, "ID_NUMBER", true), 0]);
  }
  for (const m of SV_LOOSE.all(s)) out.push([span(m, "ID_NUMBER", false), 1]);
  for (const m of AHV.all(s)) out.push([span(m, "ID_NUMBER", ean13(nonDigits(m[0]))), 1]);
  for (const m of AT_SVNR.all(s)) {
    if (atSvnrOk(cps(m[0].replace(" ", ""))) && !business(T.span(m)[0])) out.push([span(m, "ID_NUMBER", true), 0]);
  }
  for (const m of ICAO.all(s)) {
    const c = cps(m[0]);
    if (c.some(isAlpha) && c.slice(0, 9).some(isDigit) && icaoCheck(c.slice(0, 9)) === digit(c[9])) out.push([span(m, "ID_NUMBER", true), 0]);
  }
  for (const m of ID_KEYWORD.all(s)) {
    const t = ID_TOKEN.match(s, m.index! + m[0].length), g = t ? t[0] : "", c = cps(g);
    if (t && (c.some(isDigit) || (c.length === 9 && !g.endsWith("NUM"))) && c.filter(isAlnum).length >= 6)
      out.push([span(t, "ID_NUMBER", false), 0]);
  }
  if (extra.includes("cue_id") || extra.includes("cue_id2")) {
    const taken: [number, number][] = []; // baseline.cue_ids: a label's number, never two overlapping
    for (const pat of extra.includes("cue_id2") ? [CUE_ID, CUE_ID2, CUE_VERTRAG2] : [CUE_ID])
      for (const m of pat.all(s)) {
        const t = CUE_ID_TOKEN.match(s, m.index! + m[0].length);
        if (!t) continue;
        if (pat === CUE_VERTRAG2 && (CUE_NOT_ID.full(t[0]) || VERTRAG_NOT_ID.match(t[0]))) continue;
        const c = cps(t[0]), d = c.filter(isDigit).length, [a, b] = T.span(t);
        if ((d >= 4 || (d >= 1 && c.filter(isAlnum).length >= 8)) && c.length <= 34 && !taken.some(([x, y]) => x < b && a < y)) {
          taken.push([a, b]);
          out.push([{ start: a, end: b, label: "ID_NUMBER", strong: false }, 0]);
        }
      }
  }
  for (const m of PLATE.all(s)) if (!NOT_A_PLATE.has(m[0].split(/[ -]+/)[0])) out.push([span(m, "LICENSE_PLATE", false), 1]);
  for (const m of PLATE_KEYWORD.all(s)) {
    const t = PLATE_AFTER_KEYWORD.match(s, m.index! + m[0].length);
    if (t && !NOT_A_PLATE.has(pySplit(t[0])[0].replace(/^-+|-+$/g, ""))) out.push([span(t, "LICENSE_PLATE", false), 0]);
  }
  for (const m of PHONE.all(s)) {
    const n = cpLen(nonDigits(m[0]));
    if (7 <= n && n <= 15 && !business(T.span(m)[0]) && !SERVICE_NUMBER.match(m[0])) out.push([span(m, "PHONE", false), 1]);
  }
  for (const m of PHONE_KEYWORD.all(s)) {
    const t = LOOSE_PHONE.match(s, m.index! + m[0].length), g = t ? t[0] : "";
    if (!t) continue;
    const n = cpLen(nonDigits(g)), sp = span(t, "PHONE", false);
    if (7 <= n && n <= 15 && !business(sp.start) && !DATE_LIKE.match(g) && !SERVICE_NUMBER.match(g)) {
      if (g[0] === "(" && !g.includes(")")) sp.start++; // unbalanced "(" belongs to the sentence
      out.push([sp, 0]);
    }
  }
  return out;
}

export function find(T: Txt, extra: readonly string[] = []): Span[] {
  // a SECRET beats every other label but a valid IBAN, see baseline.find
  const first = extra.includes("secret") ? ["SECRET", "IBAN"] : [];
  const key = ([c, p]: Cand) => [first.includes(c.label) ? 0 : 1, c.strong ? 0 : 1, c.start - c.end, p, c.start];
  const sorted = candidates(T, extra).sort((x, y) => {
    const a = key(x), b = key(y);
    for (let i = 0; i < 5; i++) if (a[i] !== b[i]) return a[i] - b[i];
    return 0;
  });
  const chosen: Span[] = [];
  for (const [c] of sorted) if (chosen.every((o) => c.end <= o.start || c.start >= o.end)) chosen.push(c);
  return chosen.sort((a, b) => a.start - b.start);
}

// --- postprocess.refine ---

const HAS_ALNUM = /[\p{L}\p{N}]/u, HAS_LETTER = /[\p{L}\p{Nl}\p{No}]/u; // [^\W_], [^\W\d_]
const near = (a: Span, b: Span) => a.start - b.end <= rules.near && b.start - a.end <= rules.near;

function groups(T: Txt, spans: Span[]) {
  const out: number[][] = [], last = new Map<string, number>();
  spans.forEach((s, i) => {
    const prev = last.get(s.label);
    const gap = prev !== undefined ? T.sl(spans[prev].end, s.start) : null;
    if (gap !== null && cpLen(gap) <= 4 && !gap.includes("\n")) { out[i] = out[prev!]; out[i][1] = s.end; }
    else out[i] = [s.start, s.end];
    last.set(s.label, i);
  });
  return out;
}

/** a function of a chain (groups() shares one array between its spans), computed once per chain */
function perChain(f: (a: number, b: number, label: string) => boolean) {
  const seen = new Map<number[], boolean>();
  return (c: number[], label: string) => {
    if (!seen.has(c)) seen.set(c, f(c[0], c[1], label));
    return seen.get(c)!;
  };
}

/** postprocess._inside */
function inside(rx: Re, T: Txt, spans: Span[]) {
  const out: number[] = [];
  let i = 0;
  for (const m of rx.all(T.s)) {
    const [a, b] = T.span(m);
    while (i < spans.length && spans[i].start < a) i++;
    while (i < spans.length && spans[i].end <= b) out.push(i++);
  }
  return out;
}

const TOKEN_RULES: Record<string, [Re, string[] | null]> = { syslog: [SYSLOG, ["PERSON"]], hex: [HEX, null], code: [CODE, ["PERSON", "ID_NUMBER"]], unit: [UNIT, ["PERSON"]], phone_run: [PORT, ["PHONE"]] };

function addressOk(T: Txt, s: Span, anchors: Span[]) {
  if (s.label !== "ADDRESS" || HAS_LETTER.test(T.sl(s.start, s.end))) return true;
  const before = T.sl(Math.max(0, s.start - 20), s.start);
  return FIELD_BEFORE.test(before) || (CELL_BEFORE.test(before) && !!CELL_AFTER.match(T.s, T.u(s.end)))
    || anchors.some((a) => a !== s && near(a, s));
}

const SHAPE_OK: Record<string, (t: string) => boolean> = { ADDRESS: () => true, EMAIL: (t) => EMAIL.test(t), IP_ADDRESS: () => true };

/** postprocess._street */
function street(T: Txt, spans: Span[]): Span[] {
  const out: Span[] = [];
  for (const s of spans) {
    const p = out[out.length - 1];
    if (p && p.label === "ADDRESS" && s.label === "ADDRESS" && p.end <= s.start && STREET_GAP.match(T.sl(p.end, s.start))) p.end = s.end;
    else out.push({ ...s });
  }
  out.forEach((s, i) => {
    if (s.label !== "ADDRESS") return;
    const before = T.sl(Math.max(0, s.start - 40), s.start);
    const m = STREET_BEFORE.search(before) ?? (STREET_NOUN.match(T.s, T.u(s.start)) ? WORD_BEFORE.search(before) : null);
    const n = m ? cpLen(m[0]) : 0;
    if (m && (i === 0 || out[i - 1].end <= s.start - n)) s.start -= n;
  });
  return out;
}

/** postprocess.refine, for the rules the shipped configs use: "shape=" with labels whose shape check is ported, and the rules without labels */
export function refine(T: Txt, parts: [number, number][], tags: ArrayLike<number>, validators: Span[], post: string[], labels: string[]) {
  let shapeLabels: Set<string> | null = null;
  const on = new Set<string>();
  for (const r of post) {
    const [name, arg] = r.split("=");
    if (!arg && (name === "street" || Object.hasOwn(TOKEN_RULES, name))) { on.add(name); continue; }
    if (name !== "shape" || !arg || arg.split("+").some((l) => !SHAPE_OK[l])) throw new Error(`post rule ${r} is not ported`);
    shapeLabels = new Set(arg.split("+")); // a later rule of the same name replaces the earlier one, as in Python's dict
  }
  let kept = decode(parts, tags, labels).filter((s) => HAS_ALNUM.test(T.sl(s.start, s.end)));
  if (shapeLabels) {
    const anchors = kept.filter((s) => s.label === "ADDRESS" && HAS_LETTER.test(T.sl(s.start, s.end)));
    const chain = groups(T, kept), times = inside(TIME, T, kept), chainOk = perChain((a, b, label) => SHAPE_OK[label](T.sl(a, b)));
    kept = kept.filter((s, i) => !shapeLabels!.has(s.label) || (chainOk(chain[i], s.label) && addressOk(T, s, anchors) && !(s.label === "IP_ADDRESS" && times.includes(i))));
  }
  if (on.has("street")) kept = street(T, kept);
  const drop = new Set<number>();
  for (const [name, [rx, only]] of Object.entries(TOKEN_RULES))
    if (on.has(name)) for (const i of inside(rx, T, kept)) if (!only || only.includes(kept[i].label)) drop.add(i);
  // what a model span marks next to a SECRET it overlaps must stay masked ("PIN: 4711 Anna Berg")
  const secret = validators.filter((v) => v.label === "SECRET").map((v) => [v.start, v.end] as const);
  return [outside(T, kept.filter((_, i) => !drop.has(i)), secret), validators] as const;
}

const overlaps = (a: Span, b: Span) => a.start < b.end && b.start < a.end;

/** evaluate.merge: strong validator spans, and weak ones that contain every model span they overlap, win */
export function merge(model: Span[], validators: Span[]): Span[] {
  const win = validators.filter((v) => v.strong || model.filter((m) => overlaps(m, v)).every((m) => v.start <= m.start && m.end <= v.end));
  const out = [...model.filter((m) => !win.some((w) => overlaps(m, w))), ...win];
  out.push(...validators.filter((v) => !win.includes(v) && !out.some((o) => overlaps(v, o))));
  return out.map(({ start, end, label }) => ({ start, end, label })).sort((a, b) => a.start - b.start);
}
