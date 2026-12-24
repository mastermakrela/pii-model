// scripts/normalize.py, features.py and detect.NumpyTagger: text -> parts -> hashed features -> int8 conv tagger -> tags.
import rules from "../model/rules.json";
import { Kernel } from "./kernel";
import { cpLen, isAlpha, isDigit, isUpper, re, Txt } from "./pyre";

export type Span = { start: number; end: number; label: string; strong?: boolean };

const CHAR_MAP: Record<string, string> = Object.fromEntries(
  Object.entries(rules.char_map).map(([k, v]) => [String.fromCodePoint(+k), v]),
);
const CHARS = new RegExp(`[${Object.keys(CHAR_MAP).map((c) => `\\u{${c.codePointAt(0)!.toString(16)}}`).join("")}]`, "gu");
/** scripts/normalize.py compose: raw input only. It changes lengths, so offsets count from its result. */
export const compose = (t: string) => t.replace(/[\u00ad\u200b\u200c\u2060\ufeff]/g, "").normalize("NFC");
export const normalize = (t: string) => t.replace(CHARS, (c) => CHAR_MAP[c]).replaceAll("\\n", " \n");

const PART = re(rules.patterns.features.PART as [string, boolean]);
export const split = (T: Txt) => PART.all(T.s).map((m) => T.span(m) as [number, number]);

const CRC = Array.from({ length: 256 }, (_, n) => {
  for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
  return n >>> 0;
});
const utf8 = new TextEncoder();
const crc32 = (s: string) => {
  let c = 0xffffffff;
  for (const b of utf8.encode(s)) c = CRC[(c ^ b) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
};

export function shape(w: string) {
  let cls = "";
  for (const c of w) cls += isUpper(c) ? "X" : isAlpha(c) ? "x" : isDigit(c) ? "d" : c;
  return cls.replace(/(.)\1{4,}/gu, (_, c) => c.repeat(4) + "+");
}

const gapKind = (ws: string) => {
  if (!ws) return 0;
  const n = ws.split("\n").length - 1;
  return n >= 2 ? 4 : n === 1 ? 3 : cpLen(ws) > 1 ? 2 : 1;
};
const head = (s: string, k: number) => Array.from(s).slice(0, k).join("");
const tail = (s: string, k: number) => Array.from(s).slice(-k).join("");

type Manifest = {
  members: { tensors: Record<string, { dtype: string; shape: number[]; offset: number }>; dilations: number[]; col_emb: number[] }[];
  halo: number; core: number; kernel: number; columns: string[]; tables: Record<string, number>; bias: number[];
  len_buckets: number[]; tags: string[]; labels: string[]; post: string[]; validators: string[]; feat: Record<string, unknown>;
  bloom: { filters: { m: number; k: number; offset: number }[] };
};

const MASK64 = (1n << 64n) - 1n;
/** gazetteer.Bloom.digest: FNV-1a 64 and a murmur3 finalizer of it (WebCrypto has no blake2b, and its digests are async) */
function digest(w: string): [bigint, bigint] {
  let h = 0xcbf29ce484222325n;
  for (const b of utf8.encode(w)) h = ((h ^ BigInt(b)) * 0x100000001b3n) & MASK64;
  let g = h ^ (h >> 33n);
  g = (g * 0xff51afd7ed558ccdn) & MASK64;
  g ^= g >> 33n;
  g = (g * 0xc4ceb9fe1a85ec53n) & MASK64;
  return [h, (g ^ (g >> 33n)) | 1n];
}

/** The six gazetteer filters (gazetteer.bloom_blob) as the 6-bit mask of gazetteer.bits */
class Gazetteer {
  cache = new Map<string, number>();
  constructor(readonly blob: Uint8Array, readonly filters: Manifest["bloom"]["filters"]) {}

  bits(lw: string) {
    const hit = this.cache.get(lw);
    if (hit !== undefined) return hit;
    let mask = 0;
    const [h1, h2] = digest(lw);
    this.filters.forEach(({ m, k, offset }, bit) => {
      const a = Number(h1 % BigInt(m)), b = Number(h2 % BigInt(m)); // (h1 + i*h2) mod m with small numbers
      for (let i = 0; i < k; i++) {
        const j = (a + i * b) % m;
        if (!(this.blob[offset + (j >> 3)] >> (j & 7) & 1)) return;
      }
      mask |= 1 << bit;
    });
    this.cache.set(lw, mask);
    return mask;
  }
}

/** One model: float32 weights dequantised exactly as numpy does (int8 * float32 scale, rounded once to float32). */
export class Member {
  t: Record<string, Float32Array> = {};
  constructor(readonly m: Manifest["members"][0], buf: ArrayBuffer) {
    for (const [name, { dtype, shape, offset }] of Object.entries(m.tensors)) {
      if (name.endsWith(".scale")) continue;
      const size = shape.reduce((a, b) => a * b, 1);
      if (dtype === "float32") { this.t[name] = new Float32Array(buf.slice(offset, offset + 4 * size)); continue; }
      const q = new Int8Array(buf, offset, size), sc = m.tensors[name + ".scale"];
      const scale = new Float32Array(buf.slice(sc.offset, sc.offset + 4 * sc.shape.reduce((a, b) => a * b, 1)));
      const per = size / scale.length; // a scale per output row
      const w = new Float32Array(size);
      for (let i = 0; i < size; i++) w[i] = q[i] * scale[Math.floor(i / per)];
      this.t[name] = name.startsWith("convs.") ? kOutIn(w, shape) : w;
    }
  }

  logits(x: Int32Array, ncol: number, lo: number, hi: number, nTags: number, kernel?: Kernel) {
    const T = hi - lo, t = this.t, D = t["norms.0.weight"].length, K = this.m.tensors["convs.0.weight"].shape[2];
    const h = kernel?.rows(T) ?? new Float32Array(T * D);
    for (let p = 0; p < T; p++)
      for (let c = 0; c < ncol; c++) {
        const e = t[`emb.${this.m.col_emb[c]}.weight`], row = x[(lo + p) * ncol + c] * D;
        for (let d = 0; d < D; d++) h[p * D + d] += e[row + d];
      }
    if (kernel) return kernel.logits(this, T, nTags);
    const z = new Float32Array(T * D);
    this.m.dilations.forEach((dil, l) => {
      layerNorm(h, z, D, t[`norms.${l}.weight`], t[`norms.${l}.bias`]);
      const W = t[`convs.${l}.weight`], bias = t[`convs.${l}.bias`];
      for (let p = 0; p < T; p++)
        for (let o = 0; o < D; o += 4) { // 4 outputs at a time: each z value is loaded once for all four
          let a0 = bias[o], a1 = bias[o + 1], a2 = bias[o + 2], a3 = bias[o + 3];
          for (let k = 0; k < K; k++) {
            const q = p + (k - ((K - 1) >> 1)) * dil; // outside the window reads zero
            if (q < 0 || q >= T) continue;
            const zi = q * D, w0 = (k * D + o) * D, w1 = w0 + D, w2 = w1 + D, w3 = w2 + D;
            for (let i = 0; i < D; i++) {
              const v = z[zi + i];
              a0 += v * W[w0 + i]; a1 += v * W[w1 + i]; a2 += v * W[w2 + i]; a3 += v * W[w3 + i];
            }
          }
          const hp = p * D + o;
          if (a0 > 0) h[hp] += a0;
          if (a1 > 0) h[hp + 1] += a1;
          if (a2 > 0) h[hp + 2] += a2;
          if (a3 > 0) h[hp + 3] += a3;
        }
    });
    layerNorm(h, z, D, t["final_norm.weight"], t["final_norm.bias"]);
    const Wo = t["out.weight"], bo = t["out.bias"], out = new Float32Array(T * nTags);
    for (let p = 0; p < T; p++)
      for (let j = 0; j < nTags; j++) {
        let acc = 0;
        for (let i = 0; i < D; i++) acc += z[p * D + i] * Wo[j * D + i];
        out[p * nTags + j] = acc + bo[j];
      }
    return out;
  }
}

/** (out, in, K) -> (K, out, in), so the inner product runs over contiguous memory */
function kOutIn(w: Float32Array, [O, I, K]: number[]) {
  const t = new Float32Array(w.length);
  for (let o = 0; o < O; o++) for (let i = 0; i < I; i++) for (let k = 0; k < K; k++) t[(k * O + o) * I + i] = w[(o * I + i) * K + k];
  return t;
}

function layerNorm(h: Float32Array, out: Float32Array, D: number, g: Float32Array, b: Float32Array) {
  for (let o = 0; o < h.length; o += D) {
    let mu = 0, v = 0;
    for (let i = 0; i < D; i++) mu += h[o + i];
    mu /= D;
    for (let i = 0; i < D; i++) v += (h[o + i] - mu) ** 2;
    const inv = 1 / Math.sqrt(v / D + 1e-5);
    for (let i = 0; i < D; i++) out[o + i] = (h[o + i] - mu) * inv * g[i] + b[i];
  }
}

export function windows(n: number, core: number, halo: number) {
  if (n <= core + 2 * halo) return [[0, n, 0, n]];
  const out = [];
  for (let k = 0; k < n; k += core) out.push([Math.max(0, k - halo), Math.min(n, k + core + halo), k, Math.min(n, k + core)]);
  return out;
}

export class Tagger {
  members: Member[];
  gaz: Gazetteer;
  /** the WebAssembly loop; undefined where it cannot run, then the slower JS loop gives the same tags */
  kernel?: Kernel;
  constructor(readonly man: Manifest, weights: ArrayBuffer, gazetteer: ArrayBuffer) {
    const expected = ["word", "prefix", "suffix", "shape", "len_gap", "gaz"];
    if (man.columns.join() !== expected.join()) throw new Error(`feature columns ${man.columns} are not ported`);
    // a cut-off file or an error page in its place would otherwise load and only lower recall
    const last = man.bloom.filters.at(-1)!;
    const sizes = { "weights.bin": [weights.byteLength, Math.max(...man.members.flatMap((m) => Object.values(m.tensors)
      .map((t) => t.offset + (t.dtype === "float32" ? 4 : 1) * t.shape.reduce((a, b) => a * b, 1))))],
      "gazetteer.bloom": [gazetteer.byteLength, last.offset + Math.ceil(last.m / 8)] };
    for (const [file, [got, want]] of Object.entries(sizes))
      if (got !== want) throw new Error(`${file} has ${got} bytes, the manifest expects ${want}`);
    this.members = man.members.map((m) => new Member(m, weights));
    if (this.members[0].t["norms.0.weight"].length % 4) throw new Error("the conv loop needs a width divisible by 4");
    this.kernel = Kernel.load(this.members, man.core + 2 * man.halo, man.tags.length);
    this.gaz = new Gazetteer(new Uint8Array(gazetteer), man.bloom.filters);
  }

  /** (n_parts * 6) feature ids, as features._featurize_extra for this config */
  features(T: Txt, parts: [number, number][]) {
    const tb = this.man.tables, lb = this.man.len_buckets, x = new Int32Array(parts.length * 6);
    let prev = 0;
    parts.forEach(([a, b], i) => {
      const w = T.sl(a, b), lw = w.toLowerCase(), len = cpLen(w);
      const k = lb.findIndex((e) => len <= e);
      x.set([
        crc32("w" + lw.replace(/\p{Nd}/gu, "0")) % tb.word, crc32("p" + head(lw, 3)) % tb.prefix,
        crc32("s" + tail(lw, 3)) % tb.suffix, crc32(shape(w)) % tb.shape,
        (k < 0 ? lb.length : k) * 5 + gapKind(T.sl(prev, a)), this.gaz.bits(lw),
      ], i * 6);
      prev = b;
    });
    return x;
  }

  /** logits + bias of parts [lo, hi): mean of the members, then the O-bias, as NumpyTagger.tags */
  logits(x: Int32Array, lo: number, hi: number) {
    const nt = this.man.tags.length, out = new Float32Array((hi - lo) * nt);
    const kernel = this.kernel && hi - lo <= this.kernel.maxRows ? this.kernel : undefined; // its buffers have a fixed size
    for (const m of this.members) {
      const l = m.logits(x, 6, lo, hi, nt, kernel);
      for (let i = 0; i < out.length; i++) out[i] += l[i];
    }
    for (let i = 0; i < out.length; i++) out[i] = out[i] / this.members.length + this.man.bias[i % nt];
    return out;
  }

  /** kept logits per part (windows of core parts plus halo), then argmax; the first maximum wins as in numpy */
  tags(x: Int32Array, n: number) {
    const nt = this.man.tags.length, logits = new Float32Array(n * nt), tags = new Int32Array(n);
    for (const [lo, hi, a, b] of windows(n, this.man.core, this.man.halo)) {
      const lg = this.logits(x, lo, hi);
      logits.set(lg.subarray((a - lo) * nt, (b - lo) * nt), a * nt);
    }
    for (let p = 0; p < n; p++) {
      let best = 0;
      for (let j = 1; j < nt; j++) if (logits[p * nt + j] > logits[p * nt + best]) best = j;
      tags[p] = best;
    }
    return { logits, tags };
  }

  run(T: Txt) {
    const parts = split(T), x = this.features(T, parts);
    return { parts, x, ...this.tags(x, parts.length) };
  }
}

export function decode(parts: [number, number][], tags: ArrayLike<number>, labels: string[]) {
  const spans: Span[] = [];
  let cur: Span | null = null;
  parts.forEach(([a, b], i) => {
    const t = tags[i];
    if (t <= 0) { cur = null; return; }
    const label = labels[(t - 1) >> 1], begin = (t - 1) % 2 === 0;
    if (cur && !begin && cur.label === label) cur.end = b;
    else spans.push((cur = { start: a, end: b, label }));
  });
  return spans;
}
