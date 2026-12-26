// The network's layers in WebAssembly SIMD (kernel/src/kernel.blood, built by `bun run kernel`), 7 (Safari) to 20 (Chrome) times the speed of the JS loop.
import type { Member } from "./tagger";
import base64 from "./kernel.wasm.json";

const BLOCK = 32; // outputs per weight block in kernel.blood
type Exports = {
  memory: WebAssembly.Memory;
  __wasm_call_ctors(): void; // Blood's docs ask for one call before anything else
  blood_alloc(bytes: number, align: number): number;
  blood_free(ptr: number, bytes: number): void;
  // a Blood slice crosses as (pointer, length)
  layer(h: number, hn: number, z: number, zn: number, w: number, wn: number, t: number, d: number, k: number, dil: number): void;
  head(h: number, hn: number, z: number, zn: number, out: number, on: number, w: number, wn: number, t: number, d: number): void;
};
type Slice = [ptr: number, length: number];

export class Kernel {
  private weights = new Map<Member, { layers: Slice[]; head: Slice }>();
  private room = 0; // rows the buffers hold
  private h = 0;
  private z = 0;
  private out = 0;

  private constructor(private e: Exports, members: Member[], private maxRows: number, private D: number) {
    for (const m of members) {
      const { t } = m, K = m.m.tensors["convs.0.weight"].shape[2];
      this.weights.set(m, {
        layers: m.m.dilations.map((_, l) =>
          this.store(t[`norms.${l}.weight`], t[`norms.${l}.bias`], blocks(t[`convs.${l}.weight`], K * D, D), t[`convs.${l}.bias`])),
        head: this.store(t["final_norm.weight"], t["final_norm.bias"], blocks(t["out.weight"], BLOCK, D), t["out.bias"], new Float32Array(BLOCK - t["out.bias"].length)),
      });
    }
  }

  /** undefined where WebAssembly SIMD or the memory for it is missing, a Content-Security-Policy without 'wasm-unsafe-eval' forbids it, or the model has another shape */
  static load(members: Member[], maxRows: number, nTags: number) {
    const D = members[0].t["norms.0.weight"].length;
    if (D % BLOCK || nTags > BLOCK) return;
    try {
      const e = new WebAssembly.Instance(new WebAssembly.Module(Uint8Array.from(atob(base64), (c) => c.charCodeAt(0)))).exports as Exports;
      e.__wasm_call_ctors();
      return new Kernel(e, members, maxRows, D);
    } catch { return; }
  }

  private alloc(floats: number) {
    const ptr = this.e.blood_alloc(floats * 4, 16) >>> 0;
    if (!ptr) throw new Error("out of memory for the model");
    return ptr;
  }

  private store(...parts: Float32Array[]): Slice {
    const n = parts.reduce((a, p) => a + p.length, 0), ptr = this.alloc(n), to = new Float32Array(this.e.memory.buffer, ptr, n);
    let at = 0;
    for (const p of parts) { to.set(p, at); at += p.length; }
    return [ptr, n];
  }

  /** makes room for T rows, false if there is none. The buffers grow with the longest window so far: a short text does not pay for a full one */
  fits(T: number) {
    if (T <= this.room) return true;
    if (T > this.maxRows) return false;
    const { e, D } = this, bytes = (rows: number) => rows * (2 * D + BLOCK) * 4, room = Math.min(this.maxRows, Math.max(T, 2 * this.room));
    if (this.room) e.blood_free(this.h, bytes(this.room));
    this.h = e.blood_alloc(bytes(room), 16) >>> 0;
    this.room = this.h ? room : 0;
    this.z = this.h + room * D * 4;
    this.out = this.z + room * D * 4;
    return this.h > 0;
  }

  /** the input rows, zeroed, once fits(T): add the embeddings here, then call logits() */
  rows(T: number) {
    return new Float32Array(this.e.memory.buffer, this.h, T * this.D).fill(0);
  }

  logits(m: Member, T: number, nTags: number) {
    const { e, h, z, out, D } = this, w = this.weights.get(m)!, n = T * D, K = m.m.tensors["convs.0.weight"].shape[2];
    m.m.dilations.forEach((dil, l) => e.layer(h, n, z, n, ...w.layers[l], T, D, K, dil));
    e.head(h, n, z, n, out, T * BLOCK, ...w.head, T, D);
    const wide = new Float32Array(e.memory.buffer, out, T * BLOCK), res = new Float32Array(T * nTags);
    for (let p = 0; p < T; p++) res.set(wide.subarray(p * BLOCK, p * BLOCK + nTags), p * nTags);
    return res;
  }
}

/** (output, input) -> (block of 32 outputs, input, 32); `outs` pads a matrix with fewer outputs with zeros */
function blocks(w: Float32Array, outs: number, D: number) {
  const b = new Float32Array(outs * D);
  for (let i = 0; i < w.length; i++) {
    const o = Math.floor(i / D);
    b[(o - (o % BLOCK)) * D + (i % D) * BLOCK + (o % BLOCK)] = w[i];
  }
  return b;
}
