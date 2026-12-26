// The committed WebAssembly module against the JS loop, at the sizes the model uses.
import { expect, spyOn, test } from "bun:test";
import { detect, loadTagger, Txt, type Tagger } from "../src/index";
import { split } from "../src/tagger";

const load = () => loadTagger(new URL("../model/", import.meta.url), async (u) => new Response(Bun.file(u as URL)));
const text = "Frau Anna Weiß, Lindenweg 4, 80331 München, erreichen Sie unter 0176 22048873. ".repeat(140);

test("the WebAssembly loop gives the logits of the JS loop", async () => {
  const wasm = await load(), js = await load();
  js.kernel = undefined;
  expect(wasm.kernel).toBeDefined();
  const T = new Txt(text), parts = split(T), x = wasm.features(T, parts), max = wasm.man.core + 2 * wasm.man.halo;
  expect(parts.length).toBeGreaterThan(max);
  const worst = (t: Tagger, n: number) => {
    const a = t.logits(x, 0, n), b = js.logits(x, 0, n);
    return a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), a.length === b.length && a.every(Number.isFinite) ? 0 : Infinity);
  };
  // the buffers grow along this list; max + 1 goes to the JS loop; the full window after it would show a write outside the buffers
  for (const n of [0, 1, 2, 17, 40, max, max + 1, max]) expect(worst(wasm, n)).toBeLessThan(1e-4);
}, 60_000);

test("a text without words is fine", async () => {
  for (const s of ["", " \n "]) expect(detect(await load(), s).masked).toBe(s);
});

test("without WebAssembly the JS loop takes over", async () => {
  const want = detect(await load(), text);
  const blocked = spyOn(WebAssembly, "Module").mockImplementation(() => { throw new WebAssembly.CompileError("blocked by CSP"); });
  const js = await load();
  blocked.mockRestore();
  expect(js.kernel).toBeUndefined();
  expect(detect(js, text).spans.map(({ start, end, label }) => [start, end, label])).toEqual(want.spans.map(({ start, end, label }) => [start, end, label]));
});
