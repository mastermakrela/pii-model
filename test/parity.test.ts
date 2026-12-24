// Python <-> JS parity, stage by stage. Fixtures come from the training repo (uv run scripts/export_web.py --fixtures)
// and hold dev/val texts, so they are never published: without them these tests skip.
import { expect, test } from "bun:test";
import rules from "../model/rules.json";
import { detect } from "../src/detect";
import { maskMany, restore } from "../src/mask";
import { Txt } from "../src/pyre";
import { find, ipv6Ok, merge, refine } from "../src/rules";
import { normalize, split, Tagger, type Span } from "../src/tagger";

const dir = import.meta.dir + "/..";
const files = [await Bun.file(`${dir}/model/manifest.json`).json(), await Bun.file(`${dir}/model/weights.bin`).arrayBuffer(),
  await Bun.file(`${dir}/model/gazetteer.bloom`).arrayBuffer()] as const;
const haveFixtures = await Bun.file(`${dir}/fixtures/parity.jsonl`).exists();
const rows = !haveFixtures ? [] : (await Bun.file(`${dir}/fixtures/parity.jsonl`).text()).trim().split("\n").map((l) => JSON.parse(l));
const NEAR_TIE = 1e-3; // a tag may differ only where Python's top-2 logit margin is below this
const eq = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
const arr = (spans: Span[], ...keys: (keyof Span)[]) => spans.map((s) => [s.start, s.end, s.label, ...keys.map((k) => s[k])]);

test.skipIf(!haveFixtures)("ipv6Ok == ipaddress.IPv6Address", async () => {
  const cases: [string, boolean][] = await Bun.file(`${dir}/fixtures/ipv6.json`).json();
  expect(cases.filter(([s, ok]) => ipv6Ok(s) !== ok)).toEqual([]);
});

for (const path of ["WebAssembly", "JS"]) test.skipIf(!haveFixtures)(`parity with Python on every stage, ${path} loop`, () => {
  const tagger = new Tagger(...files);
  if (path === "JS") tagger.kernel = undefined;
  else expect(tagger.kernel).toBeDefined();
  const n = { texts: rows.length, astral: 0, docs: 0, parts: 0, norm: 0, parts_bad: 0, x: 0, tags: 0, tag_texts: 0, ties: [] as number[],
    find: 0, refine: 0, merge: 0, spans: 0, masked: 0, mappings: 0, roundtrip: 0, maxLogitDiff: 0 };
  const bad: string[] = [];
  for (const row of rows) {
    n.astral += +/[\uD800-\uDFFF]/.test(row.raw);
    if (normalize(row.raw) !== row.norm) { n.norm++; bad.push(`norm ${row.id}`); }
    let tagDiff = false;
    row.norm.split(rules.doc_sep).forEach((doc: string, i: number) => {
      const py = row.docs[i], T = new Txt(doc), parts = split(T), np = parts.length;
      n.docs++; n.parts += np;
      if (!eq(parts.flat(), py.parts)) { n.parts_bad++; bad.push(`parts ${row.id}/${i}`); return; }
      const x = tagger.features(T, parts);
      if (!eq([...x], py.x)) { n.x++; bad.push(`x ${row.id}/${i}`); }
      const { logits, tags } = tagger.tags(Int32Array.from(py.x), np); // Python's features, so this stage stands alone
      const pyl = new Float32Array(Uint8Array.from(Buffer.from(py.logits, "base64")).buffer), nt = tagger.man.tags.length;
      for (let k = 0; k < pyl.length; k++) n.maxLogitDiff = Math.max(n.maxLogitDiff, Math.abs(pyl[k] - logits[k]));
      for (let p = 0; p < np; p++) {
        if (tags[p] === py.tags[p]) continue;
        const l = [...pyl.subarray(p * nt, (p + 1) * nt)].sort((a, b) => b - a);
        n.tags++; n.ties.push(l[0] - l[1]); tagDiff = true;
      }
      const pyFind = py.find.map(([start, end, label, strong]: [number, number, string, boolean]) => ({ start, end, label, strong }));
      if (!eq(arr(find(T, tagger.man.validators), "strong"), py.find)) { n.find++; bad.push(`find ${row.id}/${i}`); }
      const [model, validators] = refine(T, parts, py.tags, pyFind, tagger.man.post, tagger.man.labels);
      if (!eq(arr(model), py.model) || !eq(arr(validators), py.validators)) { n.refine++; bad.push(`refine ${row.id}/${i}`); }
      if (!eq(arr(merge(model, validators)), py.merged)) { n.merge++; bad.push(`merge ${row.id}/${i}`); }
    });
    n.tag_texts += +tagDiff;
    const pyMerged = row.docs.map((d: { merged: [number, number, string][] }) => d.merged.map(([start, end, label]) => ({ start, end, label })));
    const out = detect(tagger, row.raw);
    const e2e = (ok: boolean, k: "spans" | "masked" | "mappings" | "roundtrip") => {
      if (ok) return;
      n[k]++;
      bad.push(`${k} ${row.id}${tagDiff ? " (after a tag difference)" : ""}`);
    };
    e2e(eq(out.spans.map((s) => [s.start, s.end, s.label, s.source]), row.spans), "spans");
    e2e(out.masked === row.masked && out.restored === row.restored, "masked");
    // the fixture's mappings are cut from the normalised text; those of detect() from the input, which out.restored covers
    e2e(eq(maskMany(row.norm.split(rules.doc_sep), pyMerged).map(([, mp]) => mp), row.mappings), "mappings");
    e2e(restore(out.masked, out.mapping, out.masked) === out.text, "mappings");
    e2e(detect(tagger, row.raw, false).masked === row.masked_unshared, "masked");
    e2e(out.roundtrip === row.roundtrip && out.roundtrip, "roundtrip");
  }
  const { ties, ...counts } = n;
  console.log(JSON.stringify({ ...counts, tie_margins: ties }, null, 1), bad.slice(0, 40));
  expect(bad.filter((b) => !b.includes("after a tag difference"))).toEqual([]);
  expect(ties.filter((m) => m >= NEAR_TIE)).toEqual([]);
  expect(n.texts).toBeGreaterThanOrEqual(1000);
}, 600_000);
