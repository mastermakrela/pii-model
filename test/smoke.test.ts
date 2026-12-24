// Runs without the training repo's fixtures: the shipped model finds and masks the obvious cases and restores the text.
import { expect, test } from "bun:test";
import { detect, loadTagger, mask, restore } from "../src/index";

const MODEL = new URL("../model/", import.meta.url);
const tagger = await loadTagger(MODEL, async (u) => new Response(Bun.file(u as URL)));

test("shipped model masks a sample and restores it", () => {
  const r = detect(tagger, "Frau Anna Weiß erreichen Sie unter 0176 / 22 04 87 3 oder anna.weiss@gmx.de. IBAN: DE89 3704 0044 0532 0130 00.");
  expect(r.spans.map((s) => s.label)).toEqual(expect.arrayContaining(["PERSON", "PHONE", "EMAIL", "IBAN"]));
  expect(r.masked).not.toContain("anna.weiss@gmx.de");
  expect(r.roundtrip).toBe(true);
  expect(r.containsPII).toBe("yes");
  for (const s of r.spans) expect(typeof s.score).toBe(s.source === "model" ? "number" : "undefined");
  expect(detect(tagger, "Heute scheint die Sonne.").containsPII).toBe("no");
});

test("placeholders already in the text keep their meaning", () => {
  const r = detect(tagger, "[PERSON_1] schrieb an Frau Anna Berg.");
  expect(r.masked).toBe("[PERSON_1] schrieb an Frau [PERSON_2].");
  expect(r.mapping).toEqual({ "[PERSON_2]": ["Anna Berg"] });
  expect(r.restored).toBe(r.text);
  // the other ways restore() reads a number reserve it too, in every document that shares the numbering
  const two = detect(tagger, "Herr Tom Weber ist krank.\n---\nSiehe \\[PERSON\\_4\\] und [person 6].");
  expect(two.masked).toBe("Herr [PERSON_7] ist krank.\n---\nSiehe \\[PERSON\\_4\\] und [person 6].");
  expect(two.roundtrip).toBe(true);
  expect(mask("[PERSON_1] und [KUNDE_77120]", [{ start: 0, end: 10, label: "PERSON" }, { start: 22, end: 27, label: "ID_NUMBER" }])[0])
    .toBe("[PERSON_1] und [KUNDE_[ID_NUMBER_1]]");
});

test("decomposed umlauts and invisible characters do not hide a name", () => {
  for (const s of ["Sehr geehrter Herr Jürgen Müller,".normalize("NFD"), "\ufeffSehr geehrter Herr Jür\u00adgen\u200b Mül\u2060ler\u200c,"]) {
    const r = detect(tagger, s);
    expect(r.masked).toBe("Sehr geehrter Herr [PERSON_1],");
    expect(r.restored).toBe("Sehr geehrter Herr Jürgen Müller,");
    expect(r.roundtrip).toBe(true);
  }
});

test("everything outside the masked parts stays as it was", () => {
  const r = detect(tagger, "„Hallo“ – Frau Eva O’Neil sagt:\\nprintf(\"a\\n\") 👍\n—\u00a0Frau Eva O'Neil");
  expect(r.masked).toBe("„Hallo“ – Frau [PERSON_1] sagt:\\nprintf(\"a\\n\") 👍\n—\u00a0Frau [PERSON_1]");
  expect(r.mapping).toEqual({ "[PERSON_1]": ["Eva O’Neil", "Eva O'Neil"] });
  expect(r.roundtrip).toBe(true);
  // a line of typographic dashes also separates documents, and stays typographic
  expect(detect(tagger, "Herr Jonas Albrecht\\n---\nHerr Tom Weber\n–--\nTschüss").masked)
    .toBe("Herr [PERSON_1]\\n---\nHerr [PERSON_2]\n–--\nTschüss");
});

test("one mapping restores a text with a --- line", () => {
  const text = "Protokoll\n---\nHerr Tom Weber ist krank.\n---\nFrau Anna Berg vertritt Herrn Weber.", r = detect(tagger, text);
  expect(restore(r.masked, r.mapping)).toBe(text);
  expect(restore("[PERSON_1], [PERSON_2]", r.mapping)).toBe("Tom Weber, Anna Berg");
  expect(r.mappings.length).toBe(3);
  expect(detect(tagger, text, false).mapping).toEqual({});
});

test("restore reads what an LLM makes of a placeholder, and nothing else", () => {
  const mapping = { "[PERSON_1]": ["Berg", "Anna Berg"], "[DATE_OF_BIRTH_1]": ["1.2.1990"] }, masked = "[PERSON_1] [PERSON_1] [DATE_OF_BIRTH_1]";
  expect(restore(masked, mapping)).toBe("Berg Anna Berg 1.2.1990");
  expect(restore("[PERSON_1], [PERSON_1], [DATE_OF_BIRTH_1]", mapping, masked)).toBe("Anna Berg, Anna Berg, 1.2.1990");
  expect(restore("[person_1] [Person 1] \\[PERSON\\_1\\] [Date of Birth 1]", mapping)).toBe("Anna Berg Anna Berg Anna Berg 1.2.1990");
  expect(restore("C:\\[PERSON_1]", mapping)).toBe("C:\\Anna Berg");
  const other = "[PERSON_2] [PERSON_11] PERSON_1 [PERSON-1] [Worker 1] [toString_1] \\[PERSON\\_2\\]";
  expect(restore(other, mapping)).toBe(other);
});

test("loadTagger refuses a missing or cut-off file", async () => {
  const load = (file: string, res: () => Response) =>
    loadTagger(MODEL, async (u) => (String(u).endsWith(file) ? res() : new Response(Bun.file(u as URL))));
  for (const file of ["manifest.json", "weights.bin", "gazetteer.bloom"])
    await expect(load(file, () => new Response("not found", { status: 404 }))).rejects.toThrow(`${file}: HTTP 404`);
  for (const file of ["weights.bin", "gazetteer.bloom"])
    await expect(load(file, () => new Response("<!doctype html>"))).rejects.toThrow(`${file} has 15 bytes`);
  await expect(load("manifest.json", () => new Response("<!doctype html>"))).rejects.toThrow("manifest.json is not JSON");
});
