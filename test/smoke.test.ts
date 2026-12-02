// Runs without the training repo's fixtures: the shipped model finds and masks the obvious cases and restores the text.
import { expect, test } from "bun:test";
import { detect, loadTagger } from "../src/index";

test("shipped model masks a sample and restores it", async () => {
  const tagger = await loadTagger(new URL("../model/", import.meta.url), async (u) => new Response(Bun.file(u as URL)));
  const r = detect(tagger, "Frau Anna Weiß erreichen Sie unter 0176 / 22 04 87 3 oder anna.weiss@gmx.de. IBAN: DE89 3704 0044 0532 0130 00.");
  expect(r.spans.map((s) => s.label)).toEqual(expect.arrayContaining(["PERSON", "PHONE", "EMAIL", "IBAN"]));
  expect(r.masked).not.toContain("anna.weiss@gmx.de");
  expect(r.roundtrip).toBe(true);
});
