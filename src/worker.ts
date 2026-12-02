// Web Worker: loads ../model/* (relative to this file) once, then answers {id, text, shared?} with the detect() result (+ UTF-16 offsets for the page).
import { detect } from "./detect";
import { Txt } from "./pyre";
import { loadTagger } from "./index";

const ready = (async () => {
  const t0 = performance.now(), tagger = await loadTagger(new URL("../model/", location.href));
  return { tagger, loadMs: performance.now() - t0 };
})();

self.onmessage = async (e: MessageEvent<{ id: number; text: string; shared?: boolean }>) => {
  const { id, text, shared = true } = e.data;
  try {
    const { tagger, loadMs } = await ready;
    const out = detect(tagger, text, shared), T = new Txt(out.text);
    const spans = out.spans.map((s) => ({ ...s, u16: [T.u(s.start), T.u(s.end)] }));
    postMessage({ id, ...out, spans, loadMs });
  } catch (err) {
    postMessage({ id, error: String((err as Error)?.stack ?? err) });
  }
};
