# pii-model

Finds and masks personal data in German text, in the browser. A 2.8 MB model plus checksum validators swaps names,
addresses, IBANs and eight other kinds of sensitive data for placeholders like `[PERSON_1]`. The mapping stays with
you, so an answer that comes back with placeholders (for example from an AI provider) can be turned back into the
real names. No server, and nothing leaves the page.

**Demo:** <https://mastermakrela.github.io/pii-model/>

> **Use at your own risk.** No system finds all personal data, and this one does not either (see [Limits](#limits)).
> Check the masked text before you pass it on. The software comes without warranty (MIT licence).

## Install

```sh
bun add pii-model
```

## Use

**In a browser, with the bundled Web Worker** (keeps detection off the main thread). Serve `dist/worker.js` and the
`model/` folder from this package next to each other; the worker loads `../model/*` relative to itself:

```text
public/pii/dist/worker.js   <- node_modules/pii-model/dist/worker.js
public/pii/model/*          <- node_modules/pii-model/model/*
```

```js
const worker = new Worker("/pii/dist/worker.js");
worker.onmessage = ({ data }) => {
  // data: { id, text, spans, containsPII, masked, restored, roundtrip, ms, mapping, mappings, loadMs } or { id, error }
  console.log(data.masked);
};
worker.postMessage({ id: 1, text: "Frau Anna Weiß, Tel. 0176 22048873" });
```

**Directly** (main thread, Bun, or anything with `fetch`):

```js
import { detect, loadTagger, restore } from "pii-model";

const tagger = await loadTagger("/pii/model/"); // a URL or a path relative to the page
const r = detect(tagger, "Frau Anna Weiß, Tel. 0176 22048873");
r.containsPII; // "yes" | "maybe" | "no"
r.masked;      // "Frau [PERSON_1], Tel. [PHONE_1]"
r.spans;       // [{ start, end, label, text, source: "model" | "validator", score? }, ...]
restore("Antwort an [PERSON_1]", r.mapping, r.masked); // "Antwort an Anna Weiß"
```

- **`text` and offsets:** `r.text` is your input with decomposed umlauts composed and invisible characters (soft hyphen,
  zero-width space, byte order mark) removed. `start` and `end` count code points of `r.text`, not of the input and not
  UTF-16 units: `Array.from(r.text).slice(start, end)`. The worker adds UTF-16 offsets into `text` as `u16: [start, end]`.
  Outside the placeholders, `masked` is exactly `r.text`.
- **`containsPII`:** `"yes"` when a validator matched or the model is sure, `"maybe"` when only weaker model spans were found.
  `score` says how sure the model is of its own span (higher is surer; validator spans have none). Masking covers every span,
  also the weak ones.
- **Corrections:** let the user add or remove spans, then call `mask(r.text, editedSpans)`. It returns `[masked, mapping]`;
  a span needs `start`, `end` and `label`, and spans must not overlap.
- **`restore(text, mapping, masked)`:** swaps placeholders back, also when the answer writes them as `[person_1]`,
  `[PERSON 1]` or `\[PERSON\_1\]`. In an answer each one becomes its longest form (`Anna Weiß`, not `Weiß`); the masked text
  itself comes back exactly. Pass `masked` so the two can be told apart. Placeholders it does not know stay as they are.
- **Placeholders already in the input** are left alone, and new numbers start above them.
- **Several documents:** a line `---` separates documents. They are detected separately and share one numbering, and
  `mapping` restores the whole text (`mappings` has one per document). `detect(tagger, text, false)` numbers each document on
  its own; then `mapping` is empty and only `mappings` can be used.
- **`loadTagger(base, fetchFn)`** throws when a model file is missing or incomplete. It takes a custom `fetch` for runtimes
  whose `fetch` cannot read local files.
- **Speed:** the network runs as WebAssembly. If your page sends a Content-Security-Policy, allow `'wasm-unsafe-eval'` in
  `script-src`; without it a JavaScript loop gives the same result, 7 (Safari) to 20 (Chrome) times slower. `tagger.kernel` is undefined then.

## What it finds

`PERSON`, `ADDRESS`, `EMAIL`, `PHONE`, `DATE_OF_BIRTH`, `ID_NUMBER` (Steuer-ID, Steuernummer, SV/RV number, KVNR,
ID card, passport, driving licence, Austrian SVNR, Swiss AHV), `IBAN`, `PAYMENT_CARD`, `LICENSE_PLATE`, `IP_ADDRESS`.
Plus `SECRET` for passwords, keys and tokens (see [Limits](#limits)).

Structured numbers are checked by checksum and format validators (IBAN mod 97, Luhn, Steuer-ID, SV number, ...);
names and addresses come from the model. Companies, order and invoice numbers and other dates are left alone
on purpose.

## Limits

- **Names without a cue** ("Herr", "Frau", a signature, a form field) are its weakest point: a bare name in running
  prose is missed more often than one with a cue.
- **False alarms:** on clean everyday text it flags something in about one file in seven, mostly words it takes for names.
  In news and web pages it marks product, place and brand names more often, and it masks public figures too.
- **Streets without a town** ("Lindenweg 4, geboren 12.08.1977") are missed more often than full addresses.
- **German only.** Other languages are not tested.
- **Credentials are caught by rules only:** `SECRET` covers known key formats, private keys and values behind a cue such as
  `Passwort:` or `API_KEY=`. In our own test it caught 21 of 50 secrets in texts the rules were not tuned on. Do not
  rely on it to keep passwords out.

## Sources and licences

The code and the model files in this package are MIT-licensed. **No training text ships**: the weights are numbers
learned from it, and the name list (`model/gazetteer.bloom`) is a Bloom filter of hashed names that cannot be read
back out. The training data and code stay in a separate repository. We used only sources that allow commercial reuse
without share-alike; the ones that ask for credit are credited here and in [NOTICE](NOTICE).

**Training data of the shipped model (v7):**

| Source | What we used | Licence | What it asks |
|---|---|---|---|
| [ai4privacy/pii-masking-openpii-1.5m](https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1.5m) | German rows, the main labelled PII data | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), Ai4Privacy / Ai Suisse SA (© 2026 Ai Suisse SA) | credit |
| [Wikinews, German](https://de.wikinews.org/) | articles as everyday text | [CC BY 2.5](https://creativecommons.org/licenses/by/2.5/), Wikinews and its authors | credit |
| [oesterreich.gv.at](https://www.oesterreich.gv.at/) | citizen-information pages (text only) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | credit |
| [tldr-pages](https://github.com/tldr-pages/tldr), German | command-line help pages | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), tldr-pages team and contributors | credit |
| [Kubernetes documentation](https://kubernetes.io/de/docs/), German | technical text | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), The Kubernetes Authors | credit |
| [Tatoeba](https://tatoeba.org/) | German example sentences | [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/), Tatoeba contributors | credit |
| [Deutscher Bundestag](https://www.bundestag.de/services/opendata) | 8 plenary protocols (20th term) | official work, § 5(2) UrhG | source credit: "Quelle: Deutscher Bundestag" |
| [gesetze-im-internet.de](https://www.gesetze-im-internet.de/) | federal laws | official work, § 5 UrhG | none |
| [rechtsprechung-im-internet.de](https://www.rechtsprechung-im-internet.de/) | federal court decisions | official work, § 5 UrhG | none |
| [Common Voice](https://github.com/common-voice/common-voice) | German sentence-collector sentences (not the Wikipedia or Europarl files) | CC0 1.0 | none |
| [Wikidata](https://www.wikidata.org/) | first names, surnames, places and streets (the name list); common nouns (the word list, and lists and tables for training) | CC0 1.0 | none |
| [OpenAssistant oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) | German questions and answers written by volunteers | Apache-2.0 | none for the model |
| German interface texts of open-source software | VS Code, Rocket.Chat (without `ee/`), Gitea, Kanboard, grocy, Uptime Kuma, WSL, Shopware (MIT); Chromium (BSD-3-Clause); Android, Thunderbird for Android, Zulip, Superset, Keycloak, Jitsi (Apache-2.0) | MIT, BSD-3-Clause, Apache-2.0 | none for the model |
| Our own scripts | synthetic letters, forms, chats, tables and logs; German ID number generators | ours (MIT) | none |
| [Faker](https://github.com/joke2k/faker) | fake names, streets and cities inside the synthetic documents | MIT | none for generated output |

Another model marked the names in the news, parliament and administration texts and the volunteers' answers:
[nym-pii-multilingual](https://huggingface.co/Wismut/nym-pii-multilingual) (MIT). Only its labels were used; it does not ship.

**Used only to measure, never trained on:** GermEval 2014 (CC BY-SA 4.0, names in Wikipedia and news sentences),
syntriq/german-pii-benchmark (Apache-2.0), and test sets written for this project.

**Checked and left out:** ai4privacy open-pii-masking-500k (Llama licence), Wikipedia and Wikisource text
(share-alike), Projekt Gutenberg (private use only), Europarl and bundesregierung.de (no stated licence), Meddies PII
sets (non-commercial), and PII models without a licence or with a non-commercial one.

Personal data in the sources: court decisions name judges, and Wikinews and the Bundestag protocols name public
figures. That text was used for training only and is not redistributed.

## Development

```sh
bun install       # also builds dist/
bun run check     # tsc
bun test          # smoke test; the Python parity tests need fixtures from the training repo and skip without them
bun run demo      # builds the demo page into _site/
bun run kernel    # only after a change in kernel/: tests it and rebuilds src/kernel.wasm.json
```

The network's inner loop lives in `kernel/`, written in [Blood](https://blood-lang.org/) and compiled to WebAssembly. The built
module is committed, so nothing else here needs the compiler. `bun run kernel` needs Blood 0.0.22 (a young language: other
versions may not build it; its `install.sh` takes `--version 0.0.22`) and a clang with `wasm-ld`; name the clang in `BLOOD_CC` if it is not Apple's.

The demo page in `demo/` is published to GitHub Pages by `.github/workflows/pages.yml`.
