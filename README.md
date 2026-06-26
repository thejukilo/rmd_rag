# Support RAG — local, zero-egress assistant for molecular diagnostic analysers

A retrieval-augmented chatbot for a global customer-support center. It answers
engineers' questions **only from your own sources** — support cases, knowledge-
base articles, engineer chat threads, and documents — and is built to **never
hallucinate**: every claim is cited, and if the answer isn't in the sources it
says so and recommends escalation.

**Hard constraint: zero data egress.** Nothing leaves your infrastructure. The
real stack runs entirely on local models via [Ollama](https://ollama.com) plus a
local vector store. No cloud APIs, including no Claude/OpenAI.

---

## What it does (the three user stories)

| Story | Command | Status in prototype |
|---|---|---|
| 1. Ask about a problem → grounded, cited answer with source links/images | `ask` | ✅ working |
| 2. Provide a picture → identify it & spot issues, grounded in sources | `ask-image` | ✅ path working; real vision needs Ollama |
| 3. Paste a problem report → detect the error & answer | `ask` | ✅ working |

---

## Two run modes

The whole system is built behind a backend abstraction, so you can run it **now**
with nothing installed, then flip one env var to the real local models.

| Mode | `SUPPORTRAG_BACKEND` | `SUPPORTRAG_STORE` | Needs | Use for |
|---|---|---|---|---|
| **dev** (default) | `dev` | `memory` | nothing (pure Python 3.9) | proving the pipeline, tests, demos |
| **real** | `ollama` | `qdrant` | Ollama + `pip install -r requirements.txt` | actual zero-egress answers & vision |

Dev mode uses deterministic fake embeddings + an extractive answerer. It exercises
the exact ingest → retrieve → cite → refuse path the real model follows, so you
can validate structure before downloading multi-GB models.

---

## Quick start (dev mode — runs immediately)

```bash
cd support-rag
python scripts/smoke_test.py          # end-to-end self-check, zero deps

python -m supportrag.cli ingest       # index the synthetic data/samples corpus
python -m supportrag.cli info         # show config + index status
python -m supportrag.cli ask "PCR-204 error right after loading reagents"
python -m supportrag.cli ask "Negative controls signal in FAM, FLU-118 warning"
python -m supportrag.cli ask-image data/samples/images/reagent_bay.png --q "What is this?"
```

## Going real (local, zero-egress)

1. Install Ollama: https://ollama.com (native install, not pip).
2. Pull a vision LLM and an embedding model:
   ```bash
   ollama pull qwen2.5vl:7b      # vision + text reasoning  (or llama3.2-vision)
   ollama pull bge-m3            # multilingual embeddings
   ```
3. Install Python deps for the real store/parsers:
   ```bash
   pip install -r requirements.txt   # qdrant-client, pypdf
   ```
4. Point the app at the real backends and re-index:
   ```bash
   # PowerShell
   $env:SUPPORTRAG_BACKEND="ollama"; $env:SUPPORTRAG_STORE="qdrant"
   python -m supportrag.cli ingest
   python -m supportrag.cli ask "PCR-204 error right after loading reagents"
   ```
   (Or copy `.env.example` to `.env` and uncomment the "real" block.)

A GPU is strongly recommended for the 7B vision model; CPU works but is slow.

---

## How it works

```
data/                      ingest/loaders.py        ingest/chunk.py
 ├─ cases/*.json   ─┐
 ├─ kb/*.md         ├─►  Documents  ─►  overlapping, citable Chunks
 ├─ chat/*.json     │                          │
 └─ docs/*.{txt,pdf}┘                           ▼
                                     backends.embed_texts  (bge-m3 | fake)
                                                │
                                                ▼
                                     store  (Qdrant | in-memory cosine)
                                                │
  question / image ──► retrieve top-k (min_score filter) ─┘
                                                │
                                                ▼
                       prompts.py  → strict "cite-or-refuse" prompt
                                                │
                                                ▼
                       backends.generate  (qwen2.5-vl | fake) ─► Answer + Sources
```

**Anti-hallucination design:**
- Retrieval drops anything below `SUPPORTRAG_MIN_SCORE` so weak matches never
  reach the model.
- The system prompt forbids outside knowledge and requires a `[S#]` citation on
  every claim, with an explicit refusal path.
- The **source list is rendered by the pipeline from what was actually
  retrieved**, so citations stay trustworthy regardless of model prose.

---

## Project layout

```
supportrag/
  config.py        env-driven settings (backend, store, models, thresholds)
  models.py        Source / Document / Chunk / Retrieved / Answer
  backends.py      Ollama* and Fake* embedding + chat backends
  store.py         InMemoryStore (json) and QdrantStore (local, on-disk)
  prompts.py       the grounding contract (system + context + refusal)
  pipeline.py      ingest / retrieve / ask / ask_image / render_answer
  ingest/
    loaders.py     parse cases, KB, chat, docs (PDF optional)
    chunk.py       overlapping chunker with provenance
  cli.py           ingest | ask | ask-image | info
data/              sample corpus (replace with your exports)
scripts/
  smoke_test.py    zero-dependency end-to-end check
```

## Collecting real data (no API access required)

You don't have admin/API access to any source, so every collector works from
what a non-admin can produce. All three are **standard-library only** and write
into `data/raw/` (git-ignored). Run them, then ingest with
`SUPPORTRAG_DATA_DIR=data/raw`.

```bash
# 1) Knowledge base — crawl the HTML site (articles + images)
python -m supportrag.collectors.cli kb https://kb.example.com/help \
    --allow "/article|/knowledge" --max-pages 500
#   • respects robots.txt, rate-limits, stays on-domain
#   • strips nav/header/footer/scripts, keeps article text + headings
#   • downloads images, preserves the original URL for citations
#   • login-protected KB?  add  --header "Cookie: <your session cookie>"

# 2) Cases — export a Salesforce report as CSV, then:
python -m supportrag.collectors.cli cases report.csv \
    --instance-url https://yourorg.my.salesforce.com
#   • robust to report preamble/footer/Grand-Totals rows
#   • add the "Case ID" column to your report to get clickable case links
#   • LIMITATION: report exports are text only — no case attachments

# 3) Chat — export your Google Chat via https://takeout.google.com
#    (select "Google Chat"), unzip it, then point at the folder:
python -m supportrag.collectors.cli chat ~/Downloads/Takeout
#   • you don't need to be a Workspace admin — Takeout exports your own
#     membership of the engineer Q&A space
```

### Roche RDKM (the main KB) — via its JSON API

`rdkm.roche.com` is an auth-gated Angular SPA backed by a clean JSON API
(`onekm-web-api-prd.azurewebsites.net`). The `rdkm` collector uses that API
directly — enumerating each section by paging the `search` endpoint, fetching
each article, converting its rich HTML to **structured markdown (tables, lists,
headings)**, preserving internal cross-links (parts/procedures), and
downloading all images (and videos) — far cleaner than scraping the SPA.

```bash
# 1) Grab a fresh Bearer token (it's short-lived, ~80 min):
#    rdkm.roche.com (logged in) -> F12 -> Network -> click any article ->
#    open the request to onekm-web-api-prd... -> copy the Authorization
#    header's token (the part after "Bearer ").
export RDKM_TOKEN='eyJ0eXAi...'        # PowerShell: $env:RDKM_TOKEN="eyJ..."

# 2) Pull articles (per product + section). Start small to sanity-check:
python -m supportrag.collectors.cli rdkm --product 11064 --section components --limit 5
#    full pull: drop --limit; add more sections / products:
python -m supportrag.collectors.cli rdkm \
    --product 11064 --section components --section procedures --section backgrounds
```

Section support:

| Section | Status |
|---|---|
| components, backgrounds, procedures, content-groups, parts | ✅ via `search` + per-section article API |
| documents | ⏳ these are **PDF files** (not HTML) — file-download path, TODO |
| error-codes, troubleshooting | ⏳ served by a **different API** — needs a separate capture |

Token handling: passed via `RDKM_TOKEN` (or `--token`), **never written to disk
or committed**. `--no-videos` skips (large) video downloads. Output lands in
`data/raw/{kb,images}/`. Test the parser/converter offline (no token):
`python scripts/test_roche.py`.

Each collector writes a manifest under `data/raw/_manifests/` recording what it
pulled. Tests: `scripts/test_collectors.py`, `scripts/test_crawler.py`,
`scripts/test_roche.py`.

## Data layout

| Path | Tracked in git? | Contents |
|---|---|---|
| `data/samples/` | ✅ yes | synthetic demo corpus — safe to commit, used by tests |
| `data/raw/` | ❌ ignored | **real** collected exports (cases, KB, chat) — never committed |
| `data/.index/` | ❌ ignored | rebuildable vector index |

The default `SUPPORTRAG_DATA_DIR=data/samples`. Once collectors have populated
`data/raw/`, run against it with `SUPPORTRAG_DATA_DIR=data/raw`.

Per-source formats (same under `samples/` and `raw/`):
- `cases/*.json` — `{id, title, problem, symptoms, error_codes, resolution, root_cause, instrument, uri}`
- `kb/*.md` — markdown; first `#` heading is the title; `![](...)` images are kept for display
- `chat/*.json` — `[{id, title, messages:[{author, text}]}]` (Google Chat export shape)
- `docs/*.{txt,md,pdf}` — manuals, error-code references, release notes

## Roadmap (next increments)

- **Reranker** (e.g. `bge-reranker`) after retrieval for sharper grounding.
- **Image→image retrieval** (CLIP embeddings) so a photo finds matching instrument photos, plus image captioning at ingest for better text retrieval.
- **Hybrid search** (BM25 + dense) for exact error-code / part-number matches.
- **Web chat UI** + conversation memory.
- **Live connectors** to replace sample exports (CRM/KB API, Google Chat API).
- **Eval harness**: a question→expected-source set to measure retrieval and
  refusal quality as the corpus grows.
- **Answer faithfulness check**: verify each `[S#]` claim is supported by its
  cited chunk before returning.
