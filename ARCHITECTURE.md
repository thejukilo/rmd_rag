# Architecture — two deployment targets, one shared engine

This project ships in **two forms**, both built on the **same core engine**:

1. **Server–client** — a central, on-prem GPU server runs the engine; support
   engineers reach it through a web browser and install nothing.
2. **Full offline** — the entire engine + models + data are bundled into a
   desktop app that runs on the engineer's laptop with **no network at all**
   (a multi-GB install is acceptable). For field engineers at customer sites
   with poor/no connectivity.

Both honor the hard constraints: **zero data egress** (everything local to the
company's infrastructure or the device) and **never hallucinate** (answer only
from retrieved sources, with citations).

---

## One engine, two shells

```
                    ┌──────────────────────────────────────┐
                    │  SHARED CORE — the `supportrag` pkg   │
                    │  ingest · retrieve · ground · cite    │
                    │  backends.py  -> swappable models     │
                    │  store.py     -> vector index         │
                    │  data/        -> portable bundle      │
                    └───────────────┬──────────────────────┘
                                    │  (planned) thin HTTP API: /ask, /ask-image, /ingest
          ┌─────────────────────────┴──────────────────────────┐
          ▼                                                     ▼
   SERVER–CLIENT                                         FULL OFFLINE
   ┌───────────────────────────┐                  ┌───────────────────────────┐
   │ central server (GPU)       │                  │ desktop app (Tauri/Electron│
   │  API + Ollama + Qdrant     │                  │  + bundled API + Ollama    │
   │  + all KB data             │                  │  + index + data on-device) │
   └─────────────▲─────────────┘                  └─────────────▲─────────────┘
                 │ HTTPS / VPN                                   │ localhost
        browser (web UI)                              same web UI in a local webview
        installs nothing                              everything on the laptop
```

**The web UI and the HTTP API are identical in both.** The only differences:

| | Server–client | Full offline |
|---|---|---|
| Where the engine runs | central server | the user's device |
| Model size | large (server GPU) | laptop-friendly (smaller/quantized) |
| Data | lives on the server | a synced bundle on the device |
| User installs | nothing (browser) | one desktop app |

---

## Shared core (already built)

The `supportrag` package is the engine, and it's deliberately deployment-neutral:

- **`backends.py`** — `make_embeddings()` / `make_chat()` choose the model
  implementation from config. Server and offline pick different model sizes via
  one env var; the pipeline code is unchanged.
- **`store.py`** — file-based vector index (in-memory/JSON now, local Qdrant
  next). A directory you can copy = the shippable index.
- **`data/`** — the KB articles + images on disk. Already portable; this *is*
  the offline bundle.
- **`pipeline.py` / `prompts.py`** — retrieval + strict cite-or-refuse grounding,
  shared by both.

Because of this, **collecting the data once serves both targets** — the
`data/raw` corpus we build now is exactly what the offline app ships and what
the server indexes.

---

## To be built (later phases, after data + Ollama)

1. **HTTP API layer** (e.g. FastAPI) wrapping the pipeline: `/ask`,
   `/ask-image`, `/ingest`, `/sources/{id}`. One API, used by both shells.
2. **Web UI** — a browser chat client calling the API (formatted answers,
   inline images, source links). Serves the server version directly and the
   offline version via a local webview.
3. **Desktop packaging** — Tauri/Electron app that launches the local API +
   Ollama and opens the UI against `localhost`. One installer, fully offline.
4. **Data bundle + sync** — the server publishes a versioned, **per-product /
   per-region scoped** snapshot (index + articles + images). The offline app
   downloads/updates it when online so offline copies don't go stale. Scoping
   keeps each engineer's bundle to the products they service (GBs, not 100s).
5. **Offline model tier** — a smaller/quantized vision+text model for laptops;
   optional "hybrid" behavior (use the server model when reachable, the local
   model otherwise).

---

## Design rules to keep both targets open (apply from now)

- Keep the engine **deployment-agnostic** — no code path assumes "server" or
  "device"; everything goes through config + the backend/store abstractions.
- Keep the **index and data as a portable directory bundle** (copy-and-run).
- Keep the **model layer swappable** (Ollama interface; size chosen by config).
- Scope data by **product/region** so bundles stay shippable.
- Never introduce a hard dependency on an external service (zero egress).
