# Decisions

Running log of design choices. Tidied into the final 1–2 page doc in the last step.

## Setup / infrastructure
- **No Docker.** Every component is local: Chroma is a folder, SQLite is a file and llama.cpp runs natively with CUDA. Docker on Windows would add GPU passthrough complexity for no benefit.
- **FastAPI + Bolt Socket Mode in one process.** The Slack connection is opened in FastAPI's `lifespan` with `SocketModeHandler.connect()` (non-blocking) and closed on shutdown. Socket Mode means no public URL or ngrok is needed.
- **Run without `--reload`.** The reloader would open a second Slack connection, so each event would be handled twice.
- **Sync Bolt `App`, not `AsyncApp`.** Bolt runs sync handlers in a worker thread, so slow LLM calls don't block the websocket. The code also stays simpler (no async everywhere).
- **Loop protection.** Messages with `bot_id` are ignored, and only messages with no subtype or subtype `file_share` are handled (edits, deletes and joins are skipped).
- **File download** uses `url_private_download` with a Bearer token. If Slack returns HTML (a login page, which means a missing scope), it's raised as an error instead of being treated as transcript text.
- **Startup LLM check.** `lifespan` pings `LLM_BASE_URL/models` and logs how to start llama-server if it's down. `/health` reports the same.
- **Session ID = `channel:user`.** In a DM this is stable per consultant, so state can be keyed on it.

## Vector store (Chroma)
- **Chroma, persistent local folder (`chroma/`).** It runs embedded in the Python process, so there's no server or Docker to run and it's enough for ~10 proposals plus transcripts. It supports metadata filters (`where`, including `$and`) natively.
- **Embeddings: Chroma's built-in `all-MiniLM-L6-v2` (ONNX, CPU).** It's fully local with no extra install, and the CPU is free while the GPU runs Qwen. One shared embedding function is used for every collection; if the model changes, delete `chroma/` and re-ingest. Possible upgrade: `BAAI/bge-small-en-v1.5` via `sentence-transformers` for better retrieval, at the cost of installing PyTorch.
- **Cosine distance** (`configuration={"hnsw": {"space": "cosine"}}`), the standard measure for sentence embeddings. Lower distance means more similar.
- **Proposal chunking = one chunk per section.** I looked at the files first: sections are separated by `---` lines and start with an ALL-CAPS heading, and the first block is the cover. A section is the natural retrieval unit (the Writer wants "an example timeline", not half of one). Sections are short (a few hundred words), so no further splitting is needed. The heading stays in the chunk text so the embedding knows what the section is about.
- **Heading-less blocks** (`Note: ...` after a `---`) are merged into the previous section, because they are footnotes to it.
- **Metadata:** `source` (file name), `industry` (from the file name with trailing digits stripped: `retail2` → `retail`), `heading` (original) and `section_type`. Headings vary between files (`OVERVIEW` vs `EXECUTIVE SUMMARY`, `WHAT WE WILL BUILD` vs `PROPOSED SOLUTION`), so a small ordered keyword map normalises them to `executive_summary, problem, solution, timeline, budget, next_steps, about, other`. The cover block is `about`. One-off sections (assumptions, compliance) are `other`.
- **Known limitation:** each chunk gets one `section_type`, so `TIMELINE AND COST` is tagged `timeline` only and a `budget` filter won't return it. Accepted because it's a single file, and an unfiltered search still finds it.
- **Idempotent ingest at startup:** each file is skipped if a chunk with that `source` already exists. Restarts are instant and a newly added proposal file is still picked up. IDs are `<file>::<n>`.
- The keyword map is used only to *label* chunks for filtering. Retrieval itself is pure embedding similarity (`scripts/test_search.py` shows queries matching sections that share no keywords with them).
