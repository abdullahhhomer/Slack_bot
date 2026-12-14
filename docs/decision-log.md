# Decision log (full, in build order)

The running log kept while building, step by step, including bugs found in testing and the measurements behind each choice. The condensed version is [DECISIONS.md](../DECISIONS.md).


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

## Structured state (SQLite)
- **SQLite, not Postgres.** It's a single file (`state.db`) in the Python standard library, so there's no server or Docker. One bot process with one consultant at a time doesn't need Postgres's concurrency. The SQL is plain enough to move to Postgres later if several bot instances were needed.
- **Plain `sqlite3`, no ORM.** Three small tables, with every query visible in `db.py`.
- **Schema** (everything keyed by `session_id = channel:user`):
  - `transcripts(id, session_id, filename, text, uploaded_at)`: one row per upload, so a session can have several. `id` doubles as `upload_id` in the Chroma metadata.
  - `profiles(session_id PK, data JSON)`: the latest `ClientProfile` per session. JSON because it's produced and validated as a whole by Pydantic and never queried field by field. Upserted with `ON CONFLICT`.
  - `sections(session_id, key, title, content, position, PK(session_id, key))`: one row per proposal section. This is what makes revision targeted: `update_section` touches one row, and the DOCX is rebuilt from all rows in `position` order.
- **New upload = add, not replace.** `get_combined_transcript` joins all of a session's transcripts in upload order under their file names, and the pipeline re-runs on that and replaces the sections in one transaction.
- **One short connection per function call** (a context manager that commits or rolls back, then closes). Bolt runs handlers in worker threads and sqlite3 connections shouldn't be shared across threads. For this load, opening a connection costs nothing.
- `update_section` raises if the key doesn't exist, so a bad revision target fails loudly instead of silently doing nothing.

## LLM calls and structured output
- **One `ChatOpenAI` client** pointed at llama-server's OpenAI-compatible API, so swapping to a hosted model is a `.env` change. `temperature=0` for extraction and classification.
- **`method="json_schema"` over `function_calling`.** Measured on the test transcript: function_calling was faster (5.6 s vs 13 s) but *picked* one budget out of a disagreement and got the year wrong. With json_schema, llama.cpp compiles the Pydantic schema into a grammar and constrains every generated token, so the JSON is structurally valid by construction.
- **One helper, `structured_call()`, used by every agent:** it validates with Pydantic and, on invalid output, sends the error back and retries once. A reply cut off by the length limit counts as invalid too.
- **Runaway-generation guard (learned the hard way).** At temperature 0 the 9B model once fell into a loop, appending near-duplicate `missing_or_unclear` items until it timed out (5 min × 3 automatic client retries). Fixes, in layers: list fields have `max_length`, which becomes `maxItems` in the schema and is enforced by the grammar, so a list physically can't grow forever. There's a global `max_tokens=2048`, because llama-server has no output limit by default. `max_retries=0` so failures surface quickly instead of being silently retried. (Gotcha: `llm.bind(max_tokens=…)` is lost when `.with_structured_output()` is called on it, so the cap is set on the client.)
- **Calls are sequential:** llama-server runs with one slot (`-np 1`).

## Agent 1: Intake
- **Job:** transcript → `ClientProfile` (`company_name, industry, problem, goals[], budget, timeline, stakeholders[], missing_or_unclear[]`). It does no writing and no retrieval.
- **Missing or ambiguous info is flagged, never guessed.** Unstated fields are `null`, and each gap or contradiction becomes a `missing_or_unclear` item `{field, reason}`. `field` is a `Literal` of the profile's own field names, which stopped the model inventing extra "missing" fields (staff_count, system_age…). Relative dates are resolved from the transcript's own date ("Q3 this year" → Q3 2026).
- **Result on the test transcript:** both real conflicts are caught (budget: CEO $50k fixed vs Ops Manager "up to $120k"; timeline: Q3 target vs Q4 realistic) with no false alarms, in ~6 s.
- **Known limitation:** the 9B model still puts the primary statement in `budget`/`timeline` ($50k, Q3) and the alternative only in `missing_or_unclear`, despite being asked to record both. Mitigation: the Writer receives `missing_or_unclear` as well, and the list is posted to Slack after Intake so the consultant resolves it (human in the loop). A bigger model, or a dedicated "conflicts" field, would fix it.

## Agent 2: Research (tool calling)
- **Job:** decide what to look up in past proposals for this client, run the searches, and return a digest. It doesn't write proposal text.
- **Tool:** `search_proposals(query, industry=None, section_type=None)`, a LangChain `@tool`. Its schema comes from the type hints and docstring, and `section_type` is a `Literal` of the fixed section types, so the model can only pick valid values. The known industries are read from Chroma and put in the prompt, so the agent maps "Retail / Warehousing" to the `retail` filter.
- **Fallback:** if a filtered search returns nothing (e.g. `section_type="problem"`, which no proposal has, or an unknown industry), the tool reruns without filters and tells the model so in the result. An empty result would only make a small model retry blindly.
- **Explicit tool loop** (`bind_tools` + a `for` loop over at most 5 model turns): the model replies with `tool_calls` → the code runs each one and appends a `ToolMessage` → repeat until it replies in plain text. If it's still calling tools after 5 turns, it's asked for its summary without tools. I chose this over a prebuilt agent executor so every step is visible and explainable. In practice Qwen issues all its searches in one turn (parallel tool calls), so it takes ~11 s.
- **`response_format="content_and_artifact"`:** the tool returns text for the LLM **and** the raw result dicts for the code. The digest's `excerpts` are therefore exactly what Chroma returned (de-duplicated by chunk id), not the model's memory of it.
- **Digest = `{searches, excerpts, notes}`.** `notes` is the agent's short "which proposals matter and why". It's LLM-written and can be wrong: in one run it called the fleet budget "~$50k" when it's $89,500. So the Writer gets the raw excerpts as the source of truth and the notes only as guidance.
- **Prompt names the searches explicitly** (core problem, same filtered by industry, one each for solution/timeline/budget). With only "e.g." examples, the model skipped budget examples.

## Transcript chunking (second RAG source)
- **Chunked by speaker turn** (one paragraph = one turn), packed into chunks of up to ~1500 chars. Each chunk starts with the last whole turns of the previous one (up to ~300 chars of overlap), so a question and its answer are rarely split. Turns are never cut mid-sentence, so overlap is 0 when the last turn alone is longer than 300 chars (1 of 4 boundaries in the test transcript). The test transcript gives 5 chunks.
- Metadata `session_id`, `upload_id`, `filename`. Every transcript search is filtered by `session_id`, so one consultant's clients never leak into another's answers.

## Agent 3: Writer (plan, then write)
- **Two stages, because a 9B model does much better with small tasks than with one huge JSON reply.**
  1. **Plan:** structured output `Outline{sections: [{key, title, purpose, topics}]}`. The model picks titles, order, combining/splitting and extra sections. On the test transcript it chose e.g. "The Q3 2026 Rollout" and "Investment & Allocation".
  2. **Write:** one plain-text call per section (the progress message "Writing section 3/6…" comes from this loop).
- **Structure is not hardcoded, but requirements are enforced.** Each planned section is tagged with the `topics` it covers. A Pydantic validator checks that all required topics (cover, executive_summary, solution, timeline, budget, next_steps) are covered and that the first section is the cover. If not, the error goes back to the model via the `structured_call` retry. This was needed: the first version silently left out Next Steps.
- **Per-section retrieval from both sources:** each section call gets (a) the client's own words, i.e. transcript chunks searched by the section's title and purpose, filtered by session, and (b) only the research excerpts whose `section_type` matches the section's topics (the timeline section sees past timelines only).
- **Why the per-section filtering:** the first version gave every section all 15 past excerpts, and the model copied other clients' facts ("legacy WMS has no API", "$54,000", even the names Northgate and Summit) and repeated content across sections. After the fix every fact came from Brightline's own call (QuickBooks + Shopify, keep Raj's system, Atlanta Q3) and no other client's name leaked. The examples are explicitly labelled as other companies' proposals.
- **Missing info:** the profile's `missing_or_unclear` items are passed as a separate **OPEN QUESTIONS** block. When they were buried in the profile JSON the model never wrote a `[TO CONFIRM: …]` marker. The DOCX highlights these markers in yellow so the consultant sees what to resolve.
- The **cover** gets a short fixed instruction (who it's for, who prepared it, date, subtitle) because the model otherwise wrote three paragraphs of summary there. That is page-format guidance, not content structure.
- `temperature=0.3` for prose; the code strips a repeated section title from the start of each section.
- **Known limitations (9B model):** some sections still open with "This section…", a few generic details still leak from examples (e.g. "within 60 seconds"), the budget line items are plausible but invented, and the budget section explains the $50k-vs-range question in prose instead of adding a marker. The consultant fixes these through the revision loop. A larger model would reduce them.

## Pipeline (LangGraph)
- `StateGraph` over a typed `ProposalState` dict: `intake → research → plan → write`. Each node calls one agent and returns only the keys it adds. It's linear today, but the graph makes the data flow explicit and is where a conditional edge would go (e.g. stop after intake if the transcript has no client at all).
- Results are saved to SQLite **inside the nodes** as soon as they exist, so a failure while writing doesn't lose the profile.
- **Progress reporting** goes through a `notify` function passed in LangGraph's run `config`, so the graph knows nothing about Slack (the test script passes `print`, the bot passes `say`).
- **Human in the loop, first touch point:** right after Intake the bot posts the `missing_or_unclear` list to Slack, before the slow writing starts.
- **Upload handling:** save to SQLite → index in Chroma → re-run the pipeline on *all* of the session's transcripts combined → replace the sections → build DOCX → `files_upload_v2`. Non-`.txt` uploads are rejected with a message. A full run takes ~70 s on the RTX 5060.

## Agent 4: Router
- **Job:** classify a text message as `question | revision | approve | other` (structured output with a `Literal`, so the grammar allows only those four values). File uploads are detected in code and never go through the Router: no LLM is needed to see that a message has a file.
- It's a separate agent because routing is a different decision from answering or editing, and keeping the prompt tiny makes the 9B model reliable.
- **Bug found in the Slack test:** "whats the budget?" was routed as `revision` (the bot rewrote the budget section instead of answering), because a bare topic that is also a section name sounded like a change request. Fix: the prompt now defines the categories by *intent* (asking for information vs asking for a change, even when the change is phrased as a question), with examples on both sides of that line. `scripts/test_router.py`: 16/16 tricky messages correct, including "can you shorten the budget section?" → `revision` and "the go-live is end of October" (a correction) → `revision`.
- Routing to the next agent happens in the Slack handler (`handle_text`): question → Q&A, revision → Reviser, approve → resend the DOCX as approved, other → a short help message.

## Agent 5: Q&A and Reviser
- **Q&A = RAG over the client's own words.** It searches the `transcripts` collection **filtered by `session_id`**, and the model answers only from the 3 retrieved chunks, saying who said what, or "the transcript doesn't cover it" (tested: "Who is their CFO?" → not covered, no invented name).
- **Query rewriting before search (found in testing).** Embedding the raw question "What did the client say about their deadline?" ranked the two chunks about the timeline 4th and 5th of 5: the filler words match every chunk of a client call equally. One small structured call first turns the question into a topical query ("deadline due date time schedule…"), and the right chunks then come first. It costs ~1 s.
- **Several calls: chunks in call order (found in the Slack merge test).** After the follow-up upload, "whats the budget" answered $50k from the first call although the $80k chunk from the follow-up *was* retrieved: chunks arrive in relevance order, and nothing said which call was later. Now retrieved chunks are sorted by `upload_id` (call order), and *only when they come from more than one call* the prompt adds "a later call is the current answer, mention the change". With a single call that sentence made the model talk about "the most recent call", so it's conditional.
- **Revision touches exactly one section**, in two calls:
  1. **Pick the target:** the schema is built at runtime with `create_model` so `key` is a `Literal` of the draft's *existing* section keys. The grammar makes an invented or misspelled key impossible.
  2. **Rewrite** that section from its current text + the request + the profile + transcript chunks relevant to the request. Only that row is updated (`update_section`) and the DOCX is rebuilt from all rows. The test confirms the other 5 sections stay byte-for-byte identical.
- **Human in the loop:** the consultant's message is treated as confirmed information ("the budget is confirmed at $80k"), so it resolves `[TO CONFIRM]` markers. This is how the gaps flagged after Intake get closed.
- The Reviser has its own prompt instead of reusing the Writer's. It edits existing text ("keep the rest unless asked"), whereas the Writer writes from scratch with past examples. It doesn't need the research excerpts, which aren't stored.
- **Approve** resends the current DOCX as the approved version. There's no separate "approved" state in the DB (not needed for the flow, so not built).
- **Known limitations:** a correction that affects several sections (e.g. a new budget also mentioned in the executive summary) only updates the one picked section; the consultant can send a second request. Q&A sees 3 chunks, so it can miss facts that only appear elsewhere (e.g. job titles in the transcript header).

## Persistence across sessions
- **Everything a session needs lives on disk, keyed by `session_id`:** transcripts, profile and sections in `state.db`, transcript chunks in `chroma/`. Nothing is kept in process memory between messages, so a restart (or coming back the next day) changes nothing: Q&A searches Chroma, revisions read and write the `sections` rows, and the DOCX is rebuilt from those rows.
- **A new upload is added, not a fresh start:** the transcript gets a new `transcripts` row and new Chroma chunks (with its own `upload_id`), then the pipeline re-runs on `get_combined_transcript()`, i.e. all calls in upload order, each under its file name. The draft is regenerated as a whole because new information can change any section, which is simpler and more consistent than patching sections one by one. Revisions made before the new upload are therefore replaced; the consultant can re-apply them.
- **Later calls override earlier ones:** the Intake prompt says so explicitly.
- **Tested with a synthetic follow-up call** (`data/client_followup_transcript.txt`, written by me, not part of the assessment data): the board confirms an $80k ceiling, go-live moves to end of October (Q4), and ShipStation is chosen. After merging, the profile shows budget `80,000` and timeline `End of October 2026`, and the new draft has a Q4 rollout schedule and ShipStation in scope.
- **Known limitation:** after the merge, Intake still lists budget and timeline under `missing_or_unclear`, with reasons that say "resolved in follow-up", so the Slack message still offers to mark them `[TO CONFIRM]`. The 9B model doesn't fully follow "don't flag what a later call resolved".
- `scripts/test_persistence.py` prints what is stored per session. Every run is a fresh process, so its output is read back from disk.

## Final review against the assessment brief
Re-reading the brief against a real generated DOCX found three gaps in the proposal document, all fixed:
- **"Budget range" was a single figure** (`Total project cost: $80,000`). When the plan prompt switched to topic names, "a budget range" became just `budget` and the word "range" was lost. Fix: per-topic content rules (`TOPIC_INSTRUCTIONS`): the budget must be a range (low to high) with what drives each end. Result: "$50,000 to $120,000" plus a `[TO CONFIRM]` on the final ceiling.
- **Required sections weren't recognisable from their headings** ("Investment & Value", "Path to Implementation" for next steps). The brief forbids hardcoding the structure, so the planner still writes the titles, but the prompt now requires each title to name its topic in plain words. Result: "Budget: The $50k Starting Point with Flexibility", "Next Steps: Aligning on Scope and Kick-Off".
- **The cover wasn't its own page.** `build_docx` adds a page break after the cover section.
- Also: next steps repeated the month-by-month timeline. The next_steps content rule asks for concrete actions and owners. Result: workshop with the CEO and ops manager, a session with Raj, presenting the baseline to the board.
