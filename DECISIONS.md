# Decisions

A Slack bot that turns a client discovery-call transcript into a proposal DOCX, answers questions about the call and revises single sections on request. It runs fully local: **Qwen 3.5 9B (Q4) on llama.cpp** on an 8 GB laptop GPU, with embeddings on CPU. Many choices below are shaped by making a small local model reliable. The full step-by-step log, with the bugs found and the measurements behind each choice, is in [docs/decision-log.md](docs/decision-log.md).

## Architecture

```
Slack DM (Socket Mode) ──> slack_app.handle_message
   ├─ file upload (detected in code) ─> save to SQLite + index in Chroma
   │     └─> LangGraph: intake ─> research ─> plan ─> write ─> DOCX ─> Slack
   └─ text ─> Router agent ─┬─ question ─> Q&A (RAG over this session's transcripts)
                            ├─ revision ─> Reviser: pick ONE section ─> rewrite ─> DOCX
                            └─ approve / other
```

FastAPI hosts `/health` and starts the Bolt Socket Mode connection in its `lifespan` (`connect()`, non-blocking), so no public URL is needed. Proposals are ingested into Chroma at startup.

## Agents: one job each

| Agent | Job | Output |
|---|---|---|
| Intake | Extract facts from the transcript; flag gaps, never guess | `ClientProfile` (structured) |
| Research | Decide what to search for in past proposals, via **tool calling** | digest: searches, excerpts, notes |
| Writer | (1) plan the outline, (2) write each section | `[{key, title, content}]` |
| Router | Classify a text message | `question / revision / approve / other` |
| Q&A / Reviser | Answer from the transcript / rewrite one section | text / one updated section |

They're separate because each needs different inputs and a different prompt, and a 9B model is far more reliable on one small task than on one large one (the assessment also forbids a single do-everything call). Every structured call goes through one helper, `structured_call()`: `json_schema` output (llama.cpp turns the schema into a grammar, so the JSON is valid by construction), Pydantic validation, and **one retry with the error** fed back.

- **Research** has a `search_proposals(query, industry, section_type)` tool and an explicit loop (`bind_tools`, run each `tool_call`, append a `ToolMessage`, at most 5 turns), so every step is visible. If a filter matches nothing, the tool falls back to an unfiltered search. The digest keeps the *raw* retrieved excerpts, not the model's summary of them, because in testing the summary misquoted a budget.
- **Writer, plan stage:** the model chooses titles, order, merges/splits and extra sections. We only state which topics must be covered. Each planned section is tagged with the `topics` it covers, and a validator rejects an outline that misses a required topic, so the structure is the model's but the requirements are guaranteed. This was needed: the first version silently dropped Next Steps. Titles must name their topic in plain words (the model writes e.g. "Timeline: Launching by Q3 2026 with Q4 Fallback"), so a reader finds every required section. A few topics carry *content* rules, not structure: the cover is a short separate page, the budget is a **range** with what drives each end, and next steps are concrete actions, not a second timeline.
- **Reviser:** the target-section schema is built at runtime so `key` can only be an *existing* section key. Only that SQLite row changes, and the test shows the other sections stay byte-for-byte identical.

## RAG and vector search

- **Chroma** (embedded, persistent folder): no server, native metadata filters (`where`, `$and`), enough for 10 proposals plus transcripts. **Embeddings:** Chroma's built-in all-MiniLM-L6-v2 (ONNX, CPU), because the GPU is busy with Qwen. Cosine distance. One embedding model for all collections.
- **Proposals are chunked by section.** The files separate sections with `---` and ALL-CAPS headings; a section is the unit the Writer wants ("an example timeline"). Metadata: `source`, `industry` (from the file name, `retail2` becomes `retail`) and `section_type`, normalised from varied headings (`OVERVIEW` → `executive_summary`, `WHAT WE WILL BUILD` → `solution`) with a small keyword map. The keyword map only *labels* chunks for filtering; retrieval itself is embedding similarity.
- **Transcripts are chunked by speaker turn**, ~1500 characters with ~300 characters of overlap made of whole turns. Metadata: `session_id`, `upload_id`. All transcript searches are filtered by `session_id`.
- **Both sources are used while writing:** each section gets transcript chunks retrieved for its purpose (the client's own words) plus only the research excerpts matching its topics, labelled as *other companies' proposals*. Giving every section all 15 excerpts made the model copy other clients' facts and names.
- **Q&A rewrites the question into a topical query first:** the raw question "What did the client say about their deadline?" ranked the right chunks 4th and 5th of 5. With several calls, retrieved chunks are put in call order so later calls read as updates.

## State: SQLite

A single file in the standard library. One bot process doesn't need Postgres. Plain SQL, one short connection per call (Bolt handlers run in threads). Everything is keyed by `session_id = channel:user`:

- `transcripts(id, session_id, filename, text, uploaded_at)`: one row per upload; `id` is the Chroma `upload_id`
- `profiles(session_id PK, data JSON)`: the latest `ClientProfile`, never queried by field
- `sections(session_id, key, title, content, position, PK(session_id, key))`: one row per section, which is what makes single-section revision possible

Nothing is held in memory between messages, so restarts are invisible. A new upload adds a row, and the pipeline re-runs on all of the session's transcripts combined (later calls override earlier ones).

## Coordination: LangGraph

The pipeline is a `StateGraph` over a typed state: `intake → research → plan → write`. Each node calls one agent, returns only the keys it adds, and saves its result to SQLite immediately. Progress messages go through a `notify` function in the run config, so the graph doesn't depend on Slack. Message routing stays in the Slack handler because it's a per-message decision, not part of the pipeline.

## Missing or ambiguous information

Intake leaves unstated fields `null` and lists each gap or contradiction in `missing_or_unclear` (`field` restricted to the profile's field names, plus a reason). On the test transcript it catches exactly the two real conflicts: budget ($50k fixed vs up to $120k) and timeline (Q3 vs Q4). This list is posted to Slack right after Intake (**human in the loop**), passed to the Writer as an **OPEN QUESTIONS** block, and turned into `[TO CONFIRM: …]` markers that the DOCX highlights in yellow. The consultant's replies are treated as confirmed facts by the Reviser.

## Making a small local model reliable

- Lists in schemas have `max_length`, which becomes `maxItems` in the grammar. At temperature 0 the model once looped, appending `missing_or_unclear` items for over 10 minutes. There's also a global `max_tokens=2048` and no hidden client retries.
- Short prompts with concrete examples. Example-driven fixes were confirmed with test scripts, e.g. the Router: 16/16 on tricky messages after a misrouting bug found in Slack.

## What I didn't finish and why

- **No automated test suite.** The `scripts/test_*.py` files are manual checks against the real local LLM. A pytest suite with a mocked LLM for the deterministic parts (chunking, DB, DOCX, the validators) is the next thing I'd add. I prioritised a working end-to-end flow.
- **Writer quality is limited by the 9B model.** Some sections still open with "This section…", budget line items are plausible but invented, and a few generic details still leak from examples. A larger model, or a review agent that checks each section against the profile, would help.
- **Intake residuals:** `budget` and `timeline` hold the primary value, with the alternative only in `missing_or_unclear`. After a follow-up call it still flags items it says were resolved.
- **Revisions are single-section by design**, so a correction that affects several sections (a new budget also mentioned in the summary) needs one request per section. A new upload regenerates the whole draft, so earlier manual revisions are lost.
- **Not production-ready:** one LLM slot means requests from several users queue up, and there's no job queue. A failed pipeline can't resume from saved state. "Approve" isn't stored as a status. Only `.txt` uploads are accepted. Only DMs were tested. There's no data retention policy.
- **Retrieval upgrades not done:** `bge-small-en-v1.5` embeddings, multi-label `section_type` (`TIMELINE AND COST` is tagged `timeline` only), and more chunks for Q&A (it uses 3, so facts in the transcript header can be missed).
