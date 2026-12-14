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
