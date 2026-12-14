# Proposal Bot

A Slack bot that helps a business consultant turn a client discovery-call transcript into a professional proposal (`.docx`).

1. Upload a transcript (`.txt`) in a DM with the bot.
2. The bot extracts the client's details, flags what's missing or contradictory, searches past proposals for relevant examples, writes the proposal and sends back a formatted DOCX.
3. Ask questions about the call ("what did the client say about their deadline?"). Answers come from the transcript.
4. Ask for changes ("make the timeline section more detailed"). Only that section is rewritten, and a revised DOCX is sent.
5. Everything persists: come back tomorrow and the transcript and draft are still there. A new upload is added to the same session.

It runs fully local: a Qwen 3.5 9B model served by llama.cpp, Chroma for vector search, SQLite for state. No paid APIs. Design decisions are in [DECISIONS.md](DECISIONS.md).

## Requirements

- Python 3.11+ (tested with 3.12)
- An OpenAI-compatible LLM server. This project uses **llama.cpp's `llama-server`** with a Qwen 3.5 9B GGUF on an NVIDIA GPU (8 GB VRAM is enough)
- A Slack workspace where you can create apps
- About 80 MB of disk space for the embedding model, which Chroma downloads automatically on first run

## 1. Start the local LLM server

Start it **before** the bot, in its own terminal. `--jinja` is required for tool calling.

```powershell
llama-server.exe -m <path>\Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf `
    --alias huihui-qwen3.5-9b -ngl 99 -c 65536 -np 1 `
    -ctk q8_0 -ctv q8_0 -fa on --jinja --reasoning off `
    --host 127.0.0.1 --port 8080
```

On the development machine this is wrapped in `D:\Devdaa\models\start-huihui.ps1`. Check that it's up: http://127.0.0.1:8080/v1/models

## 2. Create the Slack app

1. Go to https://api.slack.com/apps → **Create New App** → **From a manifest**, pick your workspace and paste:

   ```yaml
   display_information:
     name: Proposal Bot
   features:
     app_home:
       messages_tab_enabled: true
       messages_tab_read_only_enabled: false
     bot_user:
       display_name: Proposal Bot
       always_online: true
   oauth_config:
     scopes:
       bot:
         - chat:write
         - files:read
         - files:write
         - im:history
         - channels:history
         - app_mentions:read
   settings:
     event_subscriptions:
       bot_events:
         - message.im
         - message.channels
         - app_mention
     socket_mode_enabled: true
   ```

2. **Basic Information → App-Level Tokens → Generate Token and Scopes**: add the scope `connections:write`. This gives the `xapp-…` token (`SLACK_APP_TOKEN`).
3. **Install App → Install to Workspace**. This gives the `xoxb-…` Bot User OAuth Token (`SLACK_BOT_TOKEN`). If you change scopes later, reinstall.

Socket Mode means no public URL or ngrok is needed.

## 3. Configure environment variables

Copy `.env.example` to `.env` and fill it in:

| Variable | Example | Meaning |
|---|---|---|
| `SLACK_BOT_TOKEN` | `xoxb-…` | Bot token from step 2.3 |
| `SLACK_APP_TOKEN` | `xapp-…` | App-level token from step 2.2 |
| `LLM_BASE_URL` | `http://127.0.0.1:8080/v1` | OpenAI-compatible endpoint of llama-server |
| `LLM_MODEL` | `huihui-qwen3.5-9b` | Model alias given to llama-server |

`.env` is git-ignored. Never commit it.

## 4. Install and run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:api --port 8000
```

Do **not** use `--reload`: the reloader starts a second process and therefore a second Slack connection, so every message would be handled twice.

On startup the log shows:
- `LLM server reachable` (or an error telling you to start llama-server first)
- `Proposals collection has 80 chunks` (past proposals ingested into Chroma; skipped if already done)
- `Slack bot connected (Socket Mode)`

Health check: http://127.0.0.1:8000/health returns `{"status":"ok","llm_server":true}`.

## Using the bot

Open a DM with **Proposal Bot** in Slack.

| You send | The bot |
|---|---|
| A `.txt` transcript | Posts progress, lists what's missing or unclear, then sends `proposal.docx` (~1–2 min) |
| A question, e.g. *"What did the client say about their deadline?"* | Answers from the transcript |
| A change, e.g. *"make the timeline section more detailed"* or *"the budget is confirmed at $80k"* | Rewrites only that section and sends a revised DOCX |
| *"looks good, approved"* | Sends the approved DOCX |
| Another `.txt` transcript | Adds it to the same session and regenerates the proposal from all transcripts |

Sections marked `[TO CONFIRM: …]` are highlighted in yellow in the DOCX. They're the things the call didn't settle.

Test data: `data/client_transcript.txt` (from the assessment) and `data/client_followup_transcript.txt` (a synthetic follow-up call written to test merging a second upload).

## Test scripts

Manual checks that run the real components (all except the first two need llama-server). Run them from the project root with the venv active. On Windows, set `$env:PYTHONIOENCODING="utf-8"` first.

| Command | Checks |
|---|---|
| `python -m scripts.test_search` | Section chunking, metadata labels, semantic search with and without filters |
| `python -m scripts.test_db` | SQLite state; run twice to see persistence |
| `python -m scripts.test_intake` | Intake agent: profile + missing/unclear fields |
| `python -m scripts.test_research` | Research agent: searches it chose, excerpts, tool fallback |
| `python -m scripts.test_pipeline` | Full pipeline without Slack → `output/test_pipeline.docx` |
| `python -m scripts.test_followup` | Router, Q&A, and that a revision changes only one section |
| `python -m scripts.test_router` | Router accuracy on 16 tricky messages |
| `python -m scripts.test_persistence [--merge]` | What's stored per session; `--merge` adds the follow-up call |

## Resetting state

Stop the server, then delete `state.db`, `chroma\` and `output\`. They're all regenerated: tables are recreated and the proposals are re-ingested at startup. Also do this if you change the embedding model.

## Project layout

```
main.py            FastAPI app, /health, lifespan (DB init, proposal ingest, Slack connection)
slack_app.py       Bolt app: upload → pipeline, text → Router → Q&A / Reviser
agents.py          Intake, Research (+ search tool), Writer, Router, Q&A / Reviser
graph.py           LangGraph pipeline: intake → research → plan → write
ingest.py          Chroma collections, chunking, search
db.py              SQLite schema and helpers
docx_builder.py    Sections → .docx
data/              Past proposals + test transcripts
scripts/           Manual test scripts
docs/              Full decision log
```

## Troubleshooting

- **"LLM server not reachable"**: start llama-server first and check `LLM_BASE_URL`.
- **"Sending messages to this app has been turned off"** in Slack: App Home → enable *Allow users to send Slash commands and messages from the messages tab*, then reload Slack.
- **The bot replies twice**: two server processes are running (e.g. `--reload`, or an old terminal still open).
- **"Sorry, something went wrong"**: the full traceback is in the uvicorn terminal.
