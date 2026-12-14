"""Slack Bolt app and the message handler.

Routing lives here: a file upload runs the proposal pipeline. (Text messages are routed to
the Q&A / revision agents in the next step.)
"""
import logging
import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from slack_bolt import App

import db
import ingest
from docx_builder import build_docx
from graph import run_pipeline

load_dotenv()
log = logging.getLogger(__name__)

SLACK_BOT_TOKEN = os.environ["SLACK_BOT_TOKEN"]
OUTPUT_DIR = Path("output")

app = App(token=SLACK_BOT_TOKEN)


def download_slack_file(file_info: dict) -> str:
    """Download a file the user uploaded to Slack and return its text."""
    response = requests.get(
        file_info["url_private_download"],
        headers={"Authorization": f"Bearer {SLACK_BOT_TOKEN}"},
        timeout=30,
    )
    response.raise_for_status()
    # Without the files:read scope Slack returns an HTML login page instead of the file.
    if "text/html" in response.headers.get("Content-Type", ""):
        raise RuntimeError("Slack returned HTML instead of the file (check the files:read scope).")
    return response.content.decode("utf-8", errors="replace")


def send_docx(client, channel: str, session_id: str, sections: list[dict], comment: str) -> None:
    """Build the proposal DOCX from the sections and upload it to the conversation."""
    path = OUTPUT_DIR / f"{session_id.replace(':', '_')}.docx"  # ':' is not allowed in Windows file names
    build_docx(sections, path)
    client.files_upload_v2(
        channel=channel,
        file=str(path),
        filename="proposal.docx",
        title=sections[0]["title"],
        initial_comment=comment,
    )


def handle_upload(file_info: dict, channel: str, session_id: str, say, client) -> None:
    """New transcript: save it, index it, re-run the pipeline on ALL the session's transcripts."""
    name = file_info["name"]
    if not name.lower().endswith(".txt"):
        say("Please upload the transcript as a .txt file.")
        return

    text = download_slack_file(file_info)
    say(f"Got `{name}` ({len(text):,} characters). Drafting the proposal, this takes a minute or two…")

    upload_id = db.add_transcript(session_id, name, text)
    ingest.add_transcript(session_id, upload_id, name, text)
    transcript_count = len(db.get_transcripts(session_id))
    if transcript_count > 1:
        say(f"Added to your existing session: the proposal will use all {transcript_count} transcripts.")

    sections = run_pipeline(session_id, notify=say)
    send_docx(client, channel, session_id, sections,
              comment="Here's the draft proposal. Ask me questions about the call, or tell me what to change.")


@app.event("message")
def handle_message(event, say, client):
    # Ignore the bot's own messages (avoids reply loops) and edits/deletes/joins etc.
    if event.get("bot_id"):
        return
    if event.get("subtype") not in (None, "file_share"):
        return

    channel = event["channel"]
    session_id = f"{channel}:{event['user']}"
    try:
        if event.get("files"):
            handle_upload(event["files"][0], channel, session_id, say, client)
        else:
            say("Upload a discovery call transcript (.txt) and I'll draft a proposal from it.")
    except Exception:
        log.exception("Failed to handle message for session %s", session_id)
        say("Sorry, something went wrong while handling that. Please try again.")


@app.event("app_mention")
def handle_mention(event):
    # Mentions in channels also arrive as "message" events, which handle_message covers.
    # This handler only acknowledges the event so Bolt doesn't log it as unhandled.
    pass
