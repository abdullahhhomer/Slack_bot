"""Slack Bolt app and the message handler.

Routing lives here: a file upload runs the proposal pipeline (detected in code, no LLM);
a text message goes to the Router agent, then to Q&A or the Reviser.
"""
import logging
import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from slack_bolt import App

import db
import ingest
from agents import ClientProfile, answer_question, pick_section, revise_section, route_message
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


def handle_text(text: str, channel: str, session_id: str, say, client) -> None:
    """Text message: the Router agent decides whether it's a question, a revision or an approval."""
    if not db.get_transcripts(session_id):
        say("Upload a discovery call transcript (.txt) and I'll draft a proposal from it.")
        return

    intent = route_message(text)
    log.info("Session %s: routed %r as %s", session_id, text, intent)

    if intent == "question":
        say("Checking the transcript…")
        say(answer_question(session_id, text))
        return

    sections = db.get_sections(session_id)
    if intent in ("revision", "approve") and not sections:
        say("There's no draft yet. Upload a transcript first and I'll write one.")
        return

    if intent == "revision":
        key = pick_section(text, sections)
        section = next(s for s in sections if s["key"] == key)
        say(f"Rewriting only *{section['title']}*…")
        profile = ClientProfile.model_validate(db.get_profile(session_id))
        db.update_section(session_id, key, revise_section(session_id, profile, section, text))
        send_docx(client, channel, session_id, db.get_sections(session_id),
                  comment=f"Updated *{section['title']}*. The other sections are unchanged. Anything else?")
    elif intent == "approve":
        send_docx(client, channel, session_id, sections,
                  comment="Great, here's the approved proposal. Upload another transcript any time to update it.")
    else:
        say("I can answer questions about the call (\"what did they say about the deadline?\"), "
            "change a section (\"make the timeline more detailed\"), or take a new transcript upload.")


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
            handle_text(event.get("text", ""), channel, session_id, say, client)
    except Exception:
        log.exception("Failed to handle message for session %s", session_id)
        say("Sorry, something went wrong while handling that. Please try again.")


@app.event("app_mention")
def handle_mention(event):
    # Mentions in channels also arrive as "message" events, which handle_message covers.
    # This handler only acknowledges the event so Bolt doesn't log it as unhandled.
    pass
