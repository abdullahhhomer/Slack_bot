"""Slack Bolt app and the message handler.

Step 1: echo text messages, and for an uploaded file reply with its name and size.
"""
import logging
import os

import requests
from dotenv import load_dotenv
from slack_bolt import App

load_dotenv()
log = logging.getLogger(__name__)

SLACK_BOT_TOKEN = os.environ["SLACK_BOT_TOKEN"]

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


@app.event("message")
def handle_message(event, say):
    # Ignore the bot's own messages (avoids reply loops) and edits/deletes/joins etc.
    if event.get("bot_id"):
        return
    if event.get("subtype") not in (None, "file_share"):
        return

    session_id = f"{event['channel']}:{event['user']}"
    try:
        files = event.get("files")
        if files:
            file_info = files[0]
            text = download_slack_file(file_info)
            say(f"Got `{file_info['name']}`: {len(text):,} characters.")
        else:
            say(f"You said: {event.get('text', '')}")
    except Exception:
        log.exception("Failed to handle message for session %s", session_id)
        say("Sorry, something went wrong while handling that. Please try again.")


@app.event("app_mention")
def handle_mention(event):
    # Mentions in channels also arrive as "message" events, which handle_message covers.
    # This handler only acknowledges the event so Bolt doesn't log it as unhandled.
    pass
