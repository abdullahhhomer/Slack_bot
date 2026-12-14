"""FastAPI entry point.

Run with:  uvicorn main:api --port 8000
(no --reload: the reloader would start a second Slack connection)
"""
import logging
import os
from contextlib import asynccontextmanager

import requests
from dotenv import load_dotenv
from fastapi import FastAPI
from slack_bolt.adapter.socket_mode import SocketModeHandler

from db import init_db
from ingest import ingest_proposals
from slack_app import app as slack_app

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("main")

LLM_BASE_URL = os.environ["LLM_BASE_URL"]


def llm_server_reachable() -> bool:
    """True if the llama.cpp OpenAI-compatible server answers at LLM_BASE_URL."""
    try:
        requests.get(f"{LLM_BASE_URL}/models", timeout=3).raise_for_status()
        return True
    except requests.RequestException:
        return False


@asynccontextmanager
async def lifespan(_: FastAPI):
    if llm_server_reachable():
        log.info("LLM server reachable at %s", LLM_BASE_URL)
    else:
        log.error(
            "LLM server not reachable at %s. Start llama-server first: "
            r"D:\Devdaa\models\start-huihui.ps1",
            LLM_BASE_URL,
        )

    # Create the SQLite tables if they don't exist yet.
    init_db()

    # Load past proposals into Chroma (files already ingested are skipped).
    ingest_proposals()

    # connect() opens the Socket Mode websocket in a background thread and returns,
    # so FastAPI keeps serving. start() would block forever.
    handler = SocketModeHandler(slack_app, os.environ["SLACK_APP_TOKEN"])
    handler.connect()
    log.info("Slack bot connected (Socket Mode)")
    yield
    handler.close()
    log.info("Slack bot disconnected")


api = FastAPI(title="Proposal Bot", lifespan=lifespan)


@api.get("/health")
def health():
    return {"status": "ok", "llm_server": llm_server_reachable()}
