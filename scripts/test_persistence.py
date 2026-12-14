"""Show what is stored per session, and optionally test merging a second transcript.

Every run is a fresh Python process, so anything printed here was read back from
state.db and chroma/ on disk, i.e. it survives a restart.

Run from the project root:
  python -m scripts.test_persistence           # list sessions and their stored state
  python -m scripts.test_persistence --merge   # add the follow-up call to the latest test session
"""
import logging
import sys
from pathlib import Path

import db
import ingest
from graph import run_pipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)


def show(session_id: str) -> None:
    transcripts = db.get_transcripts(session_id)
    profile = db.get_profile(session_id) or {}
    sections = db.get_sections(session_id)
    chunks = ingest.get_collection("transcripts").get(where={"session_id": session_id})["ids"]
    print(f"\n=== {session_id}")
    print(f"  transcripts : {[t['filename'] for t in transcripts]}")
    print(f"  chroma      : {len(chunks)} transcript chunks")
    print(f"  budget      : {profile.get('budget')}")
    print(f"  timeline    : {profile.get('timeline')}")
    # Real profiles store {field, reason} items; the fake one from scripts/test_db.py stores strings.
    unclear = [m["field"] if isinstance(m, dict) else m for m in profile.get("missing_or_unclear", [])]
    print(f"  unclear     : {unclear}")
    print(f"  sections    : {[s['title'] for s in sections]}")


with db.connect() as conn:
    sessions = [row["session_id"] for row in conn.execute("SELECT DISTINCT session_id FROM transcripts ORDER BY id")]

if "--merge" not in sys.argv:
    for session_id in sessions:
        show(session_id)
    sys.exit()

test_sessions = [s for s in sessions if s.startswith("TEST:pipeline-")]
if not test_sessions:
    sys.exit("No test session found. Run: python -m scripts.test_pipeline")
session_id = test_sessions[-1]
print("BEFORE the second upload:")
show(session_id)

# Exactly what the Slack upload handler does with a new file in an existing session.
path = Path("data/client_followup_transcript.txt")
text = path.read_text(encoding="utf-8")
upload_id = db.add_transcript(session_id, path.name, text)
ingest.add_transcript(session_id, upload_id, path.name, text)
sections = run_pipeline(session_id, notify=lambda message: print(f"[progress] {message}"))

print("\nAFTER the second upload (pipeline re-run on both transcripts combined):")
show(session_id)
for s in sections:
    if any(word in s["key"] for word in ("budget", "timeline", "investment", "rollout")):
        print(f"\n--- {s['title']}\n{s['content']}")
