"""Manual check of the Router, Q&A and Reviser on a draft made by scripts/test_pipeline.py.

Run from the project root:  python -m scripts.test_followup [session_id]
(default: the most recent TEST:pipeline session)
"""
import logging
import sys

import db
from agents import ClientProfile, answer_question, pick_section, revise_section, route_message
from docx_builder import build_docx

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)

if len(sys.argv) > 1:
    SESSION = sys.argv[1]
else:
    with db.connect() as conn:
        row = conn.execute("SELECT session_id FROM sections WHERE session_id LIKE 'TEST:pipeline-%' "
                           "ORDER BY session_id DESC LIMIT 1").fetchone()
    if row is None:
        sys.exit("No test draft found. Run: python -m scripts.test_pipeline")
    SESSION = row["session_id"]
print(f"Session: {SESSION}\n")

# 1. Router
for message in ["What did the client say about their deadline?", "make the timeline section more detailed",
                "The budget is confirmed at $80k", "looks good, approved", "thanks!"]:
    print(f"Router: {message!r:<52} -> {route_message(message)}")

# 2. Q&A, answered only from this session's transcript chunks
question = "What did the client say about their deadline?"
print(f"\nQ: {question}\nA: {answer_question(SESSION, question)}")

# 3. Revision: only the target section changes
request = "make the timeline section more detailed"
before = db.get_sections(SESSION)
key = pick_section(request, before)
section = next(s for s in before if s["key"] == key)
print(f"\nRevision {request!r} -> target section: {key} ({section['title']})")

profile = ClientProfile.model_validate(db.get_profile(SESSION))
db.update_section(SESSION, key, revise_section(SESSION, profile, section, request))
after = db.get_sections(SESSION)

for old, new in zip(before, after):
    print(f"  {old['key']:<22} {'CHANGED' if old['content'] != new['content'] else 'unchanged'}")
print(f"\n--- {key} BEFORE ---\n{section['content']}\n\n--- {key} AFTER ---\n"
      f"{next(s for s in after if s['key'] == key)['content']}")
print(f"\nWrote {build_docx(after, 'output/test_revised.docx')}")
