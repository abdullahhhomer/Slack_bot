"""Run the whole pipeline without Slack and write a DOCX (needs llama-server running).

Uses a separate test session so it doesn't touch real Slack sessions.
Run from the project root:  python -m scripts.test_pipeline
"""
import logging
import time
from pathlib import Path

import db
import ingest
from docx_builder import build_docx
from graph import run_pipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)

SESSION = f"TEST:pipeline-{int(time.time())}"  # fresh session each run

db.init_db()
ingest.ingest_proposals()

# Same steps the Slack upload handler does: save, index for search, run the pipeline.
path = Path("data/client_transcript.txt")
text = path.read_text(encoding="utf-8")
upload_id = db.add_transcript(SESSION, path.name, text)
ingest.add_transcript(SESSION, upload_id, path.name, text)

start = time.time()
sections = run_pipeline(SESSION, notify=lambda message: print(f"[progress] {message}"))
print(f"\nPipeline took {time.time() - start:.0f}s")

output = build_docx(sections, "output/test_pipeline.docx")
print(f"Wrote {output}\n")
for s in sections:
    print(f"=== {s['title']} ({s['key']})\n{s['content']}\n")
