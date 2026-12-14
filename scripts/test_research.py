"""Manual check of the Research agent (needs llama-server running).

Runs Intake first to get a profile, then Research on it.
Run from the project root:  python -m scripts.test_research
"""
import logging
import time
from pathlib import Path

from agents import run_intake, run_research
from ingest import ingest_proposals

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # hide one log line per HTTP request

ingest_proposals()
transcript = Path("data/client_transcript.txt").read_text(encoding="utf-8")
profile = run_intake(transcript)
print(f"Profile: {profile.company_name} / {profile.industry} / {profile.problem}\n")

start = time.time()
digest = run_research(profile)
print(f"\nResearch took {time.time() - start:.1f}s")

print(f"\nSearches the agent chose to run ({len(digest['searches'])}):")
for args in digest["searches"]:
    print(f"  - {args}")

print(f"\nDistinct excerpts retrieved ({len(digest['excerpts'])}):")
for e in digest["excerpts"]:
    print(f"  {e['distance']:.3f}  {e['source']:<28} {e['section_type']:<17} {e['heading']}")

print(f"\nAgent notes:\n{digest['notes']}")

# The tool's fallback, checked directly: no proposal has a "problem" section and no
# proposal is from aerospace, so these filters match nothing and the tool falls back.
from agents import search_proposals  # noqa: E402

for args in [{"query": "manual weekly reporting", "section_type": "problem"},
             {"query": "manual weekly reporting", "industry": "aerospace"}]:
    content = search_proposals.invoke(args)
    print(f"\nTool call {args}:\n  {content.splitlines()[0]}")
