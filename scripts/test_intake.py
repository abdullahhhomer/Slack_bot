"""Manual check of the Intake agent on the test transcript (needs llama-server running).

Run from the project root:  python -m scripts.test_intake
"""
import logging
import time
from pathlib import Path

from agents import run_intake

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

transcript = Path("data/client_transcript.txt").read_text(encoding="utf-8")

start = time.time()
profile = run_intake(transcript)
print(f"Intake took {time.time() - start:.1f}s\n")

for field, value in profile.model_dump(exclude={"missing_or_unclear"}).items():
    print(f"{field:<14} {value}")

print("\nMissing or unclear:")
for item in profile.missing_or_unclear:
    print(f"  - {item.field}: {item.reason}")
