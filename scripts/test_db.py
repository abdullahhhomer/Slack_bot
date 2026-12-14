"""Manual check of the SQLite state layer. Run it twice to see persistence across runs.

Run from the project root:  python -m scripts.test_db
"""
import db

SESSION = "TEST:db-check"

db.init_db()

# 1. What survived from the previous run? (Empty on the very first run.)
before = db.get_transcripts(SESSION)
print(f"Transcripts already stored for {SESSION}: {len(before)}")
print(f"Profile from last run: {db.get_profile(SESSION)}")

# 2. A new upload is added to the session, not a fresh start.
upload_id = db.add_transcript(SESSION, f"call_{len(before) + 1}.txt", "Client: we need this live by March.")
print(f"\nAdded transcript with upload_id={upload_id}")
print("Combined transcript the pipeline would read:")
print(db.get_combined_transcript(SESSION))

# 3. Profile is upserted (one row per session).
db.save_profile(SESSION, {"company_name": "Test Co", "budget": None, "missing_or_unclear": ["budget: not stated"]})
print(f"\nProfile: {db.get_profile(SESSION)}")

# 4. A new draft replaces all sections; a revision updates exactly one.
db.replace_sections(SESSION, [
    {"key": "cover", "title": "Proposal for Test Co", "content": "Prepared for Test Co"},
    {"key": "timeline", "title": "Timeline", "content": "Short timeline."},
    {"key": "budget", "title": "Budget", "content": "[TO CONFIRM: budget]"},
])
db.update_section(SESSION, "timeline", "Detailed timeline: Month 1 discovery, Month 2 build, Month 3 launch.")
print("\nSections after revising only 'timeline':")
for s in db.get_sections(SESSION):
    print(f"    {s['key']:<10} {s['title']:<22} {s['content']}")

# 5. Revising a section that doesn't exist is an error, not a silent no-op.
try:
    db.update_section(SESSION, "nonexistent", "x")
except KeyError as error:
    print(f"\nExpected error: {error}")
