"""Manual check that proposal search works by meaning and that metadata filters apply.

Run from the project root:  python -m scripts.test_search
"""
import logging

from ingest import get_collection, ingest_proposals, search_proposals

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def show(title: str, query: str, **filters) -> None:
    print(f"\n=== {title}\n    query={query!r} filters={filters or 'none'}")
    results = search_proposals(query, **filters)
    if not results:
        print("    (no results)")
    for r in results:
        preview = r["text"].replace("\n", " ")[:90]
        print(f"    {r['distance']:.3f}  {r['source']:<28} {r['section_type']:<17} {preview}")


ingest_proposals()

# Which section types did the keyword map produce? (anything odd shows up here)
metas = get_collection("proposals").get(include=["metadatas"])["metadatas"]
print("\nHeading -> section_type:")
for heading, section_type in sorted({(m["heading"], m["section_type"]) for m in metas}):
    print(f"    {heading:<45} {section_type}")

# 1. Meaning-based: none of these words appear literally in the matching proposals.
show("Meaning, no filter", "stores selling more online than they have in stock")
show("Meaning, no filter", "keeping patient information private and secure")

# 2. Filter by section type: only timelines come back.
show("Filter section_type=timeline", "how long will the project take", section_type="timeline")

# 3. Filter by industry: retail + retail2 both carry industry='retail'.
show("Filter industry=retail", "how much will it cost", industry="retail")

# 4. Both filters combined.
show("Filter industry=retail AND section_type=budget", "project cost", industry="retail", section_type="budget")

# 5. A filter that matches nothing returns nothing (the Research tool will fall back to no filter).
show("Filter with no matches", "project cost", industry="aerospace")
