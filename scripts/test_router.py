"""Router accuracy check on tricky messages (needs llama-server running).

Includes the two messages that were misrouted in the first Slack test ("whats the budget?")
and changes phrased as questions ("can you shorten the budget section?").
Run from the project root:  python -m scripts.test_router
"""
import logging

from agents import route_message

logging.getLogger("httpx").setLevel(logging.WARNING)

CASES = [
    ("What's the budget now?", "question"),
    ("whats the budget?", "question"),
    ("What did the client say about their deadline?", "question"),
    ("how long is the timeline?", "question"),
    ("Which integrations do they need?", "question"),
    ("what is the go-live date in the proposal?", "question"),
    ("make the timeline section more detailed", "revision"),
    ("can you shorten the budget section?", "revision"),
    ("The budget is confirmed at $80k", "revision"),
    ("add a risks paragraph to the solution", "revision"),
    ("could you make next steps a short list?", "revision"),
    ("the go-live is end of October", "revision"),
    ("looks good, approved", "approve"),
    ("ship it", "approve"),
    ("thanks!", "other"),
    ("hi", "other"),
]

correct = 0
for message, expected in CASES:
    got = route_message(message)
    correct += got == expected
    print(f"{'OK ' if got == expected else 'BAD'} {message!r:<50} -> {got} (expected {expected})")
print(f"\n{correct}/{len(CASES)} correct")
