"""The proposal pipeline as a LangGraph StateGraph: intake -> research -> plan -> write.

Each node is one step with one agent behind it. A node reads what it needs from the shared
state and returns only the keys it adds. Results are saved to SQLite as soon as they exist,
so a failure late in the pipeline doesn't lose the profile.

Progress messages (e.g. to Slack) go through a `notify` function passed in the run config,
which keeps the graph independent of Slack.
"""
import logging
from typing import TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

import db
from agents import ClientProfile, Outline, ResearchDigest, plan_outline, run_intake, run_research, write_sections

log = logging.getLogger(__name__)


class ProposalState(TypedDict, total=False):
    session_id: str
    transcript: str            # all of the session's transcripts combined
    profile: ClientProfile     # set by intake
    research: ResearchDigest   # set by research
    outline: Outline           # set by plan
    sections: list[dict]       # set by write: [{key, title, content}]


def _notify(config: RunnableConfig, text: str) -> None:
    config["configurable"].get("notify", log.info)(text)


def format_missing(profile: ClientProfile) -> str:
    """Human-in-the-loop message: what the consultant should confirm."""
    if not profile.missing_or_unclear:
        return "Nothing missing or unclear in the transcript."
    lines = [f"• *{item.field}*: {item.reason}" for item in profile.missing_or_unclear]
    return ("I'll mark these as [TO CONFIRM] in the draft. Reply with corrections any time:\n"
            + "\n".join(lines))


def intake_node(state: ProposalState, config: RunnableConfig) -> dict:
    _notify(config, "Extracting client info…")
    profile = run_intake(state["transcript"])
    db.save_profile(state["session_id"], profile.model_dump())
    _notify(config, f"Client: *{profile.company_name or 'unknown'}*. {format_missing(profile)}")
    return {"profile": profile}


def research_node(state: ProposalState, config: RunnableConfig) -> dict:
    _notify(config, "Searching past proposals…")
    research = run_research(state["profile"])
    sources = sorted({e["source"] for e in research["excerpts"]})
    _notify(config, f"Found {len(research['excerpts'])} relevant sections in: {', '.join(sources)}")
    return {"research": research}


def plan_node(state: ProposalState, config: RunnableConfig) -> dict:
    _notify(config, "Planning the proposal structure…")
    outline = plan_outline(state["profile"], state["research"])
    _notify(config, "Sections: " + " → ".join(s.title for s in outline.sections))
    return {"outline": outline}


def write_node(state: ProposalState, config: RunnableConfig) -> dict:
    sections = write_sections(
        state["session_id"], state["profile"], state["research"], state["outline"],
        progress=lambda text: _notify(config, text),
    )
    db.replace_sections(state["session_id"], sections)
    return {"sections": sections}


def build_graph():
    graph = StateGraph(ProposalState)
    graph.add_node("intake", intake_node)
    graph.add_node("research", research_node)
    graph.add_node("plan", plan_node)
    graph.add_node("write", write_node)
    graph.add_edge(START, "intake")
    graph.add_edge("intake", "research")
    graph.add_edge("research", "plan")
    graph.add_edge("plan", "write")
    graph.add_edge("write", END)
    return graph.compile()


pipeline = build_graph()


def run_pipeline(session_id: str, notify=log.info) -> list[dict]:
    """Run the full pipeline on all of the session's transcripts and return the new sections."""
    state = pipeline.invoke(
        {"session_id": session_id, "transcript": db.get_combined_transcript(session_id)},
        config={"configurable": {"notify": notify}},
    )
    return state["sections"]
