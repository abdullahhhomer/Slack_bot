"""The agents. Each one has a single job and its own prompt.

All LLM calls go to the local llama.cpp server through its OpenAI-compatible API.
"""
import logging
import os
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from openai import LengthFinishReasonError
from pydantic import BaseModel, Field, create_model, field_validator

import ingest

load_dotenv()
log = logging.getLogger(__name__)

llm = ChatOpenAI(
    base_url=os.environ["LLM_BASE_URL"],
    api_key="not-needed",  # llama-server doesn't check it, but the client requires one
    model=os.environ["LLM_MODEL"],
    timeout=300,
    temperature=0,  # extraction and classification should be deterministic
    # Safety net: a small model at temperature 0 can fall into a repetition loop and the
    # server has no output limit of its own, so cap every reply.
    max_tokens=2048,
    max_retries=0,  # don't silently re-send a 5-minute request; structured_call has its own retry
)


def structured_call(schema: type[BaseModel], system: str, user: str) -> BaseModel:
    """Ask the LLM for JSON matching `schema` and return it as a validated Pydantic object.

    method="json_schema" makes llama-server constrain generation to the schema, so the JSON
    is almost always valid. If parsing or Pydantic validation still fails, the error is sent
    back to the model and it gets exactly one retry.
    """
    model = llm.with_structured_output(schema, method="json_schema", include_raw=True)
    messages = [SystemMessage(system), HumanMessage(user)]

    error = None
    for attempt in range(2):
        if error:
            log.warning("Invalid %s output, retrying once: %s", schema.__name__, error)
            messages.append(HumanMessage(f"Your previous reply was invalid: {error}\n"
                                         "Reply again, concisely, with JSON that matches the schema exactly."))
        try:
            result = model.invoke(messages)
        except LengthFinishReasonError:
            error = "it was cut off because it was too long"
            continue
        if result["parsing_error"] is None:
            return result["parsed"]
        error = result["parsing_error"]

    raise ValueError(f"LLM returned invalid {schema.__name__} twice: {error}")


# --- Agent 1: Intake -----------------------------------------------------------------

ProfileField = Literal["company_name", "industry", "problem", "goals", "budget", "timeline", "stakeholders"]


class MissingInfo(BaseModel):
    field: ProfileField
    reason: str = Field(description="Why it is missing, vague or contradictory, quoting the transcript where useful")


class ClientProfile(BaseModel):
    company_name: str | None = Field(description="The client's company name")
    industry: str | None = Field(description="The client's industry, in one or two words")
    problem: str | None = Field(description="The core business problem, in 1-3 sentences")
    # max_length becomes "maxItems" in the JSON schema, which llama-server enforces while
    # generating, so a list can never grow forever.
    goals: list[str] = Field(description="What success looks like for the client", max_length=8)
    budget: str | None = Field(description="Budget as stated. If people give different numbers, include all of them "
                                           "with who said each, e.g. 'CFO: $30k; IT lead: up to $45k'")
    timeline: str | None = Field(description="Deadline as stated. If people give different dates, include all of them "
                                             "with who said each, e.g. 'COO: June; PM: August is more realistic'")
    stakeholders: list[str] = Field(description="Client-side people as 'Name (Role)'", max_length=10)
    missing_or_unclear: list[MissingInfo] = Field(
        description="Fields above that are null, empty, vague or contradictory. At most one item per field.",
        max_length=7,
    )


INTAKE_PROMPT = """You extract facts about a client from a discovery call transcript.

Rules:
- Use only what the transcript explicitly says. Never guess or fill gaps.
- If something is not stated, use null (or an empty list).
- If people disagree, do not pick one answer: record every statement in that field with who said it.
- Resolve relative dates ("this year", "next year") using the date at the top of the transcript.
- There may be several calls, in date order. A later call updates or replaces what was said earlier:
  use the latest information, and do not flag a disagreement that a later call has resolved.
- missing_or_unclear: at most ONE item per field, only for fields that are null, empty or contradictory.
  Do not list small details or repeat a field.
- The consultant (the person running the call) is not a client stakeholder."""


def run_intake(transcript: str) -> ClientProfile:
    """Agent 1: transcript -> structured ClientProfile, with gaps flagged instead of guessed."""
    return structured_call(ClientProfile, INTAKE_PROMPT, f"Transcript:\n\n{transcript}")


# --- Agent 2: Research --------------------------------------------------------------

RESEARCH_MAX_ITERATIONS = 5
RESULTS_PER_SEARCH = 3

SectionType = Literal[tuple(ingest.SECTION_TYPES)]


@tool(parse_docstring=True, response_format="content_and_artifact")
def search_proposals(query: str, industry: str | None = None,
                     section_type: SectionType | None = None) -> tuple[str, list[dict]]:
    """Semantic search over sections of past proposals written for other clients.

    Args:
        query: What to look for, in plain words, e.g. "syncing stock levels across warehouses".
        industry: Only search proposals from this industry. Must be one of the known industries.
        section_type: Only search this kind of section.
    """
    results = ingest.search_proposals(query, industry, section_type, k=RESULTS_PER_SEARCH)
    note = ""
    if not results and (industry or section_type):
        # A filter that matches nothing is not useful to the agent: fall back to no filter.
        results = ingest.search_proposals(query, k=RESULTS_PER_SEARCH)
        note = (f"No results for industry={industry}, section_type={section_type}. "
                "Showing unfiltered results instead.\n\n")
        log.info("Filter industry=%s section_type=%s matched nothing; fell back to no filter",
                 industry, section_type)
    content = note + "\n\n".join(f"[{r['source']} | {r['section_type']}]\n{r['text']}" for r in results)
    # content goes to the LLM; the raw results (artifact) go to our code for the digest.
    return content, results


class ResearchDigest(TypedDict):
    searches: list[dict]   # the arguments of every search the agent ran
    excerpts: list[dict]   # every distinct section retrieved, with source and metadata
    notes: str             # the agent's summary of what is relevant and why


RESEARCH_PROMPT = """You research past proposals to help a consultant write a new proposal for a client.

Use the search_proposals tool 4 to 6 times:
- the client's core problem, in your own words, without filters
- the same problem filtered by the client's industry, if it matches a known industry
- one search each with section_type "solution", "timeline" and "budget", to find example sections

Known industries: {industries}. Only use one of these as the industry filter.

When you have enough, stop calling the tool and reply with 3-5 short bullet points:
which past proposals (file names) are most relevant to this client and why."""


def run_research(profile: ClientProfile) -> ResearchDigest:
    """Agent 2: decide what to search for, run the searches via tool calls, return a digest.

    The tool loop is written out explicitly: the model either asks for tool calls (we run
    them and send back the results) or answers in plain text (it is done).
    """
    system = RESEARCH_PROMPT.format(industries=", ".join(ingest.list_industries()))
    messages = [
        SystemMessage(system),
        HumanMessage(f"Client profile:\n{profile.model_dump_json(indent=2, exclude={'missing_or_unclear'})}"),
    ]
    model_with_tools = llm.bind_tools([search_proposals])

    searches: list[dict] = []
    excerpts: dict[str, dict] = {}  # keyed by chunk id, so a section found twice is kept once
    for _ in range(RESEARCH_MAX_ITERATIONS):
        reply = model_with_tools.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            break  # plain-text answer: the agent has finished searching
        for call in reply.tool_calls:
            tool_message = search_proposals.invoke(call)  # runs the search, returns a ToolMessage
            messages.append(tool_message)
            searches.append(call["args"])
            for result in tool_message.artifact:
                excerpts[result["id"]] = result
            log.info("Research search %d: %s -> %d results", len(searches), call["args"], len(tool_message.artifact))
    else:
        # Still calling tools after the last iteration: ask for the summary without tools.
        reply = llm.invoke(messages + [HumanMessage("Stop searching now and write your bullet-point summary.")])

    return {"searches": searches, "excerpts": list(excerpts.values()), "notes": reply.content}


# --- Agent 3: Writer --------------------------------------------------------------------

# Topics a section can cover. Except for "cover", they match the section_type labels of the
# past-proposal chunks, so each section can be given only the examples for its own topics.
Topic = Literal["cover", "executive_summary", "problem", "solution", "timeline", "budget", "next_steps", "other"]
REQUIRED_TOPICS = {"cover", "executive_summary", "solution", "timeline", "budget", "next_steps"}


class OutlineSection(BaseModel):
    key: str = Field(pattern=r"^[a-z][a-z0-9_]*$", description="Short unique snake_case id, e.g. 'timeline'")
    title: str = Field(description="Section heading as it will appear in the document")
    purpose: str = Field(description="What this section must say for this client, in one sentence")
    topics: list[Topic] = Field(min_length=1, max_length=3, description="Which topics this section covers")


class Outline(BaseModel):
    sections: list[OutlineSection] = Field(min_length=6, max_length=10)

    @field_validator("sections")
    @classmethod
    def check_structure(cls, sections: list[OutlineSection]) -> list[OutlineSection]:
        """The model chooses the structure; code only checks the hard requirements.
        A failure here goes back to the model as an error message (structured_call retry)."""
        keys = [s.key for s in sections]
        if len(keys) != len(set(keys)):
            raise ValueError(f"section keys must be unique, got {keys}")
        if "cover" not in sections[0].topics:
            raise ValueError("the first section must be the cover")
        covered = {topic for s in sections for topic in s.topics}
        if missing := REQUIRED_TOPICS - covered:
            raise ValueError(f"no section covers these required topics: {sorted(missing)}")
        return sections


# We say which topics must be covered, not which sections to write or in what order.
PLAN_PROMPT = """You plan the structure of a business proposal for a consultant's client.

The proposal must cover these topics: cover, executive_summary, solution, timeline,
budget (a budget range), next_steps.
You decide the sections: their titles, their order, whether topics are combined in one section or
split, and any extra sections this client needs (for example risks, integrations or assumptions).
Base this on what matters to this client.
A reader must be able to find each required topic from the headings alone, so a section's title
must name its topic in plain words (it can add more, e.g. "Timeline: Live Before Atlanta").

The first section is the cover: its title is the proposal's title, and it only holds who the
proposal is for, who prepared it and the date.
For each section give a short snake_case key, a title, one sentence on what it must say for this
client, and the topics it covers."""

WRITE_PROMPT = """You write one section of a business proposal for a consultant's client.

Rules:
- Facts about the client come only from the CLIENT PROFILE and WHAT THE CLIENT SAID.
- The EXAMPLES are from proposals for other companies. Use them only to see how such a section is
  usually written and what is typical (e.g. "similar projects take 4-6 months"). Never copy their
  company names, numbers, systems or details: they are not true for this client.
- If this section depends on one of the OPEN QUESTIONS, do not settle it yourself: state what was said
  and add a marker like [TO CONFIRM: final budget ceiling with the board]. Do the same for anything
  else that is missing.
- Write only about this section's purpose. Other sections in the outline cover the other topics.
- Write the section itself, addressed to the client. Never describe it ("This section ...").
- Plain text only. Separate paragraphs with a blank line. Start bullet points with "- ".
  No markdown headings, no bold, and do not repeat the section title.
- Be specific and concise: about 80 to 250 words."""

WRITER_TEMPERATURE = 0.3  # a little variety reads more naturally than temperature 0
TRANSCRIPT_CHUNKS_PER_SECTION = 3
EXAMPLES_PER_SECTION = 3
# Content rules for some topics. They say what a section must contain, not what the proposal's
# structure is: the planner still decides titles, order and how topics are combined.
TOPIC_INSTRUCTIONS = {
    "cover": ("This is the cover page. Write only short lines: who the proposal is for, who prepared it, "
              "the date (use [TO CONFIRM: date] if unknown) and a one-sentence subtitle. At most 50 words."),
    "budget": ("Give the budget as a range (low to high, e.g. \"$60,000 - $75,000\"), not a single figure, "
               "and say what drives the low and the high end."),
    "next_steps": ("Next steps are a short list of concrete actions for the coming weeks and who does each, "
                   "not a project timeline."),
}


def plan_outline(profile: ClientProfile, research: ResearchDigest) -> Outline:
    """Writer stage 1: the model decides the proposal's structure."""
    past_headings = sorted({e["heading"] for e in research["excerpts"]})
    user = (f"Client profile:\n{profile.model_dump_json(indent=2)}\n\n"
            f"Research notes on similar past proposals:\n{research['notes']}\n\n"
            f"Section headings seen in those proposals (for reference only): {', '.join(past_headings)}")
    return structured_call(Outline, PLAN_PROMPT, user)


def _strip_repeated_title(content: str, title: str) -> str:
    """Drop a first line that just repeats the section title (the model often does this)."""
    lines = content.strip().splitlines()
    if lines and lines[0].strip("#* ").lower() == title.strip().lower():
        lines = lines[1:]
    return "\n".join(lines).strip()


def write_section(session_id: str, profile: ClientProfile, research: ResearchDigest,
                  outline: Outline, section: OutlineSection) -> str:
    """Write one section of the proposal.

    Two retrievals feed each section:
    - the client's own words: transcript chunks of this session, searched by the section's purpose
    - examples: only the research excerpts whose section_type matches this section's topics,
      so the timeline section sees past timelines and nothing else
    """
    transcript_hits = ingest.search_transcript(
        session_id, f"{section.title}: {section.purpose}", k=TRANSCRIPT_CHUNKS_PER_SECTION)
    examples = [e for e in research["excerpts"] if e["section_type"] in section.topics][:EXAMPLES_PER_SECTION]
    outline_text = "\n".join(f"- {s.title}: {s.purpose}" for s in outline.sections)
    open_questions = "\n".join(f"- {m.field}: {m.reason}" for m in profile.missing_or_unclear) or "(none)"
    topic_rules = "".join(f"\n\n{TOPIC_INSTRUCTIONS[t]}" for t in section.topics if t in TOPIC_INSTRUCTIONS)

    user = (f"CLIENT PROFILE:\n{profile.model_dump_json(indent=2, exclude={'missing_or_unclear'})}\n\n"
            f"OPEN QUESTIONS (missing or unclear, not yet confirmed by the client):\n{open_questions}\n\n"
            f"WHAT THE CLIENT SAID (transcript excerpts):\n"
            + "\n\n---\n\n".join(hit["text"] for hit in transcript_hits) + "\n\n"
            f"PROPOSAL OUTLINE:\n{outline_text}\n\n"
            f"EXAMPLES FROM OTHER COMPANIES' PROPOSALS (style only, do not copy facts):\n"
            + ("\n\n".join(f"[{e['heading']}]\n{e['text']}" for e in examples) or "(none)") + "\n\n"
            f'Now write the section "{section.title}". Its purpose: {section.purpose}'
            + topic_rules)
    reply = llm.bind(temperature=WRITER_TEMPERATURE).invoke([SystemMessage(WRITE_PROMPT), HumanMessage(user)])
    return _strip_repeated_title(reply.content, section.title)


def write_sections(session_id: str, profile: ClientProfile, research: ResearchDigest,
                   outline: Outline, progress=lambda text: None) -> list[dict]:
    """Writer stage 2: one plain-text LLM call per section. Returns [{key, title, content}]."""
    sections = []
    for i, section in enumerate(outline.sections, 1):
        progress(f"Writing section {i}/{len(outline.sections)}: {section.title}…")
        content = write_section(session_id, profile, research, outline, section)
        sections.append({"key": section.key, "title": section.title, "content": content})
    return sections


# --- Agent 4: Router ---------------------------------------------------------------------

class Route(BaseModel):
    intent: Literal["question", "revision", "approve", "other"]


ROUTER_PROMPT = """Classify a consultant's message about a proposal draft for their client.

- question: asks for information and does not ask for any change, even when it mentions a topic
  that is also a proposal section ("what's the budget?", "what did they say about the deadline?",
  "who are the stakeholders?")
- revision: asks to change, add or remove something in the proposal, even when phrased as a
  question, or gives a correction or new information ("make the timeline more detailed",
  "can you shorten the budget section?", "the budget is confirmed at $80k")
- approve: says the draft is good or final ("looks good", "approved, thanks")
- other: greetings, thanks or anything else"""


def route_message(text: str) -> str:
    """Agent 4: decide which agent handles a text message. (File uploads are routed in code.)"""
    return structured_call(Route, ROUTER_PROMPT, f"Message: {text}").intent


# --- Agent 5: Q&A and Reviser ----------------------------------------------------------------

QA_CHUNKS = 3


class SearchQuery(BaseModel):
    query: str = Field(description="3 to 8 words naming the topic to look for, plus closely related words")


QUERY_PROMPT = """Turn a consultant's question about a client call into a short search query for the
call transcript. Name the topic and add closely related words the client might have used.
Example: "what did they say about cost?" -> "budget cost price money board approval"."""

QA_PROMPT = """You answer a consultant's question about a client discovery call.

Use only the transcript excerpts given. Say who said what. If the excerpts do not answer the
question, say that the transcript doesn't cover it. Do not guess. Be brief: 2 to 5 sentences."""

# Added only when the excerpts come from more than one call; with a single call it made the model
# talk about "the most recent call" and treat later lines of the same call as corrections.
QA_SEVERAL_CALLS = """The excerpts come from several calls, in the order the calls happened. If a later call
changes something said earlier, the later call is the current answer: give it and mention the change."""


def answer_question(session_id: str, question: str) -> str:
    """Q&A: RAG over this session's transcript chunks only (metadata filter on session_id).

    The question is first rewritten into a topical search query. Embedding the raw question
    works badly: its filler words ("what did the client say about...") match every chunk of a
    client call equally, and in testing pushed the chunk about the deadline down to 4th place.
    """
    query = structured_call(SearchQuery, QUERY_PROMPT, f"Question: {question}").query
    hits = ingest.search_transcript(session_id, query, k=QA_CHUNKS)
    log.info("Q&A search query %r -> %d chunks", query, len(hits))
    # Search returns chunks by relevance; put them in call order so later calls read as updates.
    hits.sort(key=lambda hit: hit["upload_id"])
    excerpts = "\n\n---\n\n".join(f"[{hit['filename']}]\n{hit['text']}" for hit in hits)
    several_calls = len({hit["upload_id"] for hit in hits}) > 1
    system = f"{QA_PROMPT}\n\n{QA_SEVERAL_CALLS}" if several_calls else QA_PROMPT
    reply = llm.invoke([SystemMessage(system),
                        HumanMessage(f"TRANSCRIPT EXCERPTS:\n{excerpts}\n\nQUESTION: {question}")])
    return reply.content.strip()


PICK_SECTION_PROMPT = """A consultant asked for a change to a proposal. Pick the ONE section the change
is about. If the request is a correction (e.g. a new budget figure), pick the section where that
information mainly belongs."""


def pick_section(request: str, sections: list[dict]) -> str:
    """Return the key of the one section to revise.

    The schema is built at runtime so `key` can only be one of the existing section keys:
    llama-server's grammar makes any other value impossible.
    """
    keys = tuple(s["key"] for s in sections)
    SectionChoice = create_model("SectionChoice", key=(Literal[keys], ...))
    listing = "\n".join(f"- {s['key']}: {s['title']}" for s in sections)
    return structured_call(SectionChoice, PICK_SECTION_PROMPT,
                           f"SECTIONS:\n{listing}\n\nREQUEST: {request}").key


REVISE_PROMPT = """You revise one section of a business proposal as the consultant asks.

Rules:
- Do what the request asks. Keep the rest of the section's content unless the request says otherwise.
- The consultant's request may contain corrections or new information: treat them as confirmed facts
  and remove any [TO CONFIRM: ...] marker they resolve.
- Other facts come only from the CLIENT PROFILE and WHAT THE CLIENT SAID. Do not invent anything;
  write [TO CONFIRM: ...] for anything missing.
- Plain text only. Separate paragraphs with a blank line. Start bullet points with "- ".
  No markdown headings, no bold, do not repeat the section title, never write "This section".
- At most about 400 words."""


def revise_section(session_id: str, profile: ClientProfile, section: dict, request: str) -> str:
    """Reviser: rewrite one existing section following the consultant's request."""
    hits = ingest.search_transcript(session_id, f"{section['title']}: {request}", k=TRANSCRIPT_CHUNKS_PER_SECTION)
    user = (f"CLIENT PROFILE:\n{profile.model_dump_json(indent=2)}\n\n"
            f"WHAT THE CLIENT SAID (transcript excerpts):\n"
            + "\n\n---\n\n".join(hit["text"] for hit in hits) + "\n\n"
            f"CURRENT SECTION \"{section['title']}\":\n{section['content']}\n\n"
            f"CONSULTANT'S REQUEST: {request}\n\n"
            "Write the full revised section.")
    reply = llm.bind(temperature=WRITER_TEMPERATURE).invoke([SystemMessage(REVISE_PROMPT), HumanMessage(user)])
    return _strip_repeated_title(reply.content, section["title"])
