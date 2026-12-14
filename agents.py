"""The agents. Each one has a single job and its own prompt.

All LLM calls go to the local llama.cpp server through its OpenAI-compatible API.
"""
import logging
import os
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openai import LengthFinishReasonError
from pydantic import BaseModel, Field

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
- missing_or_unclear: at most ONE item per field, only for fields that are null, empty or contradictory.
  Do not list small details or repeat a field.
- The consultant (the person running the call) is not a client stakeholder."""


def run_intake(transcript: str) -> ClientProfile:
    """Agent 1: transcript -> structured ClientProfile, with gaps flagged instead of guessed."""
    return structured_call(ClientProfile, INTAKE_PROMPT, f"Transcript:\n\n{transcript}")
