import logging
import os
import time
from typing import TypedDict

from dotenv import load_dotenv
from openai import OpenAI
from langgraph.graph import END, StateGraph
from lib.grounding import requires_refinement
from lib.retrieval import create_retriever

load_dotenv()

LOGGER = logging.getLogger(__name__)

MAX_REFINEMENT = 2
DEFAULT_MODEL = "openai/gpt-oss-20b"


class AgentState(TypedDict, total=False):
    query: str
    route: str
    context: list[dict]
    answer: str
    evaluation_result: str
    refinement_count: int


RETRIEVE = create_retriever()


OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL)
OPENROUTER_CLIENT = (
    OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_KEY)
    if OPENROUTER_KEY
    else None
)


def format_context(context: list[dict]) -> str:
    return "\n\n".join(
        f"[chunk_id: {c.get('id')}]\n{c.get('content', '')}" for c in context
    )


def call_llm_with_retry(
    system_prompt: str, user_content: str, max_retries: int = 3
) -> str:
    if OPENROUTER_CLIENT is None:
        return "I cannot answer based on the provided context."

    for attempt in range(max_retries):
        try:
            response = OPENROUTER_CLIENT.chat.completions.create(
                model=OPENROUTER_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                temperature=0,
                max_tokens=2048,
            )
            return response.choices[0].message.content or ""
        except Exception:
            if attempt == max_retries - 1:
                return "The answer service is temporarily unavailable. Please try again later."
            time.sleep(2**attempt)

    return "The answer service is temporarily unavailable. Please try again later."


def query_analysis_node(state: AgentState) -> dict:
    query = (state.get("query") or "").strip()
    route = "retrieve" if ("?" in query or len(query.split()) > 3) else "end"
    return {"route": route, "refinement_count": 0}


def retrieve_node(state: AgentState) -> dict:
    query = state.get("query", "")
    count = state.get("refinement_count", 0)
    context = RETRIEVE(query, k=5 + count * 5)
    return {"context": context, "refinement_count": count + 1}


def generate_node(state: AgentState) -> dict:
    context = state.get("context", [])
    query = state.get("query", "")
    if not context:
        return {"answer": "I cannot answer based on the provided context."}

    system_prompt = (
        "Answer using ONLY the provided context. "
        "If the context is insufficient, say you cannot answer from context."
    )
    user_content = f"Context:\n{format_context(context)}\n\nQuestion: {query}"
    return {"answer": call_llm_with_retry(system_prompt, user_content)}


def evaluate_node(state: AgentState) -> dict:
    answer = state.get("answer", "")
    context = state.get("context", [])
    if requires_refinement(answer, context):
        return {"evaluation_result": "refine"}
    return {"evaluation_result": "accept"}


def route_after_analysis(state: AgentState) -> str:
    return "retrieve" if state.get("route") == "retrieve" else "end"


def route_after_evaluate(state: AgentState) -> str:
    if state.get("evaluation_result") == "accept":
        return "end"
    if state.get("refinement_count", 0) >= MAX_REFINEMENT:
        return "end"
    return "retrieve"


def build_graph():
    builder = StateGraph(AgentState)
    builder.add_node("query_analysis", query_analysis_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)
    builder.add_node("evaluate", evaluate_node)
    builder.set_entry_point("query_analysis")
    builder.add_conditional_edges(
        "query_analysis",
        route_after_analysis,
        {"retrieve": "retrieve", "end": END},
    )
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", "evaluate")
    builder.add_conditional_edges(
        "evaluate",
        route_after_evaluate,
        {"retrieve": "retrieve", "end": END},
    )
    return builder.compile()
