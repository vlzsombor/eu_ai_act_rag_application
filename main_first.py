from typing import Any, TypedDict, Literal
from grounded_answer import GroundedAnswer
from langgraph.graph import StateGraph, END, START
from lib.retrieval import create_retriever
from pydantic_ai import Agent, RunContext, ModelRetry
from pydantic_ai import PromptedOutput  # or NativeOutput


class AgentState(TypedDict, total=False):
    query: str
    context: list
    answer: str
    rewritten_query: str
    evaluation_result: str
    route: str
    chunk_ids: list[str]
    cited_ids: list[str]
    refinement_count: int


def answer_node(state: AgentState) -> dict:
    return {"answer": f"echo: {state['query']}"}


def rewrite_node(state: AgentState) -> dict:
    return {"rewritten_query": state["query"].lower().strip("?")}


def query_analysis_node(state: AgentState) -> dict:
    q = state.get("query", "").strip()
    route = "retrieve" if "?" in q or len(q.split()) > 3 else "end"
    return {"route": route}


def route_after_analysis(state: AgentState) -> Literal["retrieve", "end"]:
    return "retrieve" if state.get("route") == "retrieve" else "end"


def retrieve_stub(state: AgentState) -> dict:
    query: str = state.get("query", "")
    count = state.get("refinement_count", 0)
    k = 5 + count * 5
    retrieve = create_retriever()
    res = retrieve(query, k)
    a = {
        "context": [r["content"] for r in res],
        "chunk_ids": [r["id"] for r in res],
        "refinement_count": count + 1,
    }
    return a


SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the provided context.
Use only information from the context. If the context does not contain the answer, say so. Do not use external knowledge.
Cite each claim by listing the chunk IDs in source_ids
Maximum 10 words.
"""

USER_TEMPLATE = """Context:
{context}

Question: {question}"""


def build_user_message(context: str, question: str) -> str:
    return USER_TEMPLATE.format(context=context, question=question)


agent = Agent(
    "openrouter:openai/gpt-oss-20b",
    system_prompt=SYSTEM_PROMPT,
    output_type=PromptedOutput(GroundedAnswer),
    deps_type=list[str],  # allowed chunk IDs
)


@agent.output_validator
def check_source_ids(ctx: RunContext[list[str]], out: GroundedAnswer) -> GroundedAnswer:
    unknown = set(out.source_ids) - set(ctx.deps)
    if unknown:
        raise ModelRetry(
            f"Unknown chunk IDs {sorted(unknown)}. Cite only IDs from the context."
        )
    return out


agent = Agent(
    "openrouter:openai/gpt-oss-20b",
    system_prompt=SYSTEM_PROMPT,
    output_type=PromptedOutput(GroundedAnswer),
    deps_type=list[str],  # allowed chunk IDs
)


def retrieve_to_string(results: list[dict[str, Any]]):
    j: list[str] = [f"[{r['id']}]\n{r['content']}\n" for r in results]

    return "\n\n".join(j)


def generate_stub(state: AgentState) -> dict:
    context = state.get("context", "")
    query = state.get("query", "")

    if not context:
        return {"answer": "I don't have enough context to answer this question."}
    chunks_str = "\n\n".join(context)
    user_msg = build_user_message(chunks_str, query)
    result = agent.run_sync(user_msg)
    # print(result.output.answer)  # already a validated GroundedAnswer

    return {"answer": result.output.answer, "cited_ids": result.output.source_ids}


def evaluate_node(state: AgentState) -> dict:
    return {}


def route_after_evaluate(state: AgentState) -> str:
    answer = state.get("answer", "")
    context = state.get("context", "")

    if True:
        return "refine"
    return "accept"


def test_node(state: AgentState) -> dict:
    print("test_node")
    return {}


def main():
    builder = StateGraph(AgentState)
    builder.add_node("query_analysis", query_analysis_node)
    builder.add_node("retrieve", retrieve_stub)
    builder.add_node("generate", generate_stub)
    builder.add_node("evaluate", evaluate_node)
    builder.add_node("test", test_node)
    # builder.add_node("query_analysis", query_analysis_node)

    builder.add_edge(START, "query_analysis")
    builder.add_conditional_edges(
        "query_analysis", route_after_analysis, {"retrieve": "retrieve", "end": END}
    )
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", "evaluate")

    builder.add_conditional_edges(
        "evaluate", route_after_evaluate, {"accept": END, "refine": "test"}
    )
    builder.add_edge("test", END)

    graph = builder.compile()
    result = graph.invoke(
        {"query": "What is a high-risk AI system under the EU AI Act?"}
    )
    print(result["cited_ids"])
    print(result["answer"])


if __name__ == "__main__":
    main()
