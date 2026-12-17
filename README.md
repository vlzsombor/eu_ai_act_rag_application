
This is my first RAG application. I followed the [Building an Agentic RAG Application](https://www.manning.com/liveprojectseries/building-an-agentic-rag-application) Manning live project.

This project is a question-answering API over the EU AI Act. A user asks a question, the app retrieves the relevant passages from the regulation's text, and an LLM answers from those passages. An agent workflow then checks that the answer is supported by the retrieved context and retries if it isn't.

## Technologies

* **Python 3.13** with **uv** for dependency management (`pyproject.toml`, `uv.lock`)
* **FastAPI** + **Uvicorn** for the HTTP API, with HTTP Basic auth
* **LangGraph** for the agent workflow (retrieve → answer → grounding check → refine loop)
* **LangChain** core and **LangSmith** (pulled in through LangChain/LangGraph)
* **Qdrant** vector database (`qdrant-client`, with FastEmbed extras)
* **PydanticAI** for typed, validated LLM output (`GroundedAnswer`)
* **Pydantic** v2 for request/response models and validation
* **OpenAI Python SDK** pointed at **OpenRouter** for embeddings and chat completions
* **Render** for deployment (`render.yaml`)

## Building blocks

* **Qdrant vector database**: stores the EU AI Act chunks with a dense vector (embeddings) and a sparse vector per chunk (`lib/retrieval.py`).
* **Hybrid retrieval**: dense and sparse search run as prefetches and are merged with Reciprocal Rank Fusion (RRF).
* **Embedding wrapper**: `lib/embedded_sentence_transformer.py` calls the OpenRouter embeddings API with `all-MiniLM-L6-v2`, and normalizes the vectors.
* **Chunk data**: `eu_ai_act_chunks.json` holds the pre-chunked regulation text, with chunk IDs.
* **Local fallback retrieval**: if Qdrant hybrid search fails, retrieval falls back to a local path and logs the error.
* **Agent graph**: `agent_graph.py` builds a LangGraph `StateGraph` that answers the question, checks the answer against the retrieved context, and retries when refinement is needed.
* **Grounding check**: `lib/grounding.py` (`requires_refinement`) verifies that the answer relies on the retrieved context.
* **Grounded answer schema**: `grounded_answer.py` defines a PydanticAI agent and output model with validators, so answers come back structured and checked.
* **LLM**: `openai/gpt-oss-20b` through OpenRouter (overridable with `OPENROUTER_MODEL`).
* **API**: `main.py` exposes the agent behind FastAPI, with Basic auth and a request body model (`QueryBody`).
* **Configuration**: secrets such as `OPENROUTER_API_KEY` are loaded from the environment or `.env` via `python-dotenv`.
* **Notebook**: `milestone6_full_solution.ipynb` contains the full solution from the live project.
