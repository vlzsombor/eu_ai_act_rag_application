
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
