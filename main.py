import hashlib
import logging
import time
import uuid
import reprlib
import os
import secrets
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agent_graph import build_graph

load_dotenv()

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger("project4.api")

GRAPH = build_graph()

class QueryBody(BaseModel):
    query: str

security = HTTPBasic()

USERNAME = os.environ["API_USER"].encode()
PASSWORD = os.environ["API_PASSWORD"].encode()

def verify(credentials: HTTPBasicCredentials = Depends(security)) -> str:
    user_ok = secrets.compare_digest(credentials.username.encode(), USERNAME)
    pass_ok = secrets.compare_digest(credentials.password.encode(), PASSWORD)
    if not (user_ok and pass_ok):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": "Basic"},
        )

app = FastAPI(dependencies=[Depends(verify)])

@app.post("/query")
def query(body: QueryBody):
    request_id = str(uuid.uuid4())
    query_hash = hashlib.sha256(body.query.encode("utf-8")).hexdigest()[:12]
    start = time.perf_counter()
    LOGGER.info("request_id=%s query_hash=%s start", request_id, query_hash)
    try:
        result = GRAPH.invoke({"query": body.query})
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        LOGGER.info(
            "request_id=%s done latency_ms=%s evaluation=%s refinements=%s",
            request_id,
            latency_ms,
            result.get("evaluation_result"),
            result.get("refinement_count", 0),
        )
        # r = reprlib.Repr(
        #     maxstring=50, maxlist=10, maxdict=20, maxlevel=6, indent=2
        # )  # Python 3.12+
        return {
            "answer": result.get("answer", ""),
            "evaluation_result": result.get("evaluation_result"),
            "refinement_count": result.get("refinement_count", 0),
            "latency_ms": latency_ms,
            "chunk_ids": [c["id"] for c in result["context"]],
        }
    except Exception as exc:
        LOGGER.exception("request_id=%s failed", request_id)
        raise HTTPException(
            status_code=500, detail=f"Graph invocation failed: {exc}"
        ) from exc


@app.get("/questions")
def questions():
    return {
        "Questions": "What makes a general-purpose model systemic risk",
        "Questions1": "What's the maximum fine for using a banned AI practice?",
        "Questions2": "What's the capital of Austria?",
        "Questions3": "What does US federal law say about AI?",
        "Questions4": "What's the difference between a provider's and a deployer's obligations for high-risk AI?",
    }


@app.get("/health")
def health():
    return {"status": "ok"}
