"""FastAPI service.

Run: uv run uvicorn ragbench.api:app --port 8000
Auth: send `X-API-Key: <key>`; keys map to users in config/acl_policy.json.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from openai import APIConnectionError, APIStatusError
from pydantic import BaseModel, Field

from ragbench.acl import User
from ragbench.service import AccessViolation, RAGService
from ragbench.tracing import find_trace


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    mode: Literal["pipeline", "agent"] = "pipeline"


class Citation(BaseModel):
    doc: str
    page_index: int


class AskResponse(BaseModel):
    answer: str
    answerable: bool | None
    citations: list[Citation]
    trace_id: str
    latency_ms: float
    cost_usd: float | None


def create_app(service: RAGService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or RAGService.from_disk()
        yield

    app = FastAPI(title="ragbench", lifespan=lifespan)

    def get_service(request: Request) -> RAGService:
        return request.app.state.service

    def current_user(
        x_api_key: str | None = Header(default=None), svc: RAGService = Depends(get_service)
    ) -> User:
        user = svc.policy.authenticate(x_api_key)
        if user is None:
            raise HTTPException(status_code=401, detail="invalid or missing API key")
        return user

    @app.get("/health")
    def health(svc: RAGService = Depends(get_service)):
        return {"status": "ok", "documents": len(svc.all_docs), "config": svc.pipeline.cfg.name}

    @app.get("/documents")
    def documents(user: User = Depends(current_user), svc: RAGService = Depends(get_service)):
        return {"user": user.name, "documents": sorted(svc.visible_docs(user))}

    # Sync handler: FastAPI runs it in a worker thread, so the blocking LLM calls don't stall the loop.
    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest, user: User = Depends(current_user), svc: RAGService = Depends(get_service)):
        try:
            a = svc.ask(user, req.question, req.mode)
        except AccessViolation:
            # Fail closed and don't echo document names back to the caller.
            raise HTTPException(status_code=500, detail="access check failed; request blocked")
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except APIStatusError as e:
            raise HTTPException(status_code=503, detail=f"LLM provider error (status {e.status_code})")
        except APIConnectionError:
            raise HTTPException(status_code=503, detail="LLM provider unreachable")
        return AskResponse(
            answer=a.answer,
            answerable=a.answerable,
            citations=[Citation(**c) for c in a.citations],
            trace_id=a.trace["trace_id"],
            latency_ms=a.trace["duration_ms"],
            cost_usd=a.trace["attributes"].get("cost_usd"),
        )

    @app.get("/traces/{trace_id}")
    def trace(trace_id: str, user: User = Depends(current_user)):
        t = find_trace(trace_id)
        # Only the owner (or an admin) can read a trace; others get 404 so ids can't be probed.
        if t is None or (t["user"] != user.name and "all" not in user.groups):
            raise HTTPException(status_code=404, detail="trace not found")
        return t

    return app


app = create_app()
