import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from caster_copilot import pipeline
from caster_copilot.generate import LLMUnavailableError

WEB_DIR = Path(__file__).resolve().parent / "web"


class AskRequest(BaseModel):
    query: str


class AskResponse(BaseModel):
    answer: str
    citations: list[dict[str, Any]]
    route: str
    grounded: bool


class WebAskResponse(AskResponse):
    answered_by: str  # model name, "sources" (no-LLM fallback) or "none" (refused)
    elapsed_ms: int


def create_app(deps: pipeline.PipelineDeps) -> FastAPI:
    app = FastAPI(title="Caster Copilot")

    @app.exception_handler(LLMUnavailableError)
    def llm_unavailable_handler(request: Request, exc: LLMUnavailableError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": "LLM temporarily unavailable, please retry shortly."},
            headers={"Retry-After": "10"},
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask", response_model=AskResponse)
    def ask_endpoint(request: AskRequest) -> dict[str, Any]:
        return pipeline.ask(request.query, deps)

    # --- Web UI -------------------------------------------------------------
    # The page always gets an answer: primary model -> backup model -> sources quoted verbatim.

    @app.post("/api/ask", response_model=WebAskResponse)
    def web_ask_endpoint(request: AskRequest) -> dict[str, Any]:
        started = time.perf_counter()
        result = pipeline.ask(request.query, deps, extractive_fallback=True)
        result["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
        return result

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")

    return app
