from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from caster_copilot import pipeline


class AskRequest(BaseModel):
    query: str


class AskResponse(BaseModel):
    answer: str
    citations: list[dict[str, Any]]
    route: str
    grounded: bool


def create_app(deps: pipeline.PipelineDeps) -> FastAPI:
    app = FastAPI(title="Caster Copilot")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask", response_model=AskResponse)
    def ask_endpoint(request: AskRequest) -> dict[str, Any]:
        return pipeline.ask(request.query, deps)

    return app
