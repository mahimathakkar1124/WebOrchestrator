import os

import structlog
from fastapi import APIRouter, Request
from pydantic import BaseModel

from graph.tools import return_quote, web_search
from llm import AVAILABLE_MODELS, get_llm_for_model
from session import SessionConfig

log = structlog.get_logger()
router = APIRouter()

_tools = [return_quote, web_search]


class ModelRequest(BaseModel):
    session_id: str
    model_name: str


class SystemRequest(BaseModel):
    session_id: str
    prompt: str


def _get_or_create_session(app, session_id: str) -> SessionConfig:
    if session_id not in app.state.sessions:
        app.state.sessions[session_id] = SessionConfig()
    return app.state.sessions[session_id]


@router.get("/models")
async def list_models(request: Request):
    provider = os.getenv("LLM_PROVIDER", "").lower()
    models = AVAILABLE_MODELS.get(provider, [])
    return {"provider": provider, "models": models}


@router.get("/tools")
async def list_tools():
    return {
        "tools": [
            {"name": t.name, "description": t.description}
            for t in _tools
        ]
    }


@router.post("/config/model")
async def set_model(body: ModelRequest, request: Request):
    try:
        new_llm = get_llm_for_model(body.model_name)
    except ValueError as e:
        return {"ok": False, "error": str(e)}

    sc = _get_or_create_session(request.app, body.session_id)
    sc.llm = new_llm
    log.info("config.model_changed", session_id=body.session_id, model=body.model_name)
    return {"ok": True, "model": body.model_name}


@router.post("/config/system")
async def set_system(body: SystemRequest, request: Request):
    sc = _get_or_create_session(request.app, body.session_id)
    sc.system_prompt_extra = body.prompt
    action = "reset" if not body.prompt else "updated"
    log.info("config.system_prompt", session_id=body.session_id, action=action)
    return {"ok": True, "action": action}
