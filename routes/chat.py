import json
import time
import uuid

import structlog
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from graph.callbacks import AgentCallbackHandler
from session import SessionConfig

log = structlog.get_logger()
router = APIRouter()


class ChatRequest(BaseModel):
    message: str
    session_id: str


class ChatResponse(BaseModel):
    response: str
    session_id: str
    searches: list[str] = []


class ClearRequest(BaseModel):
    session_id: str


def get_graph(request: Request) -> CompiledStateGraph:
    return request.app.state.graph


def _build_config(request: Request, session_id: str) -> dict:
    sessions = request.app.state.sessions
    sc: SessionConfig = sessions.get(session_id, SessionConfig())
    return {
        "configurable": {
            "thread_id": session_id,
            "default_llm": request.app.state.default_llm,
            "llm": sc.llm,
            "system_prompt_extra": sc.system_prompt_extra,
        },
        "callbacks": [AgentCallbackHandler()],
    }


def _extract_searches(messages: list, after_index: int) -> list[str]:
    """Return web_search query strings from messages added in this request (after after_index)."""
    queries = []
    for msg in messages[after_index:]:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                if tc["name"] == "web_search":
                    args = tc.get("args", {})
                    if isinstance(args, dict):
                        q = args.get("query") or next(iter(args.values()), "")
                    else:
                        q = str(args)
                    if q:
                        queries.append(q)
    return queries


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(
        block["text"] for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )


def _chunk_text(content) -> str:
    """Extract text from a streaming AIMessageChunk content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


@router.post("/chat", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    request: Request,
    graph: CompiledStateGraph = Depends(get_graph),
):
    request_id = str(uuid.uuid4())
    structlog.contextvars.bind_contextvars(
        session_id=body.session_id,
        request_id=request_id,
    )
    start = time.monotonic()
    try:
        log.info("chat.request", message=body.message)

        config = _build_config(request, body.session_id)
        # Snapshot message count before this turn so _extract_searches stays scoped
        prior_state = await graph.aget_state(config)
        prior_count = len(prior_state.values.get("messages", [])) if prior_state.values else 0

        result = await graph.ainvoke(
            {"messages": [HumanMessage(content=body.message)]},
            config=config,
        )
        ai_message = next(
            (m for m in reversed(result["messages"]) if isinstance(m, AIMessage)),
            None,
        )
        response_text = _extract_text(ai_message.content) if ai_message else "I could not generate a response."
        searches = _extract_searches(result["messages"], prior_count)

        duration_ms = round((time.monotonic() - start) * 1000)
        log.info("chat.response", duration_ms=duration_ms, searches=searches)

        return ChatResponse(response=response_text, session_id=body.session_id, searches=searches)
    finally:
        structlog.contextvars.clear_contextvars()


@router.post("/chat/stream")
async def chat_stream(
    body: ChatRequest,
    request: Request,
    graph: CompiledStateGraph = Depends(get_graph),
):
    request_id = str(uuid.uuid4())
    config = _build_config(request, body.session_id)

    async def generate():
        structlog.contextvars.bind_contextvars(
            session_id=body.session_id,
            request_id=request_id,
        )
        start = time.monotonic()
        try:
            log.info("chat.request", message=body.message)

            async for event in graph.astream_events(
                {"messages": [HumanMessage(content=body.message)]},
                config=config,
                version="v2",
            ):
                kind = event["event"]

                if kind == "on_tool_start" and event["name"] == "web_search":
                    args = event["data"].get("input", {})
                    if isinstance(args, dict):
                        query = args.get("query") or next(iter(args.values()), "")
                    else:
                        query = str(args)
                    yield f"data: {json.dumps({'type': 'search_start', 'query': query})}\n\n"

                elif kind == "on_chat_model_stream":
                    chunk = event["data"].get("chunk")
                    if chunk:
                        text = _chunk_text(chunk.content)
                        if text:
                            yield f"data: {json.dumps({'type': 'token', 'text': text})}\n\n"

            # Get authoritative final response from state (covers return_quote path
            # where no tokens stream, and ensures markdown/citations are complete)
            final_state = await graph.aget_state(config)
            messages = final_state.values.get("messages", [])
            ai_msg = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
            full_response = _extract_text(ai_msg.content) if ai_msg else "I could not generate a response."

            duration_ms = round((time.monotonic() - start) * 1000)
            log.info("chat.response", duration_ms=duration_ms)
            yield f"data: {json.dumps({'type': 'done', 'response': full_response})}\n\n"

        except Exception as e:
            log.error("chat.error", error=str(e))
            yield f"data: {json.dumps({'type': 'error', 'text': str(e)})}\n\n"
        finally:
            structlog.contextvars.clear_contextvars()

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/chat/clear")
async def chat_clear(body: ClearRequest, request: Request):
    """Clear session config (model override, system extra). Client generates a new session_id."""
    request.app.state.sessions.pop(body.session_id, None)
    log.info("chat.clear", session_id=body.session_id)
    return {"ok": True}


@router.get("/chat/history")
async def chat_history(
    session_id: str,
    request: Request,
    graph: CompiledStateGraph = Depends(get_graph),
):
    """Return conversation history for a session as a list of {role, content} messages."""
    config = {"configurable": {"thread_id": session_id}}
    state = await graph.aget_state(config)
    raw_messages = state.values.get("messages", []) if state.values else []

    history = []
    for msg in raw_messages:
        if isinstance(msg, HumanMessage):
            history.append({"role": "user", "content": _extract_text(msg.content)})
        elif isinstance(msg, AIMessage):
            text = _extract_text(msg.content)
            if text:
                history.append({"role": "assistant", "content": text})

    return {"session_id": session_id, "messages": history}


@router.get("/health")
async def health():
    return {"status": "ok"}
