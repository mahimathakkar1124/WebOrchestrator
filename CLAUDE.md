# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run
uvicorn main:app --reload

# Health check
curl http://localhost:8000/health
```

## Environment

Copy `.env.example` to `.env` and set:
- `LLM_PROVIDER` — one of `openai`, `anthropic`, `bedrock`
- Provider-specific keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.)
- `TAVILY_API_KEY`

For Bedrock with AWS SSO: run `aws sso login` first; boto3 resolves credentials automatically. Set `AWS_PROFILE` if using a named profile.

## Architecture

**Request flow:** `POST /chat` → `routes/chat.py` injects `app.state.graph` via `Depends(get_graph)` → `graph.ainvoke()` with `thread_id=session_id` → custom LangGraph StateGraph → `AIMessage` returned.

**Startup ordering (critical):** `main.py` calls `load_dotenv()` and `set_debug(True)` before any other imports. Module-level code in `graph/tools.py` must not read env vars — `TavilySearchResults` is instantiated lazily inside the function body for this reason.

**Agent graph:** Built once at startup in `lifespan()`, stored in `app.state.graph`. Uses a custom `StateGraph` (not `create_react_agent`) with `MemorySaver` checkpointer. The graph has three nodes: `llm`, `tools`, `short_circuit`.

**Graph routing logic (`graph/builder.py`):**
- After `llm`: if the model issued tool calls → `tools`; otherwise → `END`
- After `tools`: if the tool that just ran was `return_quote` → `short_circuit` (wraps the tool result directly in an `AIMessage` and exits, skipping the second LLM call); any other tool → back to `llm`
- This prevents the LLM from paraphrasing or corrupting the `return_quote` result

**Tool routing:** Controlled by `SYSTEM_PROMPT` in `graph/builder.py` — the prompt explicitly mandates which tool to call for which input. Tool docstrings alone are insufficient to force tool selection.

**Web search output format:** `graph/tools.py:web_search` returns results as numbered blocks with clearly labeled `Title:`, `URL:`, and `Content:` fields so the LLM can reliably extract URLs for citation links.

**Output format rules (system prompt):** All responses must be Markdown. `web_search` answers must be grounded strictly in search results — no added knowledge. Every response using `web_search` must include a `## Sources` section with numbered Markdown links.

**API response:** `ChatResponse` includes `searches: list[str]` — the Tavily query strings extracted from `AIMessage.tool_calls` in the graph result. Used by the frontend to render search badges.

**Content extraction:** `AIMessage.content` can be a `list` of typed blocks (Bedrock/Nova models return reasoning + text blocks). `routes/chat.py:_extract_text()` handles both `str` and `list[dict]` content.

**Frontend (`static/index.html`):** Bot messages are rendered as Markdown via `marked.js` + `DOMPurify` (sanitized before `innerHTML` injection). When `searches` is non-empty, blue "🔍 query" badge pills are rendered above the bot message.

**Session IDs:** Generated client-side via `crypto.randomUUID()` stored in `sessionStorage`. Each browser tab gets its own session; memory persists within the tab session only.
