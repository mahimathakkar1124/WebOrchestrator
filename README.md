# WebOrchestrator

A portfolio-grade agentic AI platform built with LangGraph and FastAPI. Supports real-time web research with multi-provider LLM routing, a streaming web UI, and a full-featured CLI — all powered by a custom agentic state graph.

---

## Features

- **Agentic graph** — custom LangGraph `StateGraph` with tool routing, short-circuit paths, and per-session memory
- **Multi-provider LLM support** — OpenAI, Anthropic, and AWS Bedrock; switch models mid-session without restarting
- **Streaming responses** — Server-Sent Events (SSE) with live token streaming and search progress indicators
- **Web search** — Tavily-powered research with inline Markdown citations and source links
- **Slash commands** — `/model`, `/tools`, `/clear`, `/system`, `/history` available in both UI and CLI
- **Web UI** — single-page chat interface with Markdown rendering, citation linking, and model autocomplete
- **CLI** — Rich-powered terminal REPL with tab completion, search badges, and streamed responses
- **Structured logging** — JSON logs via `structlog` with per-request context binding

---

## Architecture

```
POST /chat/stream
       │
       ▼
  routes/chat.py          ← FastAPI router, SSE streaming
       │
       ▼
  graph/builder.py        ← LangGraph StateGraph
       │
       ├─ llm node        ← calls LLM with bound tools + system prompt
       │
       ├─ tools node      ← ToolNode dispatches to return_quote or web_search
       │
       └─ short_circuit   ← bypasses second LLM call for return_quote results
```

**Session config** (`session.py`) stores per-session model overrides and system prompt additions in `app.state.sessions`. The active LLM is resolved per-request from session config, falling back to the startup default — no graph rebuild needed.

---

## Setup

### Prerequisites

- Python 3.11+
- A [Tavily API key](https://tavily.com) for web search
- One of: Anthropic API key, OpenAI API key, or AWS credentials with Bedrock access

### Install

```bash
git clone https://github.com/your-username/WebOrchestrator.git
cd WebOrchestrator

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Configure

Copy the example env file and fill in your credentials:

```bash
cp env.example .env
```

Edit `.env`:

```env
# Choose one: openai | anthropic | bedrock
LLM_PROVIDER=anthropic

# Anthropic
ANTHROPIC_API_KEY=your-key-here
ANTHROPIC_MODEL=claude-sonnet-4-6          # optional

# OpenAI
OPENAI_API_KEY=your-key-here

# AWS Bedrock (run `aws sso login` first if using SSO)
AWS_PROFILE=your-profile                   # optional
BEDROCK_MODEL_ID=amazon.nova-pro-v1:0      # optional

# Required for web search
TAVILY_API_KEY=your-key-here
```

---

## Running

### Web UI

```bash
uvicorn main:app --reload
```

Open [http://localhost:8000](http://localhost:8000)

### CLI

```bash
python cli.py                        # interactive REPL
python cli.py "search for X"         # single-shot query
python cli.py --session my-session   # named session (persists memory across calls)
```

---

## Slash Commands

Available in both the web UI and CLI:

| Command | Description |
|---------|-------------|
| `/model <name>` | Switch LLM model mid-session (Tab to autocomplete in CLI) |
| `/tools` | List active tools |
| `/clear` | Reset conversation and start a new session |
| `/system <text>` | Append custom instructions to the system prompt |
| `/system reset` | Remove custom system context |
| `/history` | Export conversation as Markdown (download in UI, print in CLI) |
| `/help` | Show all commands (CLI only) |

**Model switching stays within your configured provider.** If `LLM_PROVIDER=bedrock`, only Bedrock model IDs are accepted.

---

## API Reference

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/chat` | Single-turn chat (non-streaming) |
| `POST` | `/chat/stream` | Streaming chat via SSE |
| `POST` | `/chat/clear` | Clear session memory |
| `GET` | `/chat/history` | Retrieve conversation history |
| `GET` | `/models` | List available models for current provider |
| `GET` | `/tools` | List registered tools |
| `POST` | `/config/model` | Switch model for a session |
| `POST` | `/config/system` | Set/clear extra system prompt for a session |
| `GET` | `/health` | Health check |

---

## Project Structure

```
WebOrchestrator/
├── main.py               # FastAPI app + lifespan (startup, session store)
├── cli.py                # Rich-powered terminal REPL
├── llm.py                # LLM provider factory + available models registry
├── session.py            # Per-session config (model override, system extra)
├── logging_setup.py      # structlog JSON configuration
├── requirements.txt
├── env.example           # Copy to .env and fill in your keys
├── FUTURE_ENHANCEMENTS.md
├── graph/
│   ├── builder.py        # LangGraph StateGraph definition + routing logic
│   ├── state.py          # AgentState TypedDict
│   ├── tools.py          # Tool definitions (return_quote, web_search)
│   └── callbacks.py      # Structured logging callbacks
├── routes/
│   ├── chat.py           # /chat, /chat/stream, /chat/clear, /chat/history
│   └── config.py         # /models, /tools, /config/model, /config/system
└── static/
    └── index.html        # Single-page web UI (vanilla JS, marked.js, DOMPurify)
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Agent framework | [LangGraph](https://github.com/langchain-ai/langgraph) |
| API server | [FastAPI](https://fastapi.tiangolo.com) + Uvicorn |
| LLM providers | Anthropic, OpenAI, AWS Bedrock (via LangChain) |
| Web search | [Tavily](https://tavily.com) |
| Streaming | Server-Sent Events (SSE) |
| CLI | [Rich](https://github.com/Textualize/rich) |
| Logging | [structlog](https://www.structlog.org) |
| Frontend | Vanilla JS + [marked.js](https://marked.js.org) + [DOMPurify](https://github.com/cure53/DOMPurify) |

---

## Roadmap

See [FUTURE_ENHANCEMENTS.md](FUTURE_ENHANCEMENTS.md) for planned features including tool extensibility (Garmin, calendar integrations), agentic observability, and session management.
