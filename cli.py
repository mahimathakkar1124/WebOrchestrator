#!/usr/bin/env python3
"""CLI interface for WebOrchestrator.

Usage:
    python cli.py                        # interactive REPL
    python cli.py "search for X"         # single shot
    python cli.py --session abc "hello"  # named session (preserves memory across calls)
"""

import argparse
import asyncio
import readline
import sys
import uuid
from pathlib import Path

# Load env before any imports that read env vars
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

from langchain_core.messages import HumanMessage, AIMessage
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.text import Text

from graph.builder import build_graph, SYSTEM_PROMPT
from llm import get_llm, get_llm_for_model, AVAILABLE_MODELS
from session import SessionConfig

console = Console()


def _setup_completion(models: list[str]) -> None:
    """Register tab-completion for slash commands and model names."""
    slash_commands = ['/model ', '/tools', '/clear', '/system ', '/history', '/help']

    def completer(text: str, state: int):
        buf = readline.get_line_buffer()
        if buf.startswith('/model '):
            # completing a model name after "/model "
            partial = buf[len('/model '):]
            options = ['/model ' + m for m in models if m.startswith(partial)]
        else:
            options = [c for c in slash_commands if c.startswith(buf)]
        try:
            return options[state]
        except IndexError:
            return None

    readline.set_completer(completer)
    readline.set_completer_delims('')  # treat whole line as one token
    # macOS ships libedit instead of GNU readline — needs a different binding
    if sys.platform == 'darwin':
        readline.parse_and_bind('bind ^I rl_complete')
    else:
        readline.parse_and_bind('tab: complete')


# ---------------------------------------------------------------------------
# Slash command handling
# ---------------------------------------------------------------------------

def _handle_model(arg: str, session: SessionConfig, default_llm) -> str:
    import os
    provider = os.getenv("LLM_PROVIDER", "").lower()
    if not arg:
        models = AVAILABLE_MODELS.get(provider, [])
        model_list = "\n".join(f"  {m}" for m in models) if models else "  (none configured)"
        return f"Usage: /model <name>\n\nAvailable models for provider **{provider}**:\n{model_list}"
    try:
        session.llm = get_llm_for_model(arg)
        return f"Model switched to **{arg}**. Takes effect on your next message."
    except ValueError as e:
        return f"Error: {e}"


def _handle_tools() -> str:
    from graph.tools import return_quote, web_search
    tools = [return_quote, web_search]
    lines = ["**Active tools:**\n"]
    for t in tools:
        lines.append(f"- **{t.name}** — {t.description}")
    return "\n".join(lines)


def _handle_clear(session: SessionConfig, session_id_holder: list) -> str:
    session.llm = None
    session.system_prompt_extra = ""
    new_id = str(uuid.uuid4())
    session_id_holder[0] = new_id
    return "Conversation cleared. New session started."


def _handle_system(arg: str, session: SessionConfig) -> str:
    if arg.lower() == "reset":
        session.system_prompt_extra = ""
        return "System context reset to default."
    session.system_prompt_extra = arg
    return f"System context added: _{arg}_"


def _handle_history(graph, session_id: str) -> str:
    import asyncio

    async def _fetch():
        config = {"configurable": {"thread_id": session_id}}
        state = await graph.aget_state(config)
        return state.values.get("messages", []) if state.values else []

    from langchain_core.messages import HumanMessage, AIMessage

    def _extract(content) -> str:
        if isinstance(content, str):
            return content
        return "\n".join(
            b["text"] for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        )

    messages = asyncio.run(_fetch())
    if not messages:
        return "No conversation history yet."

    lines = ["# Conversation History\n"]
    for msg in messages:
        if isinstance(msg, HumanMessage):
            lines.append(f"**You:** {_extract(msg.content)}\n")
        elif isinstance(msg, AIMessage):
            text = _extract(msg.content)
            if text:
                lines.append(f"**Assistant:** {text}\n")
    return "\n".join(lines)


def _handle_help() -> str:
    return (
        "## Commands\n\n"
        "| Command | Description |\n"
        "|---------|-------------|\n"
        "| `/model <name>` | Switch the LLM model (takes effect on next message) |\n"
        "| `/tools` | List active tools |\n"
        "| `/clear` | Reset conversation and session |\n"
        "| `/system <text>` | Append custom behavior to system prompt |\n"
        "| `/system reset` | Remove custom system context |\n"
        "| `/history` | Print conversation history |\n"
        "| `/help` | Show this help |\n"
        "| `exit` / `quit` / `q` | Exit the CLI |\n\n"
        "**Keyboard shortcuts:** `Ctrl+C` to interrupt a response, `Ctrl+D` to exit."
    )


def try_slash_command(message: str, graph, session: SessionConfig, session_id_holder: list):
    """Returns response string if message is a slash command, else None."""
    msg = message.strip()
    if msg in ("/help", "/?"):
        return _handle_help()
    if msg == "/tools":
        return _handle_tools()
    if msg == "/history":
        return _handle_history(graph, session_id_holder[0])
    if msg.startswith("/model"):
        return _handle_model(msg[len("/model"):].strip(), session, None)
    if msg.startswith("/system"):
        return _handle_system(msg[len("/system"):].strip(), session)
    if msg == "/clear":
        return _handle_clear(session, session_id_holder)
    if msg.startswith("/"):
        return f"Unknown command `{msg.split()[0]}`. Type `/help` to see available commands."
    return None


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(
        block["text"] for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )


def _extract_query(args) -> str:
    if isinstance(args, dict):
        return args.get("query") or next(iter(args.values()), "")
    return str(args)


async def stream_response(graph, session_id: str, message: str, session: SessionConfig, default_llm) -> None:
    config = {
        "configurable": {
            "thread_id": session_id,
            "default_llm": default_llm,
            "llm": session.llm,
            "system_prompt_extra": session.system_prompt_extra,
        }
    }
    searches = []
    got_token = False

    with console.status("[dim italic]Thinking...[/dim italic]", spinner="dots") as status:
        async for event in graph.astream_events(
            {"messages": [HumanMessage(content=message)]},
            config=config,
            version="v2",
        ):
            kind = event["event"]

            if kind == "on_tool_start" and event["name"] == "web_search":
                query = _extract_query(event["data"].get("input", {}))
                searches.append(query)
                status.update(f"[blue]🔍  Searching: {query}[/blue]")

            elif kind == "on_chat_model_stream" and not got_token:
                chunk = event["data"].get("chunk")
                if chunk:
                    content = chunk.content
                    has_text = (
                        (isinstance(content, str) and content) or
                        (isinstance(content, list) and any(
                            b.get("type") == "text" and b.get("text")
                            for b in content if isinstance(b, dict)
                        ))
                    )
                    if has_text:
                        got_token = True
                        status.update("[dim italic]Generating response...[/dim italic]")

    # Get the final state — authoritative response (handles return_quote and web_search paths)
    final_state = await graph.aget_state(config)
    messages = final_state.values.get("messages", [])
    ai_msg = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    response_text = _extract_text(ai_msg.content) if ai_msg else "No response."

    # Print search badges
    if searches:
        badges = Text()
        for q in searches:
            badges.append(f" 🔍 {q} ", style="bold blue on #e8f0fe")
            badges.append(" ")
        console.print(badges)

    # Render response as markdown in a panel
    console.print(
        Panel(
            Markdown(response_text),
            title="[dim]Assistant[/dim]",
            border_style="bright_black",
            padding=(0, 1),
        )
    )


async def run_interactive(graph, default_llm) -> None:
    import os
    provider = os.getenv("LLM_PROVIDER", "").lower()
    _setup_completion(AVAILABLE_MODELS.get(provider, []))

    session = SessionConfig()
    session_id_holder = [str(uuid.uuid4())]
    console.print(
        Panel(
            "[bold]WebOrchestrator CLI[/bold]\n"
            "[dim]Type [white]/help[/white] for commands · [white]Tab[/white] to autocomplete.\n"
            "Press [white]Ctrl+C[/white] to interrupt a response · "
            "[white]Ctrl+D[/white] or type [white]exit[/white] to quit.[/dim]",
            border_style="blue",
            padding=(0, 1),
        )
    )

    while True:
        try:
            message = Prompt.ask("\n[bold cyan]You[/bold cyan]")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        message = message.strip()
        if not message:
            continue
        if message.lower() in ("exit", "quit", "q"):
            console.print("[dim]Goodbye![/dim]")
            break

        cmd_result = try_slash_command(message, graph, session, session_id_holder)
        if cmd_result is not None:
            console.print(
                Panel(
                    Markdown(cmd_result),
                    title="[dim]Command[/dim]",
                    border_style="yellow",
                    padding=(0, 1),
                )
            )
            continue

        try:
            await stream_response(graph, session_id_holder[0], message, session, default_llm)
        except KeyboardInterrupt:
            console.print("\n[dim]Interrupted.[/dim]")


async def run_single(graph, session_id: str, message: str, default_llm) -> None:
    try:
        await stream_response(graph, session_id, message, SessionConfig(), default_llm)
    except KeyboardInterrupt:
        console.print("\n[dim]Interrupted.[/dim]")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="WebOrchestrator CLI — chat with the agent from your terminal.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "message", nargs="?",
        help="Message to send (omit for interactive REPL mode)"
    )
    parser.add_argument(
        "--session", "-s", default=None,
        help="Session ID for memory continuity across calls (default: random per run)"
    )
    args = parser.parse_args()

    try:
        llm = get_llm()
        graph = build_graph()
    except ValueError as e:
        console.print(f"[red]Config error:[/red] {e}")
        sys.exit(1)

    session_id = args.session or str(uuid.uuid4())

    if args.message:
        asyncio.run(run_single(graph, session_id, args.message, llm))
    else:
        asyncio.run(run_interactive(graph, llm))


if __name__ == "__main__":
    main()
