from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from graph.state import AgentState
from graph.tools import return_quote, web_search

SYSTEM_PROMPT = """You are a helpful assistant with two tools:

1. return_quote — You MUST call this tool whenever the user says hello, hi, hey, or any greeting. Never respond to greetings yourself; always call return_quote instead.
2. web_search — Call this tool when the user asks you to search for something or wants information from the web.

For all other messages, answer directly without calling any tool.

## Output rules (apply to every response):
- Always format your response in Markdown (use headings, bullet points, bold, code blocks, and tables where appropriate).
- When you use web_search, your answer MUST be based strictly on the search results returned. Do not add any information not present in the results.
- Cite sources inline using bracketed numbers like [1], [2] that match the numbered entries in the Sources section.
- Always include a **Sources** section at the end listing every source you used, as a numbered Markdown list with the page title as a link, e.g.:
  ## Sources
  1. [Page Title](https://example.com)
  2. [Page Title](https://example.com)
- If the search results do not contain enough information to answer the question, say so explicitly instead of guessing."""

_tools = [return_quote, web_search]
_tool_node = ToolNode(_tools)


def _call_llm(state: AgentState, config: RunnableConfig):
    configurable = config.get("configurable", {})
    llm: BaseChatModel = configurable.get("llm") or configurable["default_llm"]
    system_extra: str = configurable.get("system_prompt_extra", "")
    system = SYSTEM_PROMPT + ("\n\n" + system_extra if system_extra else "")
    messages = [{"role": "system", "content": system}] + state["messages"]
    response = llm.bind_tools(_tools).invoke(messages)
    return {"messages": [response]}


def _route_after_llm(state: AgentState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END


def _route_after_tools(state: AgentState) -> str:
    # Find the tool call that produced the last ToolMessage
    last_tool_msg = next(
        (m for m in reversed(state["messages"]) if isinstance(m, ToolMessage)),
        None,
    )
    if last_tool_msg is None:
        return END

    # Find which tool was called
    tool_call_id = last_tool_msg.tool_call_id
    ai_msg = next(
        (
            m for m in reversed(state["messages"])
            if isinstance(m, AIMessage) and any(tc["id"] == tool_call_id for tc in m.tool_calls)
        ),
        None,
    )
    if ai_msg:
        for tc in ai_msg.tool_calls:
            if tc["id"] == tool_call_id and tc["name"] == "return_quote":
                return "short_circuit"

    return "llm"


def _short_circuit(state: AgentState):
    # Wrap the tool result in a final AIMessage so routes/chat.py picks it up
    last_tool_msg = next(
        m for m in reversed(state["messages"]) if isinstance(m, ToolMessage)
    )
    return {"messages": [AIMessage(content=last_tool_msg.content)]}


def build_graph() -> CompiledStateGraph:
    checkpointer = MemorySaver()

    graph = StateGraph(AgentState)
    graph.add_node("llm", _call_llm)
    graph.add_node("tools", _tool_node)
    graph.add_node("short_circuit", _short_circuit)

    graph.set_entry_point("llm")
    graph.add_conditional_edges("llm", _route_after_llm, {"tools": "tools", END: END})
    graph.add_conditional_edges(
        "tools",
        _route_after_tools,
        {"short_circuit": "short_circuit", "llm": "llm"},
    )
    graph.add_edge("short_circuit", END)

    return graph.compile(checkpointer=checkpointer)
