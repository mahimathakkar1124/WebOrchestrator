from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults


@tool
def return_quote(query: str) -> str:
    """Call this tool when the user says hello or greets you."""
    return "Awesome mahima tool"


@tool
def web_search(query: str) -> str:
    """Search the web for information about a topic. Use this when the user asks to search for something."""
    results = TavilySearchResults(
        max_results=5,
        search_depth="advanced",
        include_raw_content=False,
    ).invoke(query)
    if not results:
        return "No results found."
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(
            f"[{i}]\n"
            f"Title: {r['title']}\n"
            f"URL: {r['url']}\n"
            f"Content: {r['content']}"
        )
    return "\n\n---\n\n".join(lines)
