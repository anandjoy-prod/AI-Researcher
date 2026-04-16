"""
tools/search_tools.py
════════════════════════════════════════════════════════════════════════════════
WHAT IS THIS FILE?
    Defines the three external tools the Researcher agent can call.
    Each tool is a regular Python function decorated with @tool.

HOW @tool WORKS:
    LangChain's @tool decorator does two things:
      1. Wraps the function so a ReAct agent can call it programmatically.
      2. Uses the function's docstring as the tool's description — the LLM
         reads this to decide WHEN and WHY to use each tool.
    The docstring is therefore part of your prompt engineering.

THREE TOOLS:
    tavily_search   → Real-time web search (Tavily API)
                      Best for: current events, statistics, company info.
    wikipedia_search → Encyclopedic articles (Wikipedia API)
                      Best for: definitions, history, foundational concepts.
    arxiv_search    → Academic papers (ArXiv API)
                      Best for: technical research, citations, methodology.

LANGSMITH:
    Every tool call is automatically traced in LangSmith — you see the
    exact query sent, the raw response returned, and latency per call.
    No extra code needed.

ADDING A NEW TOOL:
    1. Write a function with a clear docstring explaining when to use it.
    2. Decorate it with @tool.
    3. Add it to the RESEARCH_TOOLS list at the bottom.
    The Researcher agent will automatically have access to it.
════════════════════════════════════════════════════════════════════════════════
"""

import os
from langchain.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.utilities import ArxivAPIWrapper


# ── TAVILY (Real-time Web Search) ──────────────────────────────────────────────
# TavilySearchResults is a pre-built LangChain integration.
# search_depth="advanced" does deeper crawling for richer snippets.
_tavily_client = TavilySearchResults(
    max_results=5,
    search_depth="advanced",
    include_answer=True,       # Tavily synthesises its own answer alongside raw results
    include_raw_content=False, # skip raw HTML — we only need clean snippets
)


@tool
def tavily_search(query: str) -> str:
    """
    Performs a real-time web search using the Tavily search engine.
    Use this tool for: current events, recent news, company information,
    statistics, product releases, and anything that may have changed recently.
    Do NOT use for timeless definitions — use wikipedia_search for that.

    Args:
        query: A natural language search query (1–15 words works best).

    Returns:
        Up to 5 search results with title, URL, and content snippet.
    """
    try:
        results = _tavily_client.invoke(query)
        if not results:
            return f"[Tavily] No results found for: '{query}'"

        lines = []
        for i, r in enumerate(results, 1):
            lines.append(
                f"Result {i}:\n"
                f"  Title  : {r.get('title', 'N/A')}\n"
                f"  URL    : {r.get('url', 'N/A')}\n"
                f"  Snippet: {r.get('content', '')[:400]}...\n"
            )
        return "\n".join(lines)
    except Exception as e:
        return f"[Tavily] Search failed: {str(e)}"


# ── WIKIPEDIA (Encyclopedic Background) ───────────────────────────────────────
_wiki_client = WikipediaAPIWrapper(
    top_k_results=2,             # fetch top 2 matching articles
    doc_content_chars_max=2500,  # truncate long articles
)


@tool
def wikipedia_search(query: str) -> str:
    """
    Searches Wikipedia for encyclopedic background information.
    Use this tool for: definitions, historical context, scientific concepts,
    biographies, and well-established foundational knowledge.
    Do NOT use for recent events (Wikipedia lags real-time by days/weeks).

    Args:
        query: A topic, concept, or term to look up on Wikipedia.

    Returns:
        Summary text from the most relevant Wikipedia article(s).
    """
    try:
        result = _wiki_client.run(query)
        return result if result else f"[Wikipedia] No article found for: '{query}'"
    except Exception as e:
        return f"[Wikipedia] Search failed: {str(e)}"


# ── ARXIV (Academic Papers) ───────────────────────────────────────────────────
_arxiv_client = ArxivAPIWrapper(
    top_k_results=3,
    load_max_docs=3,
    load_all_available_meta=True,  # include authors, date, categories
)


@tool
def arxiv_search(query: str) -> str:
    """
    Searches ArXiv for peer-reviewed academic papers and preprints.
    Use this tool for: technical research depth, academic citations,
    methodology explanations, benchmark results, and cutting-edge findings.
    Works best with technical queries or author/paper names.

    Args:
        query: A technical query, paper topic, or author name.
               Supports ArXiv search syntax (e.g. "attention is all you need").

    Returns:
        Paper titles, authors, publication dates, and abstract summaries.
    """
    try:
        result = _arxiv_client.run(query)
        return result if result else f"[ArXiv] No papers found for: '{query}'"
    except Exception as e:
        return f"[ArXiv] Search failed: {str(e)}"


# ── EXPORT: all tools the Researcher agent can use ────────────────────────────
RESEARCH_TOOLS = [tavily_search, wikipedia_search, arxiv_search]