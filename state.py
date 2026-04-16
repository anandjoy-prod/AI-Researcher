"""
state.py
════════════════════════════════════════════════════════════════════════════════
WHAT IS THIS FILE?
    Defines the shared "whiteboard" (AgentState) that every agent reads from
    and writes to. Think of it as the single source of truth that flows through
    the entire LangGraph pipeline.

WHY TypedDict?
    LangGraph requires a TypedDict (or Pydantic model) so it can:
      1. Type-check each node's return value before merging it into state.
      2. Serialize state to JSON for checkpointing (pause/resume runs).
      3. Display structured state diffs in LangSmith traces.

KEY CONCEPT — Annotated reducers:
    By default, when a node returns a key, LangGraph REPLACES the old value.
    For research_findings we want to ACCUMULATE across loops, so we use:

        Annotated[list[str], operator.add]

    This tells LangGraph: "append this list instead of replacing it."
    Every other field uses the default "last-write-wins" behaviour.
════════════════════════════════════════════════════════════════════════════════
"""

from typing import TypedDict, Annotated, Optional
import operator


class AgentState(TypedDict):
    """
    Shared state passed through every node in the LangGraph pipeline.

    LangGraph merges each node's returned dict into this state object.
    Fields annotated with operator.add accumulate; all others overwrite.
    """

    # ── INPUT ─────────────────────────────────────────────────────────────────
    topic: str
    """The original research topic entered by the user."""

    # ── PLANNER OUTPUT ────────────────────────────────────────────────────────
    sub_questions: list[str]
    """
    4–6 focused sub-questions the Planner derives from the topic.
    These drive the Researcher's tool calls.
    """

    # ── RESEARCHER OUTPUT (ACCUMULATED across loops) ───────────────────────────
    research_findings: Annotated[list[str], operator.add]
    """
    Raw bullet-point findings from Tavily, Wikipedia, ArXiv.
    Annotated with operator.add → each re-research loop APPENDS, not replaces.
    After 2 loops you have findings from both runs combined.
    """

    # ── SUMMARIZER OUTPUT ─────────────────────────────────────────────────────
    draft_report: str
    """Markdown research report from the Summarizer. Overwritten each loop."""

    # ── CRITIC OUTPUT ─────────────────────────────────────────────────────────
    quality_score: int
    """
    Score 1–10 from the Critic.
    Below QUALITY_THRESHOLD → re-route to Researcher.
    At or above → approve and end the graph.
    """

    critique_notes: str
    """
    Actionable feedback from the Critic passed to the next Researcher loop
    so it knows exactly what gaps to fill.
    """

    # ── CONTROL FLOW ──────────────────────────────────────────────────────────
    loop_count: int
    """
    How many Researcher loops have completed.
    Capped at MAX_RESEARCH_LOOPS to prevent infinite cycles.
    """

    final_report: Optional[str]
    """
    The finished, approved report. Written when:
      - quality_score >= QUALITY_THRESHOLD, OR
      - loop_count >= MAX_RESEARCH_LOOPS (safety cap)
    """

    # ── OBSERVABILITY ─────────────────────────────────────────────────────────
    llm_provider_used: str
    """
    Which provider actually ran: 'github', 'openai', or 'huggingface'.
    Tagged on every LangSmith trace for filtering and provider comparison.
    """