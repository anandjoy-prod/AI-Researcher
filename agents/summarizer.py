"""
agents/summarizer.py
════════════════════════════════════════════════════════════════════════════════
WHAT IS THIS FILE?
    The Summarizer is the THIRD node. It takes all accumulated raw findings
    and synthesises them into a polished, structured markdown report.
    It is a pure "synthesis" step — no tools, no external API calls.

LANGCHAIN CONCEPTS USED:
    ChatPromptTemplate with multiple variables
        The prompt template accepts three variables:
          {topic}         → original research question
          {sub_questions} → the structured questions (ensure coverage)
          {findings}      → all raw bullet points from the Researcher
        This gives the LLM full context to write a complete report.

    StrOutputParser
        The simplest parser. Extracts the plain string content from an
        AIMessage response object. Without it, you'd get the full AIMessage
        including token usage metadata, not just the text.

        AIMessage.content  →  "# Quantum Computing\n## Executive Summary..."
        StrOutputParser    →  "# Quantum Computing\n## Executive Summary..."
        (same text, just unwrapped from the object)

    temperature=0.5
        Higher than Planner (0.3) and Researcher (0.1) because synthesis
        benefits from more creative language — connecting ideas, writing
        clear transitions, varying sentence structure.

LANGSMITH:
    LangSmith captures the full input context (all findings) and the output
    (draft report) in one trace span. This is very useful for:
      - Auditing: did the summary actually use all the findings?
      - Evaluation: you can use this span's output as a dataset example.
      - Debugging: if the report is poor, check if the findings were rich.
════════════════════════════════════════════════════════════════════════════════
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from state import AgentState
from utils.llm import get_llm, traceable, ACTIVE_PROVIDER
from utils.prompts import SUMMARIZER_SYSTEM_PROMPT


@traceable(name="summarizer_agent")
def summarizer_node(state: AgentState) -> dict:
    """
    LangGraph node: Summarizer Agent.

    Reads:  state["topic"], state["sub_questions"], state["research_findings"]
    Writes: state["draft_report"]
    """
    findings_count = len(state["research_findings"])
    print(f"\n{'='*60}")
    print(f"[SUMMARIZER] Synthesising {findings_count} findings into report")
    print(f"[SUMMARIZER] Provider: {ACTIVE_PROVIDER}")
    print(f"{'='*60}")

    # ── Format inputs as clean strings ────────────────────────────────────
    sub_questions_text = "\n".join(
        f"  {i}. {q}" for i, q in enumerate(state["sub_questions"], 1)
    )
    findings_text = "\n".join(
        f"  {f}" for f in state["research_findings"]
    )

    # ── Build LCEL chain ──────────────────────────────────────────────────
    # The prompt gives the LLM: persona (system) + full context (human).
    prompt = ChatPromptTemplate.from_messages([
        ("system", SUMMARIZER_SYSTEM_PROMPT),
        ("human",
         "TOPIC:\n{topic}\n\n"
         "SUB-QUESTIONS TO COVER:\n{sub_questions}\n\n"
         "RESEARCH FINDINGS:\n{findings}\n\n"
         "Write the complete markdown report now. Follow the required structure."),
    ])

    # StrOutputParser extracts the plain string from the AIMessage object.
    # This is the simplest parser — use when you expect plain text, not JSON.
    chain = prompt | get_llm(temperature=0.5) | StrOutputParser()

    # ── Invoke ────────────────────────────────────────────────────────────
    draft_report: str = chain.invoke({
        "topic":         state["topic"],
        "sub_questions": sub_questions_text,
        "findings":      findings_text,
    })

    word_count = len(draft_report.split())
    print(f"[SUMMARIZER] Draft report ready — {word_count} words.")

    return {"draft_report": draft_report}