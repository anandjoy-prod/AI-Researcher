"""
agents/critic.py
════════════════════════════════════════════════════════════════════════════════
WHAT IS THIS FILE?
    The Critic is the FOURTH and final node — and also the decision-maker.
    It evaluates the draft report on a 1–10 scale and either approves it
    (ending the graph) or sends it back for another research loop.

    This file also contains the CONDITIONAL EDGE FUNCTION that LangGraph
    calls to determine the next node after the Critic runs.

LANGCHAIN CONCEPTS USED:
    JsonOutputParser (structured output)
        We need a score (int) and notes (str) — not free text.
        The Critic prompt instructs the LLM to return raw JSON.
        JsonOutputParser parses it into a Python dict.
        temperature=0.0 → fully deterministic scoring (no randomness).

LANGGRAPH CONCEPT — Conditional Edges:
    In a static graph, edges are fixed: A → B always.
    In a conditional graph, after node A runs, a routing function
    inspects the state and returns a string — the name of the next node.

    graph.add_conditional_edges(
        source="critic",        ← run routing function after this node
        path=should_reresearch, ← the routing function
        path_map={              ← maps return values to node names
            "researcher": "researcher",
            END: END,
        }
    )

    should_reresearch(state) returns:
      "researcher" → if score < 7 AND loops < MAX_LOOPS
      END          → if score >= 7 OR loops >= MAX_LOOPS

    This is the "self-healing loop" pattern. The graph dynamically decides
    at runtime whether to do more work or terminate.

SAFETY CAPS:
    MAX_RESEARCH_LOOPS prevents infinite looping.
    If the agent can't get a score >= 7 in that many tries, the best
    available report is accepted and the graph ends.

LANGSMITH:
    The Critic's score and notes are visible in the trace. Over many runs,
    you can see score distributions, which topics consistently score low,
    and whether prompt changes improve scores — all in the LangSmith UI.
════════════════════════════════════════════════════════════════════════════════
"""

import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from state import AgentState
from utils.llm import get_llm, traceable, ACTIVE_PROVIDER
from utils.prompts import CRITIC_SYSTEM_PROMPT

# ── Config ────────────────────────────────────────────────────────────────────
QUALITY_THRESHOLD = int(os.getenv("QUALITY_THRESHOLD", "7"))
MAX_LOOPS         = int(os.getenv("MAX_RESEARCH_LOOPS", "3"))


@traceable(name="critic_agent")
def critic_node(state: AgentState) -> dict:
    """
    LangGraph node: Critic Agent.

    Reads:  state["topic"], state["sub_questions"], state["draft_report"],
            state["loop_count"]
    Writes: state["quality_score"], state["critique_notes"],
            state["final_report"] (only if approved)
    """
    loop = state.get("loop_count", 0)
    print(f"\n{'='*60}")
    print(f"[CRITIC] Evaluating report — after loop {loop}")
    print(f"[CRITIC] Provider: {ACTIVE_PROVIDER}")
    print(f"[CRITIC] Threshold: {QUALITY_THRESHOLD}/10  |  Max loops: {MAX_LOOPS}")
    print(f"{'='*60}")

    # ── Build LCEL chain ──────────────────────────────────────────────────
    prompt = ChatPromptTemplate.from_messages([
        ("system", CRITIC_SYSTEM_PROMPT),
        ("human",
         "ORIGINAL TOPIC:\n{topic}\n\n"
         "SUB-QUESTIONS THAT SHOULD BE COVERED:\n{sub_questions}\n\n"
         "DRAFT REPORT TO EVALUATE:\n{draft_report}\n\n"
         "Return your evaluation as JSON now."),
    ])

    # temperature=0.0 → fully deterministic. We want consistent scoring,
    # not creative variation. Same report should get the same score.
    chain = prompt | get_llm(temperature=0.0) | JsonOutputParser()

    result: dict = chain.invoke({
        "topic":         state["topic"],
        "sub_questions": "\n".join(f"  - {q}" for q in state["sub_questions"]),
        "draft_report":  state["draft_report"],
    })

    score: int = int(result.get("score", 0))
    notes: str = result.get("notes", "No notes provided.")

    print(f"\n[CRITIC] Score: {score}/10")
    print(f"[CRITIC] Notes: {notes}")

    # ── Build the state update ────────────────────────────────────────────
    updates = {
        "quality_score":  score,
        "critique_notes": notes,
    }

    # Finalise the report if it passes threshold OR we've hit the loop cap
    if score >= QUALITY_THRESHOLD:
        print(f"\n[CRITIC] ✓ Report APPROVED (score {score} >= threshold {QUALITY_THRESHOLD})")
        updates["final_report"] = state["draft_report"]

    elif loop >= MAX_LOOPS:
        print(f"\n[CRITIC] ⚠ Max loops ({MAX_LOOPS}) reached. Accepting report at score {score}.")
        updates["final_report"] = state["draft_report"]

    else:
        print(f"\n[CRITIC] ✗ Score {score} below threshold. Sending back for re-research.")

    return updates


# ── CONDITIONAL EDGE FUNCTION ─────────────────────────────────────────────────
def should_reresearch(state: AgentState) -> str:
    """
    LangGraph conditional edge: determines the next node after Critic.

    LangGraph calls this function AFTER critic_node completes.
    The returned string is matched against path_map in graph.py to
    determine which node runs next.

    Returns:
        "researcher" → loop back for another research + summarize + critique cycle
        END          → graph terminates, final_report is ready for the user
    """
    from langgraph.graph import END

    score      = state.get("quality_score", 0)
    loop_count = state.get("loop_count", 0)

    if score >= QUALITY_THRESHOLD or loop_count >= MAX_LOOPS:
        print(f"[ROUTER] → END  (score={score}, loops={loop_count})")
        return END
    else:
        print(f"[ROUTER] → researcher  (score={score} < {QUALITY_THRESHOLD}, loops={loop_count})")
        return "researcher"