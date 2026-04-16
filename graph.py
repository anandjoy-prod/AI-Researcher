"""
graph.py
════════════════════════════════════════════════════════════════════════════════
WHAT IS THIS FILE?
    This is the HEART of the project — where the multi-agent pipeline
    is assembled into a LangGraph StateGraph.

    Think of this file as the blueprint: it declares the nodes (agents),
    the edges (connections), and the routing rules (conditional logic).
    Once compiled, the graph is a runnable object you can invoke or stream.

LANGGRAPH CONCEPTS EXPLAINED:

    StateGraph(AgentState)
        Creates a graph where every node shares the same typed state object.
        The type annotation (AgentState) enables state validation and
        LangSmith's structured state display.

    add_node(name, function)
        Registers a Python function as a named node. The function signature
        must be: (state: AgentState) -> dict
        The dict return is merged into the shared state after the node runs.

    set_entry_point(name)
        Declares which node runs first when the graph is invoked.

    add_edge(source, target)
        A fixed, deterministic connection: after source runs, target ALWAYS runs.
        Used for: planner→researcher, researcher→summarizer, summarizer→critic.

    add_conditional_edges(source, path, path_map)
        A dynamic connection: after source runs, a routing function inspects
        the state and returns the name of the next node.
        Used for: critic → (researcher OR END) based on quality score.

    compile()
        Validates the graph (checks for dead ends, unreachable nodes) and
        returns a CompiledGraph — a Pregel-style executor ready to run.

    stream(initial_state)
        Runs the graph and yields a dict after EACH node completes.
        The dict key = node name, value = that node's state updates.
        This enables real-time progress visibility in the terminal.

THE FULL GRAPH TOPOLOGY:

    ┌─────────────┐
    │  planner    │  ← entry point
    └──────┬──────┘
           │ (always)
    ┌──────▼──────┐
    │  researcher │ ◄──────────────────────────┐
    └──────┬──────┘                            │
           │ (always)                          │
    ┌──────▼──────┐                            │
    │  summarizer │                            │
    └──────┬──────┘                            │
           │ (always)                          │
    ┌──────▼──────┐                            │
    │   critic    │ ──── score < 7 AND ────────┘
    └──────┬──────┘      loops < MAX
           │ score >= 7 OR loops >= MAX
    ┌──────▼──────┐
    │     END     │
    └─────────────┘
════════════════════════════════════════════════════════════════════════════════
"""

from langgraph.graph import StateGraph, END

from state import AgentState
from agents.planner    import planner_node
from agents.researcher import researcher_node
from agents.summarizer import summarizer_node
from agents.critic     import critic_node, should_reresearch


def build_research_graph():
    """
    Constructs and compiles the multi-agent research graph.

    Returns:
        CompiledGraph: Ready to be invoked with .invoke() or .stream().
        All runs are automatically traced in LangSmith when
        LANGCHAIN_TRACING_V2=true is set.
    """

    # ── 1. Create the graph with our typed state schema ───────────────────
    graph = StateGraph(AgentState)

    # ── 2. Register agent functions as nodes ──────────────────────────────
    # Each add_node call maps a string name to a Python function.
    # The string name is used in add_edge and add_conditional_edges.
    graph.add_node("planner",    planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("summarizer", summarizer_node)
    graph.add_node("critic",     critic_node)

    # ── 3. Set the entry point ────────────────────────────────────────────
    # The graph starts here every time it is invoked.
    graph.set_entry_point("planner")

    # ── 4. Add deterministic edges ────────────────────────────────────────
    # These connections always happen in this order, no conditions.
    graph.add_edge("planner",    "researcher")
    graph.add_edge("researcher", "summarizer")
    graph.add_edge("summarizer", "critic")

    # ── 5. Add the conditional edge (the quality-gate loop) ───────────────
    # After critic_node runs, LangGraph calls should_reresearch(state).
    # The return value is looked up in path_map to find the next node.
    #
    # path_map must be exhaustive — every possible return value of
    # should_reresearch must be a key in this dict.
    graph.add_conditional_edges(
        source="critic",
        path=should_reresearch,
        path_map={
            "researcher": "researcher",  # loop back
            END: END,                    # terminate
        },
    )

    # ── 6. Compile ────────────────────────────────────────────────────────
    # compile() validates the graph and returns a runnable Pregel executor.
    # It will raise an error if any node has no outgoing edge,
    # or if a path_map references a node that doesn't exist.
    compiled = graph.compile()
    print("[GRAPH] Research graph compiled successfully.")
    print(f"[GRAPH] Nodes: planner → researcher → summarizer → critic → (loop or END)")
    return compiled


# ── Module-level singleton ─────────────────────────────────────────────────────
# Built once when the module is first imported, reused for every run.
research_graph = build_research_graph()