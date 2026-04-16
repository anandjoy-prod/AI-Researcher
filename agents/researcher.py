"""
agents/researcher.py
════════════════════════════════════════════════════════════════════════════════
WHAT IS THIS FILE?
    The Researcher is the SECOND node — and the only one that calls external
    APIs. It uses a ReAct agent to decide which tools to use for each
    sub-question, then gathers and returns the raw findings.

LANGCHAIN CONCEPTS USED:
    create_react_agent(llm, tools, prompt)
        Builds a ReAct (Reasoning + Acting) agent. ReAct is a prompting
        pattern where the LLM alternates between:
          Thought  → "I need to search for X to answer question Y"
          Action   → calls tavily_search(query="X")
          Observation → reads the tool's output
          ... repeats until it has enough info ...
          Final Answer → returns consolidated findings

    AgentExecutor
        The runtime loop that drives the ReAct agent. It:
          1. Calls the LLM to get a Thought + Action.
          2. Executes the chosen tool.
          3. Feeds the tool output back to the LLM as an Observation.
          4. Repeats until the LLM outputs a Final Answer.
          5. Returns the Final Answer.
        max_iterations=12 prevents infinite tool-calling loops.

    PromptTemplate (for ReAct)
        ReAct agents need a specific template with these variables:
          {tools}           → list of tool descriptions for the LLM to read
          {tool_names}      → comma-separated tool names
          {input}           → the sub-questions to research
          {agent_scratchpad}→ the Thought/Action/Observation history

LANGSMITH:
    AgentExecutor produces the richest LangSmith traces in this project.
    You'll see every Thought, every tool call with its input/output,
    every Observation, and the final answer — all nested in one timeline.
    This makes debugging bad tool choices or wrong queries very easy.

LOOP BEHAVIOUR:
    When the Critic sends the graph back here for a second loop, this node
    receives critique_notes describing what was missing. The agent prompt
    includes these notes so the LLM knows to fill those specific gaps.
    research_findings uses operator.add (see state.py), so new findings
    from loop 2 are APPENDED to loop 1's findings — not lost.
════════════════════════════════════════════════════════════════════════════════
"""

from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate
from langchain.agents import create_openai_tools_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.utils import print_text
from typing import Any

from state import AgentState
from utils.llm import get_llm, traceable, ACTIVE_PROVIDER
from utils.prompts import RESEARCHER_SYSTEM_PROMPT
from tools.search_tools import RESEARCH_TOOLS


class FixedStdOutCallbackHandler(BaseCallbackHandler):
    """A fixed version of StdOutCallbackHandler that handles None serialized."""
    def on_chain_start(self, serialized: dict, inputs: dict, **kwargs) -> None:
        if serialized:
            class_name = serialized.get("name", serialized.get("id", ["<unknown>"])[-1])
            print(f"\n\n\033[1m> Entering new {class_name} chain...\033[0m")

    def on_chain_end(self, outputs: dict, **kwargs) -> None:
        print("\n\033[1m> Finished chain.\033[0m")

    def on_agent_action(self, action, **kwargs) -> Any:
        print_text(action.log, color="blue")

    def on_tool_end(self, output: Any, observation_prefix: str = None, llm_prefix: str = None, **kwargs) -> None:
        output = str(output)
        if observation_prefix: print_text(f"\n{observation_prefix}")
        print_text(output, color="green")
        if llm_prefix: print_text(f"\n{llm_prefix}")

    def on_agent_finish(self, finish, **kwargs) -> None:
        print_text(finish.log, color="blue", end="\n")


# ── ReAct prompt template ─────────────────────────────────────────────────────
# This specific format is required by create_react_agent.
# The {agent_scratchpad} placeholder is where LangChain injects the
# Thought/Action/Observation history between LLM calls.
REACT_PROMPT_TEMPLATE = (
    RESEARCHER_SYSTEM_PROMPT
    + """

Available tools:
{tools}

Tool names: {tool_names}

Use the following format:
Thought: you should always think about what to do
Action: the action to take, should be EXACTLY one of [{tool_names}] (No parentheses or quotes)
Action Input: the EXACT input string to the action (No parentheses or quotes)
Observation: the result of the action
... (this Thought/Action/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original sub-questions

IMPORTANT: DO NOT use function-call syntax (e.g. Action: tool_name("input")).
ALWAYS use the EXACT format:
Action: tool_name
Action Input: your query string here

Previous critique notes (if this is a re-research loop):
{critique_notes}

Sub-questions to research:
{input}

Instructions:
- Use tools to gather evidence for each sub-question.
- Think step by step before choosing a tool.
- When you have enough evidence for all questions, write your Final Answer
  as a bullet-point list with source citations.

{agent_scratchpad}"""
)

REACT_PROMPT = PromptTemplate.from_template(REACT_PROMPT_TEMPLATE)


@traceable(name="researcher_agent")
def researcher_node(state: AgentState) -> dict:
    """
    LangGraph node: Researcher Agent.

    Reads:  state["sub_questions"], state["critique_notes"], state["loop_count"]
    Writes: state["research_findings"] (APPENDED via operator.add),
            state["loop_count"] (incremented)
    """
    loop = state.get("loop_count", 0)
    print(f"\n{'='*60}")
    print(f"[RESEARCHER] Starting research — Loop {loop + 1}")
    print(f"[RESEARCHER] Provider: {ACTIVE_PROVIDER}")
    print(f"[RESEARCHER] Sub-questions: {len(state['sub_questions'])}")
    print(f"{'='*60}")

    # ── Build the ReAct agent ─────────────────────────────────────────────
    # temperature=0.1 → very low randomness for factual retrieval tasks
    llm = get_llm(temperature=0.1)

    # create_react_agent binds the LLM, tools, and ReAct prompt together.
    # The resulting agent knows: "I have these tools. I should think about
    # which one to use and call it with an appropriate query."
    agent = create_react_agent(
        llm=llm,
        tools=RESEARCH_TOOLS,
        prompt=REACT_PROMPT,
    )

    # AgentExecutor is the loop runner for the ReAct agent.
    executor = AgentExecutor(
        agent=agent,
        tools=RESEARCH_TOOLS,
        verbose=False,               # custom callback handles printing
        callbacks=[FixedStdOutCallbackHandler()],
        max_iterations=10,          # safety cap: max 10 tool calls per run
        handle_parsing_errors=True, # if LLM output can't be parsed, retry
        return_intermediate_steps=False,
    )

    # ── Format sub-questions as input string ──────────────────────────────
    questions_text = "\n".join(
        f"{i}. {q}" for i, q in enumerate(state["sub_questions"], 1)
    )

    # ── Run the agent ─────────────────────────────────────────────────────
    result = executor.invoke({
        "input": questions_text,
        "critique_notes": state.get("critique_notes", "No previous critique — this is the first research pass."),
    })

    raw_output: str = result.get("output", "")

    # ── Parse bullet points from the agent's final answer ─────────────────
    findings = [
        line.strip()
        for line in raw_output.splitlines()
        if line.strip() and (
            line.strip().startswith("•")
            or line.strip().startswith("-")
            or line.strip().startswith("*")
        )
    ]

    # Fallback: if no bullets found, treat the whole output as one finding
    if not findings:
        findings = [raw_output.strip()] if raw_output.strip() else ["No findings returned."]

    print(f"\n[RESEARCHER] Collected {len(findings)} findings in loop {loop + 1}.")

    # ── Return state updates ──────────────────────────────────────────────
    # research_findings uses operator.add in state.py, so returning a list
    # here APPENDS to whatever was already there from previous loops.
    return {
        "research_findings": findings,
        "loop_count": loop + 1,
    }