"""
agents/planner.py
════════════════════════════════════════════════════════════════════════════════
WHAT IS THIS FILE?
    The Planner is the FIRST node in the LangGraph pipeline.
    Its only job: take the user's broad topic and decompose it into
    4–6 focused sub-questions that the Researcher will investigate.

LANGCHAIN CONCEPTS USED:
    ChatPromptTemplate.from_messages()
        Constructs a structured conversation with a system role (instructions)
        and a human role (the actual input). This is how you give the LLM
        a persona and task context before it sees user input.

    LCEL — LangChain Expression Language (the pipe | operator)
        prompt | llm | parser
        This is LangChain's composable chain syntax. Each component:
          prompt  → formats the template into a list of messages
          llm     → sends messages to the model, returns AIMessage
          parser  → extracts Python object from AIMessage content
        The result is a Runnable you can call with .invoke(), .stream(),
        or .batch() — all with automatic LangSmith tracing.

    JsonOutputParser
        Parses the LLM's text response as JSON and returns a Python object.
        Used here because the Planner is instructed to return a JSON array.

LANGGRAPH NODE CONTRACT:
    Every node function must:
      - Accept (state: AgentState) as its only argument.
      - Return a DICT with only the keys it wants to update.
      - NOT return the full state — LangGraph merges the dict automatically.

LANGSMITH:
    @traceable wraps this function in a named span inside the LangSmith trace.
    You'll see "planner_agent" as a separate span showing its input/output,
    nested inside the parent graph run.
════════════════════════════════════════════════════════════════════════════════
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from state import AgentState
from utils.llm import get_llm, traceable, ACTIVE_PROVIDER
from utils.prompts import PLANNER_SYSTEM_PROMPT


@traceable(name="planner_agent")
def planner_node(state: AgentState) -> dict:
    """
    LangGraph node: Planner Agent.

    Reads:  state["topic"]
    Writes: state["sub_questions"], state["loop_count"],
            state["research_findings"] (initialised to []),
            state["llm_provider_used"]
    """
    print(f"\n{'='*60}")
    print(f"[PLANNER] Decomposing topic: '{state['topic']}'")
    print(f"[PLANNER] Using provider: {ACTIVE_PROVIDER}")
    print(f"{'='*60}")

    # ── Build the LCEL chain ──────────────────────────────────────────────
    # Step 1: Create the prompt template.
    #   "system" message → gives the LLM its persona and rules
    #   "human"  message → the actual user input (topic)
    prompt = ChatPromptTemplate.from_messages([
        ("system", PLANNER_SYSTEM_PROMPT),
        ("human",  "Research topic: {topic}"),
    ])

    # Step 2: Get the LLM from our provider-agnostic factory.
    #   temperature=0.3 → slight variation but mostly focused output
    llm = get_llm(temperature=0.3)

    # Step 3: Parser converts the LLM's JSON string into a Python list.
    parser = JsonOutputParser()

    # Step 4: Chain them with LCEL pipe operator.
    #   Execution: prompt.invoke({"topic":...}) → messages
    #              llm.invoke(messages)          → AIMessage with JSON text
    #              parser.invoke(AIMessage)      → Python list
    chain = prompt | llm | parser

    # ── Invoke ────────────────────────────────────────────────────────────
    sub_questions: list[str] = chain.invoke({"topic": state["topic"]})

    print(f"\n[PLANNER] Generated {len(sub_questions)} sub-questions:")
    for i, q in enumerate(sub_questions, 1):
        print(f"  {i}. {q}")

    # ── Return only the keys we're updating ───────────────────────────────
    # LangGraph merges this dict into the shared AgentState.
    return {
        "sub_questions":      sub_questions,
        "research_findings":  [],    # initialise the accumulator
        "loop_count":         0,     # reset loop counter
        "llm_provider_used":  ACTIVE_PROVIDER,
    }