# 🔬 AI Research Assistant — Multi-Agent Pipeline

> **A production-grade multi-agent system** built with LangChain + LangGraph + LangSmith.
> Supports **three LLM providers**: GitHub Models, OpenAI, and HuggingFace (as backup).
> Every agent step is fully traced and observable in LangSmith.

---

## 📌 Table of Contents

1. [What This Project Does](#-what-this-project-does)
2. [Architecture](#-architecture)
3. [Tech Stack](#-tech-stack)
4. [Project Structure](#-project-structure)
5. [File-by-File Explanation](#-file-by-file-explanation)
6. [LLM Providers — GitHub, OpenAI, HuggingFace](#-llm-providers)
7. [Quick Start](#-quick-start)
8. [How LangChain is Used](#-how-langchain-is-used)
9. [How LangGraph is Used](#-how-langgraph-is-used)
10. [How LangSmith is Used](#-how-langsmith-is-used)
11. [Running Tests](#-running-tests)
12. [Evaluation with LangSmith](#-evaluation-with-langsmith)
13. [Key Concepts Glossary](#-key-concepts-glossary)

---

## 🎯 What This Project Does

You give it a research topic. It:

1. **Plans** — breaks the topic into 4–6 focused sub-questions
2. **Researches** — searches the web (Tavily), Wikipedia, and ArXiv to gather evidence
3. **Summarises** — synthesises all findings into a structured markdown report
4. **Critiques** — evaluates the report quality (score 1–10); if below 7, loops back to step 2
5. **Delivers** — saves the final approved report to a `.md` file

```
$ python main.py --topic "Impact of LLMs on software engineering"

[Planner]    → 5 sub-questions generated
[Researcher] → 18 findings from Tavily, Wikipedia, ArXiv
[Summarizer] → 720-word report drafted
[Critic]     → Score: 6/10 — "Missing recent statistics on adoption rates"
[Researcher] → 9 more findings (targeted at the gap)
[Summarizer] → Updated report
[Critic]     → Score: 8/10 ✓ Approved

Report saved → report_impact_of_llms_20241201_143022.md
```

---

## 🏗️ Architecture

```
                        ┌─────────────────────────────────┐
                        │   LangSmith Observability Layer  │
                        │  (traces every node + LLM call)  │
                        └─────────────────────────────────┘

User Input
    │
    ▼
┌───────────┐     ┌─────────────┐     ┌─────────────┐     ┌──────────┐
│  Planner  │────▶│  Researcher │────▶│  Summarizer │────▶│  Critic  │
│           │     │             │     │             │     │          │
│ Breaks    │     │ Calls:      │     │ Synthesises │     │ Scores   │
│ topic     │     │ - Tavily    │     │ findings    │     │ 1–10     │
│ into 4–6  │     │ - Wikipedia │     │ into a      │     │          │
│ questions │     │ - ArXiv     │     │ report      │     │          │
└───────────┘     └─────────────┘     └─────────────┘     └──┬───────┘
                        ▲                                     │
                        │                             score < 7 AND
                        │                             loops < MAX
                        └─────────────────────────────────────┘
                                   re-research loop

                                                              │ score >= 7
                                                              │ OR loops >= MAX
                                                              ▼
                                                        Final Report
                                                        (saved to .md)
```

---

## 🧰 Tech Stack

| Layer | Technology | Version | Role |
|-------|-----------|---------|------|
| LLM (primary) | GitHub Models / OpenAI | GPT-4o | Core reasoning for all agents |
| LLM (backup) | HuggingFace Inference API | Mistral-7B | Free-tier fallback |
| Orchestration | **LangGraph** | ≥0.1.0 | Stateful multi-agent graph with loops |
| Chains & Tools | **LangChain** | ≥0.2.0 | LCEL chains, ReAct agents, tool use |
| Observability | **LangSmith** | ≥0.1.0 | Tracing, evaluation, debugging |
| Web Search | Tavily API | ≥0.3.0 | Real-time web search |
| Reference | Wikipedia API | ≥1.4.0 | Encyclopedic knowledge |
| Academic | ArXiv API | ≥2.1.0 | Research papers |
| Terminal UI | Rich | ≥13.0.0 | Formatted progress display |

---

## 📁 Project Structure

```
ai-research-assistant/
│
├── main.py                   # CLI entry point — streams graph, shows progress
├── graph.py                  # LangGraph StateGraph definition (THE CORE FILE)
├── state.py                  # Shared AgentState TypedDict
├── evaluate.py               # LangSmith offline evaluation script
│
├── agents/
│   ├── planner.py            # Node 1: breaks topic into sub-questions (LCEL chain)
│   ├── researcher.py         # Node 2: calls tools to gather evidence (ReAct agent)
│   ├── summarizer.py         # Node 3: synthesises findings into report (LCEL chain)
│   └── critic.py             # Node 4: scores report + conditional routing logic
│
├── tools/
│   └── search_tools.py       # @tool definitions: tavily, wikipedia, arxiv
│
├── utils/
│   ├── llm.py                # Multi-provider LLM factory (GitHub/OpenAI/HuggingFace)
│   └── prompts.py            # All system prompts centralised in one place
│
├── tests/
│   └── test_agents.py        # Unit tests for routing, state, graph, tools
│
├── requirements.txt
├── .env.example
└── README.md
```

---

## 📖 File-by-File Explanation

### `state.py` — The Shared Whiteboard
Defines `AgentState`, a `TypedDict` that every agent reads from and writes to.
The critical concept here is the `Annotated` reducer on `research_findings`:

```python
research_findings: Annotated[list[str], operator.add]
```

This tells LangGraph to **append** new findings across loops instead of replacing
them. After 2 research loops, you have findings from both loops combined.
All other fields use the default "last write wins" behaviour.

---

### `utils/llm.py` — The Provider Factory
The single source of truth for LLM creation. All three providers (GitHub Models,
OpenAI, HuggingFace) are OpenAI-API-compatible, so the same `ChatOpenAI` class
handles all three — only `base_url` and `api_key` change:

```python
# GitHub Models
ChatOpenAI(model="gpt-4o", base_url="https://models.inference.ai.azure.com", api_key=GITHUB_TOKEN)

# HuggingFace
ChatOpenAI(model="mistralai/Mistral-7B-Instruct-v0.3", base_url="https://api-inference.huggingface.co/v1", api_key=HF_TOKEN)

# OpenAI
ChatOpenAI(model="gpt-4o")  # uses OPENAI_API_KEY from env automatically
```

Changing providers is a one-line `.env` change. Zero code changes.

---

### `utils/prompts.py` — Prompt Engineering
All system prompts live here, never inside agent logic. This enables:
- Git-tracked prompt history
- A/B testing prompts independently from code
- Non-engineers editing prompts without touching logic

---

### `tools/search_tools.py` — LangChain Tool Use
Defines three tools using the `@tool` decorator. The docstring becomes the
tool's description — the LLM reads it to decide when to use each tool:

```python
@tool
def tavily_search(query: str) -> str:
    """Real-time web search. Use for current events and recent statistics."""
    ...
```

---

### `agents/planner.py` — LCEL Chain
Demonstrates the **LangChain Expression Language (LCEL)** pipe syntax:

```python
chain = prompt | llm | parser
result = chain.invoke({"topic": "..."})
```

Each `|` connects a Runnable. LangChain handles the data flow automatically,
and each step is traced individually in LangSmith.

---

### `agents/researcher.py` — ReAct Agent
Demonstrates `create_react_agent` + `AgentExecutor`. The ReAct pattern:

```
Thought: I need to search for recent statistics on X
Action: tavily_search("X statistics 2024")
Observation: [search results]
Thought: Good. Now I need background on X
Action: wikipedia_search("X")
Observation: [article]
Final Answer: • Finding 1... • Finding 2...
```

The agent decides autonomously which tools to call and in what order.

---

### `agents/summarizer.py` — Simple LCEL Chain
Uses `StrOutputParser` to extract plain text from the LLM response.
Temperature is set to 0.5 (higher than other agents) to produce more
varied, readable prose in the report.

---

### `agents/critic.py` — Structured Output + Routing
Uses `JsonOutputParser` to get a structured `{"score": int, "notes": str}`
response. Also contains `should_reresearch()` — the conditional edge
function that LangGraph calls to decide the next node.

---

### `graph.py` — LangGraph Assembly
The most important file in the project. Assembles the graph:

```python
graph.add_node("planner",    planner_node)
graph.add_node("researcher", researcher_node)
graph.add_node("summarizer", summarizer_node)
graph.add_node("critic",     critic_node)

graph.set_entry_point("planner")
graph.add_edge("planner",    "researcher")
graph.add_edge("researcher", "summarizer")
graph.add_edge("summarizer", "critic")
graph.add_conditional_edges("critic", should_reresearch, {"researcher": "researcher", END: END})

return graph.compile()
```

---

## 🤖 LLM Providers

### Priority & Auto-Detection
```
If LLM_PROVIDER is set → use that provider
Otherwise auto-detect:
  GITHUB_TOKEN present?        → use GitHub Models
  OPENAI_API_KEY present?      → use OpenAI
  HUGGINGFACE_API_KEY present? → use HuggingFace
  None?                        → raise error
```

### GitHub Models (Recommended — Free)
```env
LLM_PROVIDER=github
GITHUB_TOKEN=ghp_...
GITHUB_MODEL=gpt-4o
```

**Available models:**

| Model | Speed | Quality | Notes |
|-------|-------|---------|-------|
| `gpt-4o` | Medium | ⭐⭐⭐⭐⭐ | Default. Best for research. |
| `gpt-4o-mini` | Fast | ⭐⭐⭐⭐ | Good for testing/iteration. |
| `Meta-Llama-3.1-70B-Instruct` | Medium | ⭐⭐⭐⭐ | Open-source. Strong. |
| `Meta-Llama-3.1-405B-Instruct` | Slow | ⭐⭐⭐⭐⭐ | Open-source. Best quality. |
| `Mistral-large` | Medium | ⭐⭐⭐⭐ | Excellent reasoning. |

### OpenAI Direct
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o
```

### HuggingFace (Free Backup)
```env
LLM_PROVIDER=huggingface
HUGGINGFACE_API_KEY=hf_...
HF_MODEL=mistralai/Mistral-7B-Instruct-v0.3
```

**Recommended HuggingFace models:**

| Model | Notes |
|-------|-------|
| `mistralai/Mistral-7B-Instruct-v0.3` | Fast, good quality (default) |
| `mistralai/Mixtral-8x7B-Instruct-v0.1` | Larger, better reasoning |
| `HuggingFaceH4/zephyr-7b-beta` | Well instruction-tuned |

> ⚠️ HuggingFace free tier has rate limits. If you hit them, wait a minute
> or upgrade to a paid plan for production use.

---

## 🚀 Quick Start

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/ai-research-assistant
cd ai-research-assistant
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Open .env and fill in your keys (see LLM Providers section above)
```

**Minimum setup (GitHub Models + LangSmith + Tavily):**
```env
LLM_PROVIDER=github
GITHUB_TOKEN=ghp_...
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=ls__...
LANGCHAIN_PROJECT=ai-research-assistant
TAVILY_API_KEY=tvly-...
```

### 3. Run

```bash
# Basic usage
python main.py --topic "Impact of LLMs on software engineering"

# Custom output file
python main.py --topic "Quantum computing" --output quantum_report.md

# Don't save to disk (just print)
python main.py --topic "CRISPR advances" --no-save

# Use HuggingFace backup
LLM_PROVIDER=huggingface python main.py --topic "Transformer models"
```

### 4. View traces in LangSmith

Open [smith.langchain.com](https://smith.langchain.com) → your project → see the full
trace tree: every agent node, every LLM call, every tool call, with inputs/outputs
and latency.

---

## 🔗 How LangChain is Used

| Concept | Where | What it does |
|---------|-------|-------------|
| `ChatPromptTemplate` | All agents | Structures system + human messages |
| `LCEL \|` pipe operator | planner, summarizer | Chains prompt → llm → parser |
| `JsonOutputParser` | planner, critic | Parses LLM output as Python dict/list |
| `StrOutputParser` | summarizer | Extracts plain text from AIMessage |
| `@tool` decorator | search_tools.py | Converts function into agent-callable tool |
| `create_react_agent` | researcher | Builds ReAct agent with tool-use loop |
| `AgentExecutor` | researcher | Runs the Thought→Action→Observation loop |
| `TavilySearchResults` | search_tools.py | Pre-built web search integration |
| `WikipediaAPIWrapper` | search_tools.py | Pre-built Wikipedia integration |
| `ArxivAPIWrapper` | search_tools.py | Pre-built ArXiv paper search |

---

## 🕸️ How LangGraph is Used

| Concept | Where | What it does |
|---------|-------|-------------|
| `StateGraph(AgentState)` | graph.py | Creates typed shared-state graph |
| `add_node()` | graph.py | Registers agent functions as graph nodes |
| `set_entry_point()` | graph.py | Declares first node to run |
| `add_edge()` | graph.py | Fixed connections between nodes |
| `add_conditional_edges()` | graph.py | Dynamic routing based on state |
| `compile()` | graph.py | Validates and locks the graph |
| `stream()` | main.py | Runs graph, yields state per node |
| `Annotated[..., operator.add]` | state.py | Accumulates lists across loops |
| `END` | critic.py | Signals graph termination |

---

## 🔍 How LangSmith is Used

| Feature | How |
|---------|-----|
| **Auto-tracing** | Set `LANGCHAIN_TRACING_V2=true` — zero code changes |
| **Project grouping** | Set `LANGCHAIN_PROJECT=ai-research-assistant` |
| **Named spans** | `@traceable(name="planner_agent")` on each node function |
| **Provider tagging** | `metadata={"provider": ACTIVE_PROVIDER}` on every LLM call |
| **Datasets** | `evaluate.py` creates benchmark datasets in LangSmith UI |
| **Evaluators** | Custom Python functions score outputs (coverage, length) |
| **Experiments** | `evaluate()` runs the pipeline on datasets, logs scores |

**What you see in LangSmith:**
```
Run: "Quantum computing research"
├── planner_agent            [234ms]  ← LCEL chain span
│   ├── ChatOpenAI           [201ms]  ← LLM call with prompt/response
├── researcher_agent         [8.2s]   ← ReAct agent span
│   ├── AgentExecutor
│   │   ├── tavily_search()  [412ms]  ← tool call: input + output
│   │   ├── wikipedia_search()[180ms]
│   │   └── arxiv_search()   [290ms]
├── summarizer_agent         [3.1s]
│   └── ChatOpenAI           [2.9s]
└── critic_agent             [1.4s]
    └── ChatOpenAI           [1.2s]
```

---

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run only routing tests
pytest tests/ -v -k "routing"

# Run only state tests
pytest tests/ -v -k "State"

# Run with coverage
pip install pytest-cov
pytest tests/ --cov=. --cov-report=html
```

**Test coverage:**
- `AgentState` TypedDict field validation
- `should_reresearch()` routing for all cases
- Loop safety cap at `MAX_RESEARCH_LOOPS`
- Graph compilation without errors
- Provider factory returns valid strings
- All prompts are non-empty and mention JSON where required
- All tools are callable and have descriptions

---

## 📊 Evaluation with LangSmith

```bash
python evaluate.py
```

This script:
1. Creates a 4-example dataset in LangSmith (if not already there)
2. Runs the full pipeline on each example
3. Scores each output with 4 evaluators:
   - `keyword_coverage` — does the report mention expected keywords? (0.0–1.0)
   - `length_ok` — is it 400–1000 words? (0 or 1)
   - `critic_self_score` — the Critic agent's own rating, normalised (0.0–1.0)
   - `conciseness` — LLM-as-judge scoring (built-in LangSmith evaluator)
4. Logs everything to LangSmith as an experiment

View at: `https://smith.langchain.com` → Datasets → `research-assistant-eval-v1`

---

## 📚 Key Concepts Glossary

| Term | Explanation |
|------|-------------|
| **StateGraph** | LangGraph's core abstraction. A graph where every node shares one typed state object. |
| **AgentState** | The TypedDict that all nodes read from and write to — the pipeline's "whiteboard". |
| **Annotated reducer** | `Annotated[list[str], operator.add]` — tells LangGraph to accumulate lists instead of replacing them. |
| **LCEL** | LangChain Expression Language. The `\|` pipe syntax for composing chains: `prompt \| llm \| parser`. |
| **ReAct** | Reasoning + Acting. A prompting pattern where the LLM alternates between thinking and calling tools. |
| **Conditional edge** | A LangGraph edge where a routing function inspects state and returns the next node's name. |
| **@tool** | LangChain decorator that converts a Python function into a tool an agent can call. |
| **@traceable** | LangSmith decorator that adds a named span to the trace for a custom function. |
| **LANGCHAIN_TRACING_V2** | Environment variable that activates LangSmith auto-tracing for all LangChain calls. |
| **AgentExecutor** | The runtime loop for ReAct agents: Think → Act → Observe → repeat → Final Answer. |
| **stream()** | LangGraph method that runs the graph and yields state updates after each node finishes. |
| **END** | LangGraph sentinel value returned by a conditional edge function to terminate the graph. |

---

## 🤝 Contributing

```bash
# Fork, clone, create a branch
git checkout -b feat/your-feature

# Install dev dependencies
pip install -r requirements.txt pytest-cov

# Make changes, add tests
pytest tests/ -v

# Commit with conventional commits
git commit -m "feat: add PDF export for final report"
git push origin feat/your-feature
# Open a Pull Request
```

---

## 📄 License

MIT — free to use, modify, and distribute.

---

*Built as a lead-level demonstration of LangChain + LangGraph + LangSmith.*
*Provider-agnostic: GitHub Models (default) · OpenAI · HuggingFace (backup).*
