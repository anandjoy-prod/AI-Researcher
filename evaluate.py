"""
evaluate.py
════════════════════════════════════════════════════════════════════════════════
WHAT IS THIS FILE?
    Demonstrates LangSmith's evaluation (testing) capability.
    This is how you benchmark your agent pipeline offline — running it
    against a fixed set of inputs and measuring quality automatically.

WHY EVALUATION MATTERS (lead-level context):
    In production, you can't manually review every output. Evaluation lets you:
      1. Catch regressions when you change a prompt or upgrade a model.
      2. Compare providers: does GitHub/GPT-4o perform better than HuggingFace?
      3. Build confidence before deploying changes.
      4. Create a paper trail of model quality over time.

THE THREE-STEP PATTERN:
    1. Dataset   → fixed set of (input, expected_output) pairs in LangSmith.
    2. Evaluators → functions that score actual outputs against expectations.
    3. evaluate() → runs the pipeline on the dataset, collects scores, logs
                    everything to LangSmith as an "experiment".

CUSTOM EVALUATORS:
    coverage_evaluator  → checks if the report mentions expected keywords.
    length_evaluator    → checks if word count is within acceptable range.
    Built-in:
    LangChainStringEvaluator("conciseness") → LLM-as-judge for conciseness.

RUN WITH:
    python evaluate.py

VIEW RESULTS:
    https://smith.langchain.com → Datasets → research-assistant-eval-v1
════════════════════════════════════════════════════════════════════════════════
"""

import os
from dotenv import load_dotenv
from langsmith import Client
from langsmith.evaluation import evaluate, LangChainStringEvaluator

load_dotenv()

ls_client    = Client()
DATASET_NAME = "research-assistant-eval-v1"


# ── STEP 1: Create or load the evaluation dataset ─────────────────────────────
def create_or_get_dataset():
    """
    Creates the benchmark dataset in LangSmith if it doesn't exist yet.
    Each example has:
      inputs  → what the pipeline receives (the topic)
      outputs → what we expect to see (keywords, sections, etc.)
    """
    existing_names = [d.name for d in ls_client.list_datasets()]
    if DATASET_NAME in existing_names:
        print(f"[Eval] Dataset '{DATASET_NAME}' already exists. Reusing.")
        return ls_client.read_dataset(dataset_name=DATASET_NAME)

    dataset = ls_client.create_dataset(
        DATASET_NAME,
        description="Benchmark topics for the AI Research Assistant pipeline",
    )

    # Each example: inputs (topic) + reference outputs (what to check for)
    examples = [
        {
            "inputs":  {"topic": "The role of transformer models in modern NLP"},
            "outputs": {"expected_keywords": ["attention", "BERT", "GPT", "fine-tuning"]},
        },
        {
            "inputs":  {"topic": "Climate change mitigation strategies in 2024"},
            "outputs": {"expected_keywords": ["carbon capture", "renewable", "emissions", "policy"]},
        },
        {
            "inputs":  {"topic": "Advances in protein structure prediction"},
            "outputs": {"expected_keywords": ["AlphaFold", "drug discovery", "amino acid", "DeepMind"]},
        },
        {
            "inputs":  {"topic": "The impact of large language models on software development"},
            "outputs": {"expected_keywords": ["Copilot", "code generation", "testing", "productivity"]},
        },
    ]

    for ex in examples:
        ls_client.create_example(
            inputs=ex["inputs"],
            outputs=ex["outputs"],
            dataset_id=dataset.id,
        )

    print(f"[Eval] Created dataset '{DATASET_NAME}' with {len(examples)} examples.")
    return dataset


# ── STEP 2: Define the target function ────────────────────────────────────────
def research_pipeline_target(inputs: dict) -> dict:
    """
    The function LangSmith calls for each dataset example.
    Must accept a dict matching the dataset's input keys.
    Must return a dict — LangSmith passes this to evaluators as the 'prediction'.
    """
    from graph import research_graph
    from state import AgentState
    from utils.llm import ACTIVE_PROVIDER

    topic = inputs["topic"]
    print(f"\n[Eval] Running pipeline for: '{topic}'")

    initial_state: AgentState = {
        "topic":             topic,
        "sub_questions":     [],
        "research_findings": [],
        "draft_report":      "",
        "quality_score":     0,
        "critique_notes":    "",
        "loop_count":        0,
        "final_report":      None,
        "llm_provider_used": ACTIVE_PROVIDER,
    }

    final_report = ""
    final_score  = 0

    for event in research_graph.stream(initial_state):
        node_name   = list(event.keys())[0]
        node_output = event[node_name]
        if node_name == "critic" and node_output.get("final_report"):
            final_report = node_output["final_report"]
            final_score  = node_output.get("quality_score", 0)

    return {
        "output":       final_report,
        "critic_score": final_score,
    }


# ── STEP 3: Define evaluators ─────────────────────────────────────────────────

def coverage_evaluator(run, example) -> dict:
    """
    Checks whether the report covers expected keywords.
    Returns a score from 0.0 (no keywords found) to 1.0 (all found).
    """
    report:    str       = (run.outputs or {}).get("output", "").lower()
    keywords:  list[str] = (example.outputs or {}).get("expected_keywords", [])

    if not keywords:
        return {"key": "keyword_coverage", "score": 1.0}

    hits  = sum(1 for kw in keywords if kw.lower() in report)
    score = round(hits / len(keywords), 2)
    return {"key": "keyword_coverage", "score": score}


def length_evaluator(run, example) -> dict:
    """
    Checks that the report is within the expected word count (400–1000 words).
    Returns 1.0 if in range, 0.0 if too short or too long.
    """
    report:      str = (run.outputs or {}).get("output", "")
    word_count:  int = len(report.split())
    in_range:   bool = 400 <= word_count <= 1000
    return {"key": "length_ok", "score": 1.0 if in_range else 0.0}


def critic_score_evaluator(run, example) -> dict:
    """
    Passes through the Critic agent's own score as a LangSmith metric.
    Useful for tracking how the agent self-evaluates over time.
    """
    score = (run.outputs or {}).get("critic_score", 0)
    return {"key": "critic_self_score", "score": score / 10.0}  # normalise to 0–1


# LangChain built-in LLM-as-judge evaluator for conciseness
conciseness_evaluator = LangChainStringEvaluator(
    "conciseness",
    prepare_data=lambda run, example: {
        "prediction": (run.outputs or {}).get("output", ""),
        "input":      (example.inputs or {}).get("topic", ""),
    },
)


# ── STEP 4: Run the evaluation ────────────────────────────────────────────────
if __name__ == "__main__":
    print("[Eval] Setting up dataset...")
    create_or_get_dataset()

    print("[Eval] Starting evaluation run (this invokes the full pipeline per example)...")
    results = evaluate(
        research_pipeline_target,
        data=DATASET_NAME,
        evaluators=[
            coverage_evaluator,
            length_evaluator,
            critic_score_evaluator,
            conciseness_evaluator,
        ],
        experiment_prefix="research-assistant",
        metadata={
            "provider": os.getenv("LLM_PROVIDER", "auto"),
            "version":  "2.0",
        },
    )

    print("\n[Eval] ✓ Evaluation complete!")
    print(f"[Eval] View results: https://smith.langchain.com → Datasets → {DATASET_NAME}")