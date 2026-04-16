"""
utils/llm.py
════════════════════════════════════════════════════════════════════════════════
WHAT IS THIS FILE?
    The single factory for creating LLM instances across the entire project.
    Every agent calls get_llm() — none of them know or care which provider
    is actually running underneath.

THREE PROVIDERS (priority order):
    1. GitHub Models  (LLM_PROVIDER=github)
       ↳ OpenAI-compatible API via your GitHub Personal Access Token.
         Free tier included with GitHub account. No credit card needed.
         Endpoint: https://models.inference.ai.azure.com

    2. OpenAI Direct  (LLM_PROVIDER=openai)
       ↳ Standard OpenAI API. Requires paid account + API key.

    3. HuggingFace    (LLM_PROVIDER=huggingface)  ← BACKUP
       ↳ Uses HuggingFace Inference API (serverless).
         Many models are free on the free tier (e.g. Mistral-7B).
         Falls back automatically if GitHub/OpenAI keys are missing.

AUTOMATIC FALLBACK CHAIN:
    If LLM_PROVIDER is not set, the code tries in order:
      GitHub (GITHUB_TOKEN present?) → OpenAI (OPENAI_API_KEY present?)
      → HuggingFace (HUGGINGFACE_API_KEY present?) → raise error

WHY ONE FILE?
    Swapping providers, upgrading model versions, or changing temperature
    defaults all happen here. None of the 4 agent files need to change.
    This is the Dependency Inversion principle applied to LLM access.

LANGSMITH INTEGRATION:
    LangSmith tracing is activated purely via environment variables:
      LANGCHAIN_TRACING_V2=true   → enable tracing
      LANGCHAIN_PROJECT=...       → group runs in one project
    No code changes needed — LangChain hooks into these automatically.
    The provider name is tagged on every run for filtering in the UI.
════════════════════════════════════════════════════════════════════════════════
"""

import os
from dotenv import load_dotenv
from typing import Any
from langchain_openai import ChatOpenAI
from langsmith import traceable

load_dotenv(override=True)

# ── Read provider preference ───────────────────────────────────────────────────
_PROVIDER_PREF = os.getenv("LLM_PROVIDER", "").lower()

# ── GitHub Models config ──────────────────────────────────────────────────────
GITHUB_TOKEN     = os.getenv("GITHUB_TOKEN", "")
GITHUB_MODEL     = os.getenv("GITHUB_MODEL", "gpt-4o")
GITHUB_ENDPOINT  = "https://models.inference.ai.azure.com"

# ── OpenAI config ─────────────────────────────────────────────────────────────
OPENAI_KEY       = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL     = os.getenv("OPENAI_MODEL", "gpt-4o")

# ── HuggingFace config ────────────────────────────────────────────────────────
# HuggingFace Router is OpenAI-compatible via:
#   https://router.huggingface.co/v1
# The free tier supports many models. Recommended backup models:
#   meta-llama/Llama-3.1-8B-Instruct
#   mistralai/Mistral-7B-Instruct-v0.3   (check compatibility)
HF_TOKEN         = os.getenv("HUGGINGFACE_API_KEY", "")
HF_MODEL         = os.getenv("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
HF_ENDPOINT      = "https://router.huggingface.co/v1"

# ── Determine active provider (auto-detect if not explicitly set) ──────────────
def _resolve_provider() -> str:
    """
    Determines which provider to use.
    Explicit LLM_PROVIDER env var wins. Otherwise auto-detects from keys.
    """
    if _PROVIDER_PREF in ("github", "openai", "huggingface"):
        return _PROVIDER_PREF

    # Auto-detect: try in priority order
    if GITHUB_TOKEN:
        return "github"
    if OPENAI_KEY:
        return "openai"
    if HF_TOKEN:
        return "huggingface"

    raise EnvironmentError(
        "No LLM provider configured!\n"
        "Set at least one of: GITHUB_TOKEN, OPENAI_API_KEY, HUGGINGFACE_API_KEY\n"
        "Or set LLM_PROVIDER=github|openai|huggingface explicitly.\n"
        "Copy .env.example → .env and fill in your keys."
    )

ACTIVE_PROVIDER = _resolve_provider()


def get_llm(temperature: float = 0.3) -> Any:
    """
    Returns a ChatOpenAI instance pointed at the active provider,
    with an automatic fallback to HuggingFace if available.

    Args:
        temperature: Controls randomness (0.0 deterministic, 1.0 creative).

    Returns:
        A LangChain Runnable (either ChatOpenAI or RunnableWithFallbacks).
    """
    # Metadata is attached to every LangSmith run for filtering
    metadata = {
        "provider": ACTIVE_PROVIDER,
        "project": os.getenv("LANGCHAIN_PROJECT", "ai-research-assistant"),
    }

    # 1. Create the Primary LLM
    if ACTIVE_PROVIDER == "github":
        if not GITHUB_TOKEN:
            raise EnvironmentError("LLM_PROVIDER=github but GITHUB_TOKEN is not set.")
        primary_llm = ChatOpenAI(
            model=GITHUB_MODEL,
            base_url=GITHUB_ENDPOINT,
            api_key=GITHUB_TOKEN,
            temperature=temperature,
            metadata=metadata,
            max_retries=2,
        )

    elif ACTIVE_PROVIDER == "openai":
        if not OPENAI_KEY:
            raise EnvironmentError("LLM_PROVIDER=openai but OPENAI_API_KEY is not set.")
        primary_llm = ChatOpenAI(
            model=OPENAI_MODEL,
            temperature=temperature,
            metadata=metadata,
            max_retries=2,
        )

    elif ACTIVE_PROVIDER == "huggingface":
        if not HF_TOKEN:
            raise EnvironmentError("LLM_PROVIDER=huggingface but HUGGINGFACE_API_KEY is not set.")
        return ChatOpenAI(
            model=HF_MODEL,
            base_url=HF_ENDPOINT,
            api_key=HF_TOKEN,
            temperature=temperature,
            metadata=metadata,
        )
    else:
        raise ValueError(f"Unknown provider: {ACTIVE_PROVIDER}")

    # 2. Add HuggingFace as a Fallback if it's not already the primary
    if HF_TOKEN:
        fallback_llm = ChatOpenAI(
            model=HF_MODEL,
            base_url=HF_ENDPOINT,
            api_key=HF_TOKEN,
            temperature=temperature,
            metadata={**metadata, "provider": "huggingface", "is_fallback": True},
        )
        # with_fallbacks catches RateLimitError, APIError, etc.
        return primary_llm.with_fallbacks([fallback_llm])

    return primary_llm



def get_provider_info() -> str:
    """Returns a readable string describing the active provider and model."""
    if ACTIVE_PROVIDER == "github":
        return f"GitHub Models → {GITHUB_MODEL}"
    elif ACTIVE_PROVIDER == "openai":
        return f"OpenAI → {OPENAI_MODEL}"
    elif ACTIVE_PROVIDER == "huggingface":
        return f"HuggingFace Inference API → {HF_MODEL}"
    return f"Unknown provider: {ACTIVE_PROVIDER}"


# ── Re-export @traceable decorator ────────────────────────────────────────────
# Agents import this from utils.llm so they don't need a separate langsmith import.
__all__ = ["get_llm", "get_provider_info", "ACTIVE_PROVIDER", "traceable"]