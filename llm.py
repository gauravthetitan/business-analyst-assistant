"""
llm.py — local LLM layer.

This module owns ALL ollama calls. It receives precomputed text summaries
from analyst.py and produces human-readable interpretations. It must never
import from analyst.py, and must never receive raw CSV rows.

Design rules followed:
  - Role prompting: every system prompt assigns a clear expert persona.
  - Chain-of-thought: every user prompt forces step-by-step reasoning
    before a final answer.
  - Precomputed summary only: the LLM sees aggregated stats, never raw rows.
  - Graceful failure: connection errors, missing model, and timeouts
    surface as LLMError so main.py can show a friendly message.
"""

from __future__ import annotations

import os
from typing import Any

import ollama
from dotenv import load_dotenv

# Load .env once at import time so OLLAMA_HOST / OLLAMA_MODEL are available.
load_dotenv()


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class LLMError(Exception):
    """Raised when the LLM layer cannot complete a request."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def get_config() -> dict[str, str]:
    """Read LLM configuration from environment variables.

    Returns:
        Dict with 'model' and 'host'. Falls back to safe defaults if the
        .env values are missing.
    """
    return {
        "model": os.getenv("OLLAMA_MODEL", "gemma3"),
        "host": os.getenv("OLLAMA_HOST", "http://localhost:11434"),
    }


def _client() -> ollama.Client:
    """Build an ollama.Client pinned to the configured host."""
    return ollama.Client(host=get_config()["host"])


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

def is_available() -> bool:
    """Return True if the Ollama daemon is reachable and the model is loaded.

    This is a lightweight probe: it lists local models. Used by main.py
    to give a clean error message before the user waits on a long prompt.
    """
    try:
        client = _client()
        models = client.list()
    except Exception:
        return False

    # ollama.ListResponse has a .models attribute; each item has .model
    target = get_config()["model"]
    for m in (models.models or []):
        if getattr(m, "model", None) == target:
            return True
    return False


# ---------------------------------------------------------------------------
# Generic chat helper
# ---------------------------------------------------------------------------

def _chat(system: str, user: str, *, temperature: float = 0.3) -> str:
    """Run a single chat completion and return the assistant text.

    Args:
        system: Role prompt — the LLM's persona and rules.
        user: Chain-of-thought user prompt — the task + data summary.
        temperature: Sampling temperature. Low (0.3) for analytical work.

    Returns:
        The assistant's text response.

    Raises:
        LLMError: If the model is missing, the daemon is down, or the
            response is malformed.
    """
    cfg = get_config()
    try:
        response = ollama.chat(
            model=cfg["model"],
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            options={"temperature": temperature},
        )
    except ollama.ResponseError as exc:
        # Model missing, pulled but not loaded, etc.
        raise LLMError(
            f"Ollama could not use model '{cfg['model']}'. "
            f"Try: ollama pull {cfg['model']}. Underlying error: {exc}"
        ) from exc
    except Exception as exc:
        # Connection refused, DNS, timeout, etc.
        raise LLMError(
            f"Could not reach Ollama at {cfg['host']}. "
            f"Is the Ollama daemon running? Underlying error: {exc}"
        ) from exc

    try:
        return (response.message.content or "").strip()
    except AttributeError as exc:
        raise LLMError(f"Ollama returned an unexpected response shape: {response}") from exc


# ---------------------------------------------------------------------------
# High-level public functions (one per CLI flag)
# ---------------------------------------------------------------------------

def interpret_profile(summary: str) -> str:
    """Ask the LLM to explain what a dataset profile means in plain English.

    Args:
        summary: Precomputed text summary from analyst.summarize_for_llm().

    Returns:
        A short, readable interpretation. No raw data is sent — only the
        summary block.
    """
    system = (
        "You are a senior data analyst with 15 years of business-intelligence "
        "experience. You explain datasets to non-technical executives in a "
        "clear, confident, and concise way. You never invent numbers; you only "
        "interpret what is given to you. You avoid jargon. You structure your "
        "answer in 2-4 short paragraphs."
    )
    user = (
        "Below is a precomputed statistical summary of a CSV dataset.\n"
        "Do not invent any values that are not in the summary.\n\n"
        "Think step by step (chain of thought):\n"
        "  1. What is the overall size and shape of the dataset?\n"
        "  2. Are there any data quality concerns (missing values, odd types)?\n"
        "  3. What stands out about the numeric distributions (means, ranges)?\n"
        "  4. What do the categorical columns tell us about the population?\n\n"
        "Then write a 2-4 paragraph plain-English interpretation aimed at a "
        "business stakeholder.\n\n"
        f"--- DATASET SUMMARY ---\n{summary}\n--- END SUMMARY ---"
    )
    return _chat(system, user, temperature=0.3)


def interpret_trends(summary: str) -> str:
    """Ask the LLM to interpret trend direction and magnitude.

    Args:
        summary: Precomputed summary that includes the 'Trends' block.

    Returns:
        Plain-English interpretation of the detected trends.
    """
    system = (
        "You are a senior business analyst specializing in time-series "
        "forecasting. You translate statistical trend signals into business "
        "language, calling out momentum, inflection risk, and what a manager "
        "should watch next. You are honest about uncertainty and you never "
        "fabricate numbers that are not in the summary."
    )
    user = (
        "Below is a precomputed summary that includes trend signals (direction, "
        "daily slope, first/last values, and percent change) for each numeric "
        "column in the dataset.\n\n"
        "Think step by step (chain of thought):\n"
        "  1. For each numeric column, what is the direction (up/down/flat)?\n"
        "  2. Is the magnitude of the change meaningful or within noise?\n"
        "  3. Which columns reinforce each other, and which contradict?\n"
        "  4. What business action or follow-up question does this raise?\n\n"
        "Then write 2-4 paragraphs of plain-English interpretation.\n\n"
        f"--- SUMMARY ---\n{summary}\n--- END SUMMARY ---"
    )
    return _chat(system, user, temperature=0.3)


def interpret_anomalies(summary: str) -> str:
    """Ask the LLM to characterize the anomalies that were flagged.

    Args:
        summary: Precomputed summary that includes the 'Anomalies' block.

    Returns:
        Plain-English explanation of what the outliers likely mean.
    """
    system = (
        "You are a senior fraud-and-anomaly analyst. You look at statistical "
        "outliers flagged by an IQR scan and you explain in business terms "
        "what they might represent: data-entry errors, genuine spikes, fraud, "
        "seasonality, or measurement issues. You are conservative — you do "
        "not call something fraud without evidence."
    )
    user = (
        "Below is a precomputed summary of statistical outliers detected by "
        "the IQR (interquartile-range) method in a CSV dataset.\n\n"
        "Think step by step (chain of thought):\n"
        "  1. Which columns produced the most outliers, and how many?\n"
        "  2. Do the outlier values cluster in time, region, or product?\n"
        "  3. Are the outliers plausible (e.g. a real high-sales day) or "
        "     likely data errors (negative profit, near-zero sales)?\n"
        "  4. What should the user investigate first, and why?\n\n"
        "Then write 2-4 paragraphs of plain-English interpretation with one "
        "short bulleted list of 'next-step suggestions' at the end.\n\n"
        f"--- SUMMARY ---\n{summary}\n--- END SUMMARY ---"
    )
    return _chat(system, user, temperature=0.3)


def answer_question(question: str, summary: str) -> str:
    """Ask the LLM a natural-language question about the dataset.

    Args:
        question: The user's plain-English question.
        summary: Precomputed summary of profile, trends, and anomalies.

    Returns:
        The LLM's answer, grounded only in the provided summary.
    """
    system = (
        "You are a senior business analyst answering questions about a CSV "
        "dataset. You answer ONLY using the precomputed summary provided — "
        "you do not guess and you do not invent numbers. If the summary does "
        "not contain the information needed to answer, you say so clearly and "
        "suggest what additional data would be required. You are concise and "
        "use short paragraphs or bullet points."
    )
    user = (
        f"User question: {question!r}\n\n"
        "Below is the precomputed summary of the dataset. Treat it as the "
        "ONLY source of truth.\n\n"
        "Think step by step (chain of thought):\n"
        "  1. Rephrase the question in terms of the data we have.\n"
        "  2. Identify which lines of the summary are relevant.\n"
        "  3. If the answer is in the summary, quote the relevant numbers.\n"
        "  4. If the answer is NOT in the summary, say 'I cannot answer from "
        "     the summary alone' and explain what would be needed.\n\n"
        "Then give a final concise answer.\n\n"
        f"--- SUMMARY ---\n{summary}\n--- END SUMMARY ---"
    )
    return _chat(system, user, temperature=0.2)


def generate_report(
    profile_summary: str,
    trends_summary: str | None = None,
    anomalies_summary: str | None = None,
) -> str:
    """Ask the LLM to write a full executive report.

    The LLM is given the precomputed blocks and asked to assemble them
    into a polished narrative report with section headings.

    Args:
        profile_summary: Profile block.
        trends_summary: Trends block, or None to skip the trends section.
        anomalies_summary: Anomalies block, or None to skip anomalies.

    Returns:
        A full markdown-formatted report as a single string.
    """
    system = (
        "You are a senior management-consulting partner writing an executive "
        "report for a C-suite audience. Your writing is sharp, structured, "
        "and free of filler. You use markdown headings, short paragraphs, "
        "and bullet points. You never invent numbers — every figure you cite "
        "must come from the precomputed summary provided. You close every "
        "report with a 'Recommended Next Steps' section."
    )

    sections = [("PROFILE", profile_summary)]
    if trends_summary:
        sections.append(("TRENDS", trends_summary))
    if anomalies_summary:
        sections.append(("ANOMALIES", anomalies_summary))

    sections_block = "\n\n".join(
        f"=== {name} ===\n{body}\n=== END {name} ===" for name, body in sections
    )

    user = (
        "Write a polished executive report using ONLY the precomputed blocks "
        "below. Structure it as follows:\n\n"
        "  # Executive Summary\n"
        "  # Dataset Overview\n"
        "  # Key Findings (bullets)\n"
        "  # Trends\n"
        "  # Anomalies\n"
        "  # Recommended Next Steps\n\n"
        "Think step by step (chain of thought):\n"
        "  1. Identify the 3-5 most important facts across all blocks.\n"
        "  2. Map each fact to the section where it belongs.\n"
        "  3. Draft the executive summary LAST (after the rest is clear).\n"
        "  4. Verify every number you cite exists in the precomputed block.\n\n"
        f"--- PRECOMPUTED BLOCKS ---\n{sections_block}\n--- END BLOCKS ---"
    )
    return _chat(system, user, temperature=0.4)
