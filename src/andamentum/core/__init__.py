"""Andamentum Core — shared infrastructure for all sub-modules.

Provides:
- Model resolution (ollama, bedrock, passthrough)
- Agent execution with PromptedOutput fallback, and the plain-text call
  (``run_text``)
- Embedding client (Ollama HTTP, cosine similarity, chunked-doc embeds)
- Decision models (local Ollama /v1/systemone): a checked model handle that
  answers typed questions (``core.decisions``)

Sub-modules (epistemic, deep_research, document_store, chunker, ...)
import from here instead of maintaining independent implementations.
"""

from .agents import (
    AgentDefinition,
    AgentRunner,
    TextCutError,
    TextResult,
    build_pydantic_ai_agent,
    run_agent_with_fallback,
    run_agent_with_usage,
    run_text,
)
from .decisions import (
    Answer,
    DecisionError,
    DecisionModel,
    DecisionModelUnavailable,
    Question,
    decide,
    model_digest,
)
from .embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MAX_EMBED_CHARS,
    DEFAULT_OLLAMA_URL,
    DEFAULT_OVERLAP_CHARS,
    EmbeddingFn,
    OllamaEmbedder,
    chunk_text,
    cosine_similarity,
    discover_input_budget_chars,
    embed_documents,
    embed_texts,
    infer_input_budget_chars,
    make_ollama_embedder,
)
from .errors import CoreError
from .fetch_gate import FetchGateError, PaywallBlocked, RobotsBlocked
from .models import resolve_model, resolve_model_from_args
from .questions import Answered, Gate, QuestionError
from .url_safety import ResponseTooLarge, SsrfBlocked

__all__ = [
    # Errors
    "CoreError",
    "FetchGateError",
    "PaywallBlocked",
    "ResponseTooLarge",
    "RobotsBlocked",
    "SsrfBlocked",
    # Agents
    "AgentDefinition",
    "AgentRunner",
    "build_pydantic_ai_agent",
    "run_agent_with_fallback",
    "run_agent_with_usage",
    "run_text",
    "TextCutError",
    "TextResult",
    # Decision models
    "Answer",
    "DecisionError",
    "DecisionModel",
    "DecisionModelUnavailable",
    "Question",
    "decide",
    "model_digest",
    # Questions (the package is andamentum.core.questions)
    "Answered",
    "Gate",
    "QuestionError",
    # Models
    "resolve_model",
    "resolve_model_from_args",
    # Embeddings
    "EmbeddingFn",
    "OllamaEmbedder",
    "chunk_text",
    "cosine_similarity",
    "discover_input_budget_chars",
    "embed_documents",
    "embed_texts",
    "infer_input_budget_chars",
    "make_ollama_embedder",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_MAX_EMBED_CHARS",
    "DEFAULT_OLLAMA_URL",
    "DEFAULT_OVERLAP_CHARS",
]
