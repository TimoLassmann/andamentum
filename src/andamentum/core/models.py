"""Model resolution for pydantic-ai.

Handles model string prefixes:
- ollama:model_name -> OllamaModel with OllamaProvider
- bedrock:model_id -> BedrockConverseModel with regional inference profiles
  (model_id is a Bedrock model ID, optionally aliased via BEDROCK_MODEL_MAP)
- anything else -> passthrough (pydantic-ai resolves via infer_model)

A self-hosted Ollama model (not one routed to Ollama Cloud) is called with no
read timeout. The libraries' default (wait 10 minutes, then send the same
request again two times) suits a cloud API, where a long wait means a hung
server; on a local machine a long answer is normal work, and a repeat throws
the finished part away and starts it again. The connection timeout stays, so
a server that is not running still fails at once. The output limit of a call
is what stops a local answer that does not end, so it is sent under the name
the server obeys (``OLLAMA_SELF_HOSTED``).

Environment variables:
- OLLAMA_BASE_URL: Ollama API endpoint (default http://localhost:11434/v1)
- OLLAMA_API_KEY: sent to Ollama when set (a credential, not configuration)
- AWS_PROFILE: boto3 session profile for Bedrock
- AWS_DEFAULT_REGION / AWS_REGION: Bedrock region
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# Optional Bedrock friendly-name → model-ID alias table.
#
# Empty by default: ``bedrock:<id>`` passes ``<id>`` straight through to
# Bedrock (see ``BEDROCK_MODEL_MAP.get(friendly, friendly)`` below), so the
# canonical usage is ``bedrock:anthropic.claude-haiku-4-5-20251001-v1:0``.
#
# The exact friendly→ID mappings are account- and region-specific (model
# availability, provisioned-throughput ARNs, foundation-vs-inference-profile
# IDs all vary by deployment), so they are NOT shipped. Populate this dict in
# your own deployment if you want short aliases, e.g.::
#
#     from andamentum.core.models import BEDROCK_MODEL_MAP
#     BEDROCK_MODEL_MAP["haiku"] = "anthropic.claude-haiku-4-5-20251001-v1:0"
BEDROCK_MODEL_MAP: dict[str, str] = {}

REGION_PREFIX_MAP: dict[str, str] = {
    "ap-southeast-2": "au",
    "eu-west-1": "eu",
    "eu-central-1": "eu",
    "ap-northeast-1": "ap",
}


# Seconds to wait for the answer of a Bedrock call. The botocore default is 60,
# and botocore sends the request again after a timeout; one call that writes a
# whole document takes longer than that, so the default repeats it and fails.
BEDROCK_READ_TIMEOUT = 3600.0
BEDROCK_CONNECT_TIMEOUT = 10.0

# What the Bedrock server does for a Claude model, where the pydantic-ai table
# is wrong for some of them (measured on Sonnet 5 and 5.5, Opus 5 and 5.5 and
# Haiku 5.5): it enforces a JSON schema, and it refuses a sampling setting
# (temperature, top_p, top_k) with HTTP 400. ``core.agents`` reads both.
CLAUDE_ON_BEDROCK: Any = {
    "supports_json_schema_output": True,
    "anthropic_disallows_sampling_settings": True,
}

# Seconds to wait for a connection to a self-hosted Ollama server. There is no
# read timeout: see the module docstring.
OLLAMA_CONNECT_TIMEOUT = 5.0

# A self-hosted Ollama server obeys the output limit only under the name
# ``max_tokens`` and ignores ``max_completion_tokens``, the name pydantic-ai
# sends by default (measured on Ollama 0.40: a limit of 20 gave 1402 tokens
# under the default name and 20 under ``max_tokens``). With no read timeout, an
# ignored limit lets a call that does not stop run without end.
OLLAMA_SELF_HOSTED: Any = {"openai_chat_supports_max_completion_tokens": False}


def is_ollama_cloud(model_name: str, *, base_url: str) -> bool:
    """True when an Ollama model runs on Ollama Cloud, not on the server itself.

    A local daemon forwards a ``-cloud`` or ``:cloud`` model to the cloud, and a
    ``base_url`` on ollama.com goes there directly.
    """
    return model_name.endswith(("-cloud", ":cloud")) or "ollama.com" in base_url


def is_self_hosted_ollama(model: Any) -> bool:
    """True for an Ollama model that the Ollama server itself runs.

    Accepts an ``ollama:`` id or a model that :func:`resolve_model` made.
    """
    if isinstance(model, str):
        if not model.startswith("ollama:"):
            return False
        name = model.split(":", 1)[1]
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        return not is_ollama_cloud(name, base_url=base_url)
    if type(model).__name__ != "OllamaModel":
        return False
    return not is_ollama_cloud(model.model_name, base_url=str(model.base_url))


def resolve_model(model: str) -> Any:
    """Resolve a model string to a pydantic-ai model object.

    Handles:
    - "ollama:llama3" -> OllamaModel with OllamaProvider
    - "bedrock:anthropic.claude-haiku-4-5-20251001-v1:0" -> BedrockConverseModel
    - "openai:gpt-4o" -> passthrough string (pydantic-ai resolves)
    - "anthropic:claude-haiku-4-5" -> passthrough string
    """
    if model.startswith("ollama:"):
        from pydantic_ai.models.ollama import OllamaModel
        from pydantic_ai.providers.ollama import OllamaProvider

        model_name = model.split(":", 1)[1]
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        if is_ollama_cloud(model_name, base_url=base_url):
            return OllamaModel(
                model_name=model_name,
                provider=OllamaProvider(base_url=base_url),
            )
        import httpx
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            base_url=base_url,
            api_key=os.environ.get("OLLAMA_API_KEY") or "api-key-not-set",
            timeout=httpx.Timeout(None, connect=OLLAMA_CONNECT_TIMEOUT),
        )
        return OllamaModel(
            model_name=model_name,
            provider=OllamaProvider(openai_client=client),
            profile=OLLAMA_SELF_HOSTED,
        )

    if model.startswith("bedrock:"):
        import boto3
        from pydantic_ai.models.bedrock import BedrockConverseModel
        from pydantic_ai.providers.bedrock import BedrockProvider

        friendly = model.split(":", 1)[1]
        model_id = BEDROCK_MODEL_MAP.get(friendly, friendly)

        region = os.environ.get("AWS_DEFAULT_REGION") or os.environ.get("AWS_REGION")
        if region:
            prefix = REGION_PREFIX_MAP.get(region, "")
            if prefix:
                model_id = f"{prefix}.{model_id}"

        from botocore.config import Config
        from pydantic_ai.profiles import merge_profile

        aws_profile = os.environ.get("AWS_PROFILE")
        session = boto3.Session(profile_name=aws_profile, region_name=region)
        client = session.client(
            "bedrock-runtime",
            region_name=region,
            config=Config(
                read_timeout=BEDROCK_READ_TIMEOUT,
                connect_timeout=BEDROCK_CONNECT_TIMEOUT,
            ),
        )
        provider = BedrockProvider(bedrock_client=client)
        model_profile = provider.model_profile(model_id)
        if "anthropic.claude" in model_id:
            model_profile = merge_profile(model_profile, CLAUDE_ON_BEDROCK)

        return BedrockConverseModel(
            model_name=model_id, provider=provider, profile=model_profile
        )

    # Passthrough — pydantic-ai resolves via infer_model()
    return model


def resolve_model_from_args(model_arg: str | None) -> str:
    """Return ``model_arg``, or raise ``ValueError`` when it is missing.

    There is no environment fallback and no default model: a command takes
    ``--model`` on the command line (argparse ``required=True``), and library
    code passes ``model=`` explicitly.
    """
    if not model_arg:
        raise ValueError("a model is required: pass --model (for example ollama:gemma4:31b)")
    return model_arg
