"""The run log: one JSON line per step, so a run can be read and measured after."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class RunLog:
    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, **record: Any) -> None:
        record = {"ts": round(time.time(), 3), **record}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")


async def write_text(
    model: str, *, instructions: str, prompt: str, step: str, log: RunLog
) -> str:
    """One model call that returns plain text (a whole paper), logged.

    Plain text and not a schema: a paper is long free text, and wrapping it in
    a tool call or a JSON object only adds a way to fail. Errors raise.
    """
    from pydantic_ai import Agent

    from andamentum.core.models import resolve_model

    agent = Agent(resolve_model(model), instructions=instructions, output_type=str)
    start = time.monotonic()
    result = await agent.run(prompt)
    usage = result.usage
    log.write(
        step=step,
        model=model,
        seconds=round(time.monotonic() - start, 1),
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        requests=usage.requests,
        chars=len(result.output),
    )
    return result.output.strip()
