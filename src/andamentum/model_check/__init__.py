"""Check how a model behaves with andamentum before a long run.

``check_model(model)`` sends one small job with a known answer through the same
path every andamentum call uses (``core.agents.structured_output`` and
``core.models.resolve_model``), once at the model's default thinking and once
with thinking off, and reports seconds, requests, output tokens, thinking text
and whether the answer was right. Depends on ``core`` only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["ModelCheck", "ModeResult", "ModelCheckError", "check_model"]

if TYPE_CHECKING:
    from .api import ModelCheck, ModelCheckError, ModeResult, check_model


def __getattr__(name: str):
    if name in __all__:
        from . import api

        return getattr(api, name)
    raise AttributeError(name)
