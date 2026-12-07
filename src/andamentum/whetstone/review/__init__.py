"""The reviewer: ``review_document`` (the public function) and ``review_text`` (criteria in, findings out)."""

from .api import Depth, review_document, review_text

__all__ = ["Depth", "review_document", "review_text"]
