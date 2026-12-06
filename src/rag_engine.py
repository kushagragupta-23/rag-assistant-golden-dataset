"""Backwards-compatible entry point. The code lives in the ``rag_assistant`` package."""

from rag_assistant import *  # noqa: F403
from rag_assistant import __all__ as _all
from rag_assistant.api import create_rag_app

__all__ = [*_all, "create_rag_app"]
