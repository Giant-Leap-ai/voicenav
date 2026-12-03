"""Goal-mode backends. Import lazily so a local-only install never needs ``anthropic``."""

from .base import GoalProvider, GoalSession, ProviderError, Turn

__all__ = ["GoalProvider", "GoalSession", "ProviderError", "Turn", "make_provider"]


def make_provider(name: str) -> GoalProvider:
    if name == "claude":
        from .claude import ClaudeProvider

        return ClaudeProvider()
    if name == "ollama":
        from .ollama import OllamaProvider

        return OllamaProvider()
    raise ValueError(f"unknown provider {name!r} (expected 'claude' or 'ollama')")
