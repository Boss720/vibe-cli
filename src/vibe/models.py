"""Shared, dependency-free data types. Safe to import on the fast startup path."""

from __future__ import annotations

from dataclasses import dataclass, field

RISK_LEVELS = ("safe", "caution", "destructive")
THINK_LEVELS = ("off", "low", "medium", "high")

DEFAULT_SHELL_MODEL = "gemini-3.5-flash-lite"
DEFAULT_CHAT_MODEL = "gemini-3.8-flash"


class VibeError(Exception):
    """Expected, user-facing failure. Shown as a clean message, never a traceback."""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


class AuthError(VibeError):
    """Missing or rejected API key."""


class RateLimitError(VibeError):
    """HTTP 429 / RESOURCE_EXHAUSTED."""

    def __init__(
        self,
        message: str,
        hint: str = "",
        retry_after: float | None = None,
        model: str = "",
        daily: bool = False,
    ) -> None:
        super().__init__(message, hint)
        self.retry_after = retry_after
        self.model = model
        self.daily = daily


@dataclass
class EnvContext:
    """Safe, lightweight environment facts sent to the model."""

    os_name: str
    os_version: str
    arch: str
    shell: str
    cwd_name: str
    git_repo: bool = False
    git_branch: str = ""
    files: list[str] = field(default_factory=list)
    files_truncated: bool = False


@dataclass
class CommandSuggestion:
    command: str
    explanation: str
    risk: str = "caution"
    warnings: list[str] = field(default_factory=list)


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class ResponseMeta:
    model: str = ""
    seconds: float = 0.0
    usage: Usage = field(default_factory=Usage)


@dataclass
class ChatMessage:
    role: str  # "user" | "model"
    text: str


@dataclass
class ModelInfo:
    name: str  # without the "models/" prefix
    display_name: str = ""
    input_token_limit: int = 0
    output_token_limit: int = 0


@dataclass
class RiskReport:
    """Result of the local, model-independent safety guard."""

    risk: str = "safe"
    reasons: list[str] = field(default_factory=list)


@dataclass
class ExecResult:
    exit_code: int
    stderr_tail: str = ""
    interrupted: bool = False
