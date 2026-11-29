"""Unit tests for vibe.client (no network; mocked sdk_client + real google.genai errors)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from vibe.client import GeminiClient, StreamHandle
from vibe.models import (
    AuthError,
    ChatMessage,
    CommandSuggestion,
    ModelInfo,
    RateLimitError,
    VibeError,
)


@dataclass
class _FakeUsage:
    prompt_token_count: int | None = None
    candidates_token_count: int | None = None


@dataclass
class _FakeResponse:
    text: str | None = None
    usage_metadata: _FakeUsage | None = None
    parsed: Any = None


@dataclass
class _FakeModel:
    name: str
    display_name: str = ""
    input_token_limit: int = 0
    output_token_limit: int = 0
    supported_actions: list[str] | None = None


class _FakeModelsAPI:
    def __init__(self) -> None:
        self.generate_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self.list_calls: int = 0
        self.generate_handler: Any = None
        self.stream_handler: Any = None
        self.list_handler: Any = None

    def generate_content(self, *, model: str, contents: Any, config: Any = None) -> Any:
        call = {"model": model, "contents": contents, "config": config}
        self.generate_calls.append(call)
        if callable(self.generate_handler):
            return self.generate_handler(call)
        return self.generate_handler

    def generate_content_stream(
        self, *, model: str, contents: Any, config: Any = None
    ) -> Any:
        call = {"model": model, "contents": contents, "config": config}
        self.stream_calls.append(call)
        if callable(self.stream_handler):
            return self.stream_handler(call)
        return iter(self.stream_handler)

    def list(self, *, config: Any = None) -> Any:
        self.list_calls += 1
        if callable(self.list_handler):
            return self.list_handler()
        return iter(self.list_handler or [])


class _FakeSdkClient:
    def __init__(self) -> None:
        self.models = _FakeModelsAPI()


def _make_client_error(
    code: int,
    status: str,
    message: str,
    details: list[dict[str, Any]] | None = None,
) -> genai_errors.ClientError:
    body: dict[str, Any] = {
        "error": {
            "code": code,
            "status": status,
            "message": message,
        }
    }
    if details is not None:
        body["error"]["details"] = details
    return genai_errors.ClientError(code, body)


def _make_server_error(code: int, message: str = "Internal error") -> genai_errors.ServerError:
    body = {"error": {"code": code, "status": "INTERNAL", "message": message}}
    return genai_errors.ServerError(code, body)


def test_import_client_does_not_import_google_genai() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'src'); import vibe.client; "
            "assert 'google.genai' not in sys.modules, 'google.genai imported eagerly'",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_sdk_client_construction_disables_429_retries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    class DummyClient:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)
            self.models = _FakeModelsAPI()

    import google.genai as genai

    monkeypatch.setattr(genai, "Client", DummyClient)

    client = GeminiClient(
        api_key="test-key-12345",
        cache_dir=tmp_path,
        api_version="v1beta",
        timeout=30.0,
    )
    client.validate_key()

    assert captured["api_key"] == "test-key-12345"
    http_opts = captured["http_options"]
    assert isinstance(http_opts, genai_types.HttpOptions)
    assert http_opts.api_version == "v1beta"
    assert http_opts.timeout == 30000
    assert http_opts.retry_options is not None
    assert http_opts.retry_options.attempts == 1
    assert 429 not in (http_opts.retry_options.http_status_codes or [])


def test_suggest_command_structured_json_and_sanitization(tmp_path: Path) -> None:
    sdk = _FakeSdkClient()
    payload = {
        "command": "find . -maxdepth 1 -name '*.py'\x1b[31m\x07",
        "explanation": "Find Python files in current dir\x00\x1b]0;pwn\x07",
        "risk": "SAFE",
        "warnings": ["Non-recursive\x1b[2J", ""],
    }
    sdk.models.generate_handler = _FakeResponse(
        text=json.dumps(payload),
        usage_metadata=_FakeUsage(prompt_token_count=120, candidates_token_count=45),
    )

    client = GeminiClient(api_key="secret-api-key", cache_dir=tmp_path, sdk_client=sdk)
    long_stderr = "X" * 5000 + "TAIL_MARKER"
    suggestion, meta = client.suggest_command(
        request="list python files",
        context_block="os: Linux\nfiles: a.py",
        shell="zsh",
        model="models/gemini-3.5-flash-lite",
        think="off",
        failed_command="ls *.py",
        stderr=long_stderr,
        exit_code=2,
    )

    assert isinstance(suggestion, CommandSuggestion)
    assert suggestion.command == "find . -maxdepth 1 -name '*.py'"
    assert suggestion.explanation == "Find Python files in current dir"
    assert suggestion.risk == "safe"
    assert suggestion.warnings == ["Non-recursive"]

    assert meta.model == "gemini-3.5-flash-lite"
    assert meta.usage.input_tokens == 120
    assert meta.usage.output_tokens == 45
    assert meta.seconds >= 0.0

    call = sdk.models.generate_calls[0]
    assert call["model"] == "gemini-3.5-flash-lite"
    assert "UNTRUSTED" in call["config"]["system_instruction"]
    assert "TAIL_MARKER" in call["contents"]
    assert "X" * 4500 not in call["contents"]


@pytest.mark.parametrize(
    ("raw_output", "expected_cmd", "expected_risk"),
    [
        (
            "```json\n{\"command\": \"ls -la\", \"explanation\": \"list all\", \"risk\": \"unknown_val\"}\n```",
            "ls -la",
            "caution",
        ),
        (
            "Here is your command:\n{\"command\": \"git status\", \"explanation\": \"check status\"}\nHope that helps!",
            "git status",
            "caution",
        ),
        (
            "[{\"command\": \"rm -rf build\", \"explanation\": \"remove build\", \"risk\": \"destructive\", \"warnings\": \"Deletes build dir\"}]",
            "rm -rf build",
            "destructive",
        ),
    ],
)
def test_suggest_command_defensive_json_parsing(
    tmp_path: Path, raw_output: str, expected_cmd: str, expected_risk: str
) -> None:
    sdk = _FakeSdkClient()
    sdk.models.generate_handler = _FakeResponse(text=raw_output)
    client = GeminiClient(api_key="k", cache_dir=tmp_path, sdk_client=sdk)

    suggestion, _ = client.suggest_command(
        request="do something",
        context_block="ctx",
        shell="bash",
        model="gemini-3.5-flash-lite",
    )
    assert suggestion.command == expected_cmd
    assert suggestion.risk == expected_risk


@pytest.mark.parametrize(
    "bad_output",
    [
        "",
        "not json at all without braces",
        "{malformed json: 123",
        "{\"command\": \"   \", \"explanation\": \"empty cmd\"}",
        "{\"command\": \"\x1b[31m\x00\", \"explanation\": \"only control chars\"}",
    ],
)
def test_suggest_command_malformed_or_empty_raises_vibe_error(
    tmp_path: Path, bad_output: str
) -> None:
    sdk = _FakeSdkClient()
    sdk.models.generate_handler = _FakeResponse(text=bad_output)
    client = GeminiClient(api_key="k", cache_dir=tmp_path, sdk_client=sdk)

    with pytest.raises(VibeError):
        client.suggest_command(
            request="test",
            context_block="ctx",
            shell="bash",
            model="gemini-3.5-flash-lite",
        )


def test_stream_and_explain_command_accumulate_text_and_usage(tmp_path: Path) -> None:
    sdk = _FakeSdkClient()
    chunks = [
        _FakeResponse(
            text="Hello ",
            usage_metadata=_FakeUsage(prompt_token_count=15, candidates_token_count=2),
        ),
        _FakeResponse(
            text="world!",
            usage_metadata=_FakeUsage(prompt_token_count=15, candidates_token_count=5),
        ),
    ]
    sdk.models.stream_handler = chunks
    client = GeminiClient(api_key="k", cache_dir=tmp_path, sdk_client=sdk)

    handle = client.explain_command(
        command="tar -xzf archive.tar.gz",
        shell="bash",
        model="models/gemini-3.8-flash",
    )
    assert isinstance(handle, StreamHandle)

    collected = list(handle)
    assert collected == ["Hello ", "world!"]
    assert handle.text == "Hello world!"
    assert handle.meta.model == "gemini-3.8-flash"
    assert handle.meta.usage.input_tokens == 15
    assert handle.meta.usage.output_tokens == 5
    assert handle.meta.seconds >= 0.0

    # Single-use check
    with pytest.raises(VibeError, match="already been consumed"):
        list(handle)


def test_thinking_config_mapping_and_400_fallback(tmp_path: Path) -> None:
    sdk = _FakeSdkClient()

    def _gen_handler(call: dict[str, Any]) -> _FakeResponse:
        cfg = call["config"]
        if "thinking_config" in cfg:
            raise _make_client_error(
                400,
                "INVALID_ARGUMENT",
                "Thinking config thinking_level is not supported for this model.",
            )
        return _FakeResponse(
            text=json.dumps(
                {
                    "command": "echo ok",
                    "explanation": "prints ok",
                    "risk": "safe",
                    "warnings": [],
                }
            )
        )

    sdk.models.generate_handler = _gen_handler
    client = GeminiClient(api_key="k", cache_dir=tmp_path, sdk_client=sdk)

    # Gemini 3.x uses thinking_level, falls back on 400
    suggestion, _ = client.suggest_command(
        request="print ok",
        context_block="",
        shell="bash",
        model="gemini-3.5-flash-lite",
        think="medium",
    )
    assert suggestion.command == "echo ok"
    assert len(sdk.models.generate_calls) == 2
    assert sdk.models.generate_calls[0]["config"]["thinking_config"] == {
        "thinking_level": "MEDIUM"
    }
    assert "thinking_config" not in sdk.models.generate_calls[1]["config"]

    # Gemini 2.5 uses thinking_budget
    sdk.models.generate_calls.clear()
    sdk.models.generate_handler = _FakeResponse(
        text=json.dumps(
            {"command": "pwd", "explanation": "print cwd", "risk": "safe", "warnings": []}
        )
    )
    client.suggest_command(
        request="cwd",
        context_block="",
        shell="bash",
        model="gemini-2.5-flash",
        think="low",
    )
    assert sdk.models.generate_calls[0]["config"]["thinking_config"] == {
        "thinking_budget": 1024
    }


def test_stream_thinking_config_400_fallback(tmp_path: Path) -> None:
    sdk = _FakeSdkClient()

    def _stream_handler(call: dict[str, Any]) -> Any:
        cfg = call["config"] or {}
        if "thinking_config" in cfg:
            raise _make_client_error(
                400,
                "INVALID_ARGUMENT",
                "thinking_budget is not supported by this endpoint",
            )
        return iter([_FakeResponse(text="fallback stream ok")])

    sdk.models.stream_handler = _stream_handler
    client = GeminiClient(api_key="k", cache_dir=tmp_path, sdk_client=sdk)

    handle = client.stream(
        messages=[ChatMessage(role="user", text="hi")],
        model="gemini-3.8-flash",
        think="high",
    )
    assert list(handle) == ["fallback stream ok"]
    assert len(sdk.models.stream_calls) == 2
    assert sdk.models.stream_calls[0]["config"]["thinking_config"] == {
        "thinking_level": "HIGH"
    }
    assert not sdk.models.stream_calls[1]["config"]


def test_rate_limit_429_parses_retry_delay_and_daily_quota_without_retry(
    tmp_path: Path,
) -> None:
    sdk = _FakeSdkClient()
    err = _make_client_error(
        429,
        "RESOURCE_EXHAUSTED",
        "Resource has been exhausted (e.g. check quota).",
        details=[
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [
                    {
                        "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                        "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                    }
                ],
            },
            {
                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                "retryDelay": "42.5s",
            },
        ],
    )
    sdk.models.generate_handler = lambda _: (_ for _ in ()).throw(err)
    client = GeminiClient(api_key="k", cache_dir=tmp_path, sdk_client=sdk)

    with pytest.raises(RateLimitError) as exc_info:
        client.suggest_command(
            request="ls",
            context_block="",
            shell="bash",
            model="gemini-4-hydrogen",
        )

    rl_err = exc_info.value
    assert rl_err.retry_after == pytest.approx(42.5)
    assert rl_err.daily is True
    assert rl_err.model == "gemini-4-hydrogen"
    # Never auto-retry 429
    assert len(sdk.models.generate_calls) == 1


def test_rate_limit_429_rpm_non_daily(tmp_path: Path) -> None:
    sdk = _FakeSdkClient()
    err = _make_client_error(
        429,
        "RESOURCE_EXHAUSTED",
        "Quota exceeded for metric: RequestsPerMinute",
        details=[
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [
                    {"quotaId": "GenerateRequestsPerMinutePerProjectPerModel"}
                ],
            },
            {
                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                "retryDelay": "1m15s",
            },
        ],
    )
    sdk.models.generate_handler = lambda _: (_ for _ in ()).throw(err)
    client = GeminiClient(api_key="k", cache_dir=tmp_path, sdk_client=sdk)

    with pytest.raises(RateLimitError) as exc_info:
        client.suggest_command(
            request="ls",
            context_block="",
            shell="bash",
            model="gemini-3.5-flash-lite",
        )

    assert exc_info.value.retry_after == pytest.approx(75.0)
    assert exc_info.value.daily is False


@pytest.mark.parametrize(
    ("code", "status", "msg"),
    [
        (400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key. [API_KEY_INVALID]"),
        (401, "UNAUTHENTICATED", "Request had invalid authentication credentials."),
        (403, "PERMISSION_DENIED", "The caller does not have permission."),
    ],
)
def test_auth_errors_and_key_redaction(
    tmp_path: Path, code: int, status: str, msg: str
) -> None:
    secret_key = "AIzaSySuperSecretKeyValue999"
    sdk = _FakeSdkClient()
    err = _make_client_error(code, status, f"{msg} Key={secret_key}")
    sdk.models.list_handler = lambda: (_ for _ in ()).throw(err)

    client = GeminiClient(api_key=secret_key, cache_dir=tmp_path, sdk_client=sdk)
    with pytest.raises(AuthError) as exc_info:
        client.validate_key()

    assert secret_key not in str(exc_info.value)
    assert secret_key not in exc_info.value.message
    assert secret_key not in exc_info.value.hint


def test_404_model_not_found_gives_helpful_hint(tmp_path: Path) -> None:
    sdk = _FakeSdkClient()
    err = _make_client_error(404, "NOT_FOUND", "models/nonexistent is not found")
    sdk.models.generate_handler = lambda _: (_ for _ in ()).throw(err)
    client = GeminiClient(api_key="k", cache_dir=tmp_path, sdk_client=sdk)

    with pytest.raises(VibeError) as exc_info:
        client.suggest_command(
            request="ls",
            context_block="",
            shell="bash",
            model="nonexistent",
        )

    assert "/model" in exc_info.value.hint or "--list-models" in exc_info.value.hint


def test_5xx_retries_and_stream_no_retry_after_first_chunk(tmp_path: Path) -> None:
    sdk = _FakeSdkClient()
    attempts = 0

    def _flaky_gen(_: dict[str, Any]) -> _FakeResponse:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise _make_server_error(503, "Service unavailable")
        return _FakeResponse(
            text=json.dumps(
                {"command": "uptime", "explanation": "show uptime", "risk": "safe", "warnings": []}
            )
        )

    sdk.models.generate_handler = _flaky_gen
    client = GeminiClient(api_key="k", cache_dir=tmp_path, sdk_client=sdk)
    suggestion, _ = client.suggest_command(
        request="uptime", context_block="", shell="bash", model="gemini-3.5-flash-lite"
    )
    assert suggestion.command == "uptime"
    assert attempts == 3

    # Stream: fails after yielding first chunk -> must NOT retry
    stream_attempts = 0

    def _mid_stream_fail(_: dict[str, Any]) -> Any:
        nonlocal stream_attempts
        stream_attempts += 1

        def _gen() -> Any:
            yield _FakeResponse(text="first chunk")
            raise _make_server_error(500, "boom mid stream")

        return _gen()

    sdk.models.stream_handler = _mid_stream_fail
    handle = client.stream(
        messages=[ChatMessage(role="user", text="hello")],
        model="gemini-3.8-flash",
    )
    it = iter(handle)
    assert next(it) == "first chunk"
    with pytest.raises(VibeError):
        next(it)
    assert stream_attempts == 1


def test_model_cache_ttl_refresh_stale_and_corrupt(tmp_path: Path) -> None:
    secret_key = "AIzaSyTestCacheKey123456"
    sdk = _FakeSdkClient()
    sdk.models.list_handler = lambda: [
        _FakeModel(
            name="models/gemini-3.5-flash-lite",
            display_name="Gemini 3.5 Flash Lite",
            input_token_limit=1000000,
            output_token_limit=65536,
            supported_actions=["generateContent", "countTokens"],
        ),
        _FakeModel(
            name="models/text-embedding-004",
            display_name="Embedding",
            supported_actions=["embedContent"],
        ),
    ]

    client = GeminiClient(api_key=secret_key, cache_dir=tmp_path, sdk_client=sdk)

    # 1. Corrupt cache is ignored and overwritten
    cache_file = tmp_path / "models.json"
    cache_file.write_text("{corrupt json", encoding="utf-8")

    models = client.list_models()
    assert sdk.models.list_calls == 1
    assert models == [
        ModelInfo(
            name="gemini-3.5-flash-lite",
            display_name="Gemini 3.5 Flash Lite",
            input_token_limit=1000000,
            output_token_limit=65536,
        )
    ]

    # Verify cache file does not contain the raw API key
    raw_cache_text = cache_file.read_text(encoding="utf-8")
    assert secret_key not in raw_cache_text

    # 2. Fresh cache hit does not call SDK
    models_cached = client.list_models(refresh=False)
    assert models_cached == models
    assert sdk.models.list_calls == 1

    # 3. Explicit refresh bypasses cache
    client.list_models(refresh=True)
    assert sdk.models.list_calls == 2

    # 4. Stale cache triggers refresh, but falls back to stale cache if refresh fails
    cache_data = json.loads(cache_file.read_text(encoding="utf-8"))
    for entry in cache_data["entries"].values():
        entry["timestamp"] = time.time() - (25 * 3600)
    cache_file.write_text(json.dumps(cache_data), encoding="utf-8")

    sdk.models.list_handler = lambda: (_ for _ in ()).throw(
        _make_server_error(503, "Backend down")
    )
    fallback_models = client.list_models(refresh=False)
    assert fallback_models == models


@pytest.mark.parametrize("configured,expected", [(None, "v1beta"), ("", "v1beta"), ("v1", "v1")])
def test_api_version_defaults_to_v1beta(tmp_path, monkeypatch, configured, expected):
    # The live v1 API rejects system instructions ("Developer instruction is not
    # enabled for api version v1"), and the SDK would otherwise pick v1.
    monkeypatch.delenv("GOOGLE_GENAI_API_VERSION", raising=False)
    client = GeminiClient("test-key", cache_dir=tmp_path, api_version=configured)
    assert client._get_sdk_client()._api_client._http_options.api_version == expected
