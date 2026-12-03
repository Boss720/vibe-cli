"""Exercise Kado via the CLI with a mocked gateway."""

import io
import json
import sys
from urllib.error import HTTPError

import pytest

from vibe import cli, kado
from vibe.store import save_config_value


@pytest.fixture
def requests(monkeypatch):
    calls = []
    monkeypatch.setenv("KADO_API_KEY", "test-kado-key")
    monkeypatch.setattr(sys, "stdin", io.StringIO())

    def gateway(request, *, timeout):
        calls.append(request)
        if request.get_method() == "GET":
            assert request.full_url == "https://api.kado.so/v1/models"
            data = {"data": [{"id": "kado"}, {"id": "kado-overflow"}]}
            return io.BytesIO(json.dumps(data).encode())
        assert request.full_url == "https://api.kado.so/v1/chat/completions"
        if json.loads(request.data)["stream"]:
            return io.BytesIO(
                b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
                b'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":2}}\n\n'
                b"data: [DONE]\n\n"
            )
        suggestion = {
            "command": "pwd", "explanation": "Show the current directory.",
            "risk": "safe", "warnings": [],
        }
        data = {"choices": [{"message": {"content": json.dumps(suggestion)}}]}
        return io.BytesIO(json.dumps(data).encode())

    monkeypatch.setattr(kado, "urlopen", gateway)
    return calls


def test_kado_cli_structured_command_and_stream(requests, capsys):
    save_config_value("shell_model", "z-ai/glm-latest")
    save_config_value("kado_chat_model", "kado-overflow")

    assert cli.main(["--print-command", "show the current directory"]) == 0
    assert capsys.readouterr().out == "pwd\n"
    assert cli.main(["--ask", "say hello"]) == 0
    assert capsys.readouterr().out == "Hello world\n"

    command, answer = [json.loads(request.data) for request in requests]
    assert command["model"] == "kado"
    assert command["response_format"] == {"type": "json_object"}
    assert command["stream"] is False
    assert answer["model"] == "kado-overflow"
    assert answer["stream_options"] == {"include_usage": True}
    assert answer["stream"] is True
    assert answer["messages"][-1] == {"role": "user", "content": "say hello"}
    assert answer["safety_identifier"] == command["safety_identifier"]
    assert len(command["safety_identifier"]) == 64
    for request in requests:
        assert request.get_header("Authorization") == "Bearer test-kado-key"
        assert not request.has_header("X-kado-web-search")


def test_kado_cli_auth_and_models_use_configured_file(requests, monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("KADO_API_KEY")
    key_file = tmp_path / "kado-key"
    key_file.write_text("file-test-key\n", encoding="utf-8")
    save_config_value("kado_key_file", str(key_file))

    assert cli.main(["auth"]) == 0
    capsys.readouterr()
    assert cli.main(["--list-models", "--refresh"]) == 0
    assert capsys.readouterr().out.splitlines() == ["kado", "kado-overflow"]
    assert len(requests) == 2
    assert all(req.get_header("Authorization") == "Bearer file-test-key" for req in requests)


def test_legacy_config_requires_kado_credential(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    key_file = tmp_path / "nano-key"
    key_file.write_text("test-nano-key", encoding="utf-8")
    save_config_value("nanogpt_key_file", str(key_file))
    monkeypatch.setattr(sys, "stdin", io.StringIO())

    assert cli.main(["--list-models"]) == cli.EXIT_AUTH
    assert "KADO_API_KEY" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("status", "exit_code", "message"),
    [(401, cli.EXIT_AUTH, "Authentication failed"), (429, cli.EXIT_RATE_LIMIT, "7s")],
)
def test_kado_cli_http_errors(requests, monkeypatch, capsys, status, exit_code, message):
    def reject(request, *, timeout):
        requests.append(request)
        raise HTTPError(
            request.full_url, status, "test-kado-key", {"Retry-After": "7"}, io.BytesIO()
        )

    monkeypatch.setattr(kado, "urlopen", reject)
    assert cli.main(["--ask", "say hello"]) == exit_code
    assert len(requests) == 1
    error = capsys.readouterr().err
    assert message in error
    assert "test-kado-key" not in error
