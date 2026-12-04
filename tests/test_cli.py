from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from fakes import FakeClient, suggestion
from vibe import cli
from vibe.models import RateLimitError

SRC = str(Path(__file__).resolve().parents[1] / "src")


def run(*args: str, **kwargs):
    env = dict(os.environ, PYTHONPATH=SRC)
    return subprocess.run([sys.executable, "-m", "vibe", *args], env=env,
                          capture_output=True, text=True, timeout=30, **kwargs)


@pytest.fixture
def fake(monkeypatch):
    client = FakeClient()
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(cli, "_make_client", lambda key, version: client)
    return client


@pytest.fixture
def stdin_from(monkeypatch, tmp_path):
    def use(data: bytes):
        path = tmp_path / "stdin"
        path.write_bytes(data)
        handle = open(path, encoding="utf-8")
        monkeypatch.setattr(sys, "stdin", handle)

    return use


def test_fast_path_imports_nothing_heavy():
    code = ("import sys; from vibe import cli; cli.main(['--help']); "
            "heavy=[m for m in ('google.genai','rich','prompt_toolkit','keyring','sqlite3')"
            " if m in sys.modules]; print(heavy, file=sys.stderr)")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            env=dict(os.environ, PYTHONPATH=SRC))
    assert result.stderr.strip() == "[]"


def test_help_and_version():
    assert "--init" in run("--help").stdout
    assert run("--version").stdout.startswith("vibe ")


@pytest.mark.parametrize("shell", ["zsh", "bash", "fish", "powershell"])
def test_init_outputs_snippet(shell):
    result = run("--init", shell)
    assert result.returncode == 0 and "--print-command" in result.stdout


def test_init_unknown_shell_is_clean_error():
    result = run("--init", "tcsh")
    assert result.returncode == 1
    assert "Traceback" not in result.stderr and result.stdout == ""


def test_missing_key_is_clean_error():
    result = run("list files", stdin=subprocess.DEVNULL)
    assert result.returncode == cli.EXIT_AUTH
    assert "vibe auth" in result.stderr and "Traceback" not in result.stderr


def test_explicit_gemini_provider_with_kado_key(fake, monkeypatch, capfd):
    from vibe.store import save_config_value

    monkeypatch.setenv("KADO_API_KEY", "test-kado-key")
    save_config_value("provider", "gemini")
    fake.suggestions.append(suggestion("ls"))
    assert cli.main(["--print-command", "list files"]) == 0
    assert capfd.readouterr().out == "ls\n"
    assert fake.calls[0]["model"] == "gemini-3.5-flash-lite"


def test_piped_stdin_with_redirected_stdout_is_raw(fake, stdin_from, capfd):
    stdin_from(b"Traceback: boom")
    assert cli.main(["why is this failing?"]) == 0
    out = capfd.readouterr().out
    assert out == "Hello **world**\n" and "\x1b" not in out
    call = fake.calls[0]
    assert call["model"] == "gemini-3.8-flash"
    assert "Traceback: boom" in call["messages"][0].text


def test_empty_pipe_is_an_error(fake, stdin_from, capfd):
    stdin_from(b"")
    assert cli.main(["write a commit message"]) == 1
    assert fake.calls == []


def test_redirected_shell_request_prints_command_only(fake, capfd):
    fake.suggestions = [suggestion("du -sh .")]
    assert cli.main(["disk usage"]) == 0
    assert capfd.readouterr().out == "du -sh .\n"
    assert fake.calls[0]["model"] == "gemini-3.5-flash-lite"


def test_options_may_follow_the_request(fake):
    fake.suggestions = [suggestion()]
    assert cli.main(["list", "files", "-m", "other-model", "--private"]) == 0
    assert (fake.calls[0]["request"], fake.calls[0]["model"]) == ("list files", "other-model")


def test_print_command_accepts_dash_leading_buffer(fake, capfd):
    fake.suggestions = [suggestion()]
    assert cli.main(["--print-command", "--", "-la files please"]) == 0
    assert fake.calls[0]["request"] == "-la files please"


def test_private_mode_writes_no_database(fake, isolated_env):
    fake.suggestions = [suggestion()]
    cli.main(["--private", "list files"])
    assert not list(isolated_env.rglob("history.db"))


def test_history_saved_by_default(fake, isolated_env):
    fake.suggestions = [suggestion()]
    cli.main(["list files"])
    assert list(isolated_env.rglob("history.db"))


def test_list_models(fake, capfd):
    assert cli.main(["--list-models", "--refresh"]) == 0
    assert "gemini-3.8-flash" in capfd.readouterr().out
    assert fake.calls[0] == {"kind": "list", "refresh": True}


def test_rate_limit_exit_code(fake, capfd):
    fake.suggestions = [RateLimitError("Quota exceeded")]
    assert cli.main(["list files"]) == cli.EXIT_RATE_LIMIT
    assert "Traceback" not in capfd.readouterr().err


def test_unexpected_errors_hide_traceback_unless_debug(fake, capfd):
    fake.suggestions = [RuntimeError("kaboom")]
    assert cli.main(["list files"]) == 1
    assert "kaboom" in capfd.readouterr().err
    fake.suggestions = [RuntimeError("kaboom")]
    with pytest.raises(RuntimeError):
        cli.main(["list files", "--debug"])


def test_interactive_chat_requires_a_terminal(fake):
    assert cli.main([]) == cli.EXIT_USAGE


def test_auth_validates_before_saving(monkeypatch, stdin_from):
    from vibe import store
    from vibe.models import AuthError

    saved = []

    class Rejecting:
        def validate_key(self):
            raise AuthError("Key rejected.")

    monkeypatch.setattr(cli, "_make_client", lambda key, version: Rejecting())
    monkeypatch.setattr(store, "save_api_key", saved.append)
    stdin_from(b"bad-key\n")
    assert cli.main(["auth"]) == cli.EXIT_AUTH and saved == []


def test_parser_errors_do_not_echo_escape_bytes():
    result = run("--bad\x1b]0;x\x07")
    assert result.returncode == cli.EXIT_USAGE
    assert "\x1b" not in result.stderr and "\x07" not in result.stderr


def test_print_command_stays_plain_on_a_terminal(fake, monkeypatch):
    from fakes import Tty
    from vibe import ui as ui_mod

    out = Tty()
    monkeypatch.setattr(sys, "stdout", out)
    flushed = []
    monkeypatch.setattr(ui_mod, "discard_terminal_input", lambda: flushed.append(True))
    fake.suggestions = [suggestion("du -sh .")]
    assert cli.main(["--print-command", "--", "disk"]) == 0
    assert out.getvalue() == "du -sh .\n" and flushed == [True]
