from __future__ import annotations

import re

import pytest

from fakes import FakeClient, Tty
from vibe import repl as repl_mod
from vibe.flows import App
from vibe.models import RateLimitError, VibeError
from vibe.repl import Repl, fuzzy_matches, last_code_block
from vibe.store import Config, History, load_config
from vibe.ui import UI


@pytest.fixture
def make(tmp_path):
    def build(client=None, history=None, interactive=False):
        client = client or FakeClient()
        app = App(UI(stdout=Tty(), stderr=Tty()), Config(), client,
                  history or History(path=tmp_path / "h.db"), interactive=interactive)
        return Repl(app, "gemini-3.8-flash")

    return build


def output(repl) -> str:
    raw = repl.ui.stdout.getvalue() + repl.ui.stderr.getvalue()
    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", raw)


def test_conversation_is_kept_and_persisted(make):
    repl = make()
    assert repl.handle("hi") and repl.handle("again")
    assert [m.role for m in repl.messages] == ["user", "model", "user", "model"]
    assert len(repl.app.history.load_messages(repl.session)) == 4
    assert len(repl.app.client.calls[-1]["messages"]) == 3
    assert "412 in / 128 out" in output(repl)


def test_failed_turn_is_not_kept(make):
    repl = make(FakeClient(errors=[KeyboardInterrupt()]))
    repl.handle("hi")
    assert repl.messages == [] and repl.session is None


def test_rate_limit_in_chat_raises_cleanly_when_not_interactive(make):
    repl = make(FakeClient(errors=[RateLimitError("slow")]))
    with pytest.raises(RateLimitError):
        repl.send("hi")
    assert repl.messages == []


@pytest.mark.parametrize("line", ["/exit", "/quit"])
def test_exit(make, line):
    assert make().handle(line) is False


def test_paths_are_sent_as_chat(make):
    repl = make()
    repl.handle("/usr/bin/env is what?")
    assert repl.app.client.calls[0]["kind"] == "stream"


def test_unknown_command(make):
    repl = make()
    repl.handle("/nope")
    assert "Unknown command" in output(repl) and repl.app.client.calls == []


def test_model_switch_fuzzy_and_persisted(make):
    repl = make()
    repl.handle("/model lite")
    assert repl.model == "gemini-3.5-flash-lite"
    assert load_config().chat_model == "gemini-3.5-flash-lite"


def test_model_rejects_unknown_and_ambiguous(make):
    repl = make()
    repl.handle("/model gemini")
    repl.handle("/model gpt-9")
    assert repl.model == "gemini-3.8-flash"


def test_model_refresh(make):
    repl = make()
    repl.handle("/model --refresh gemini-3.5-flash-lite")
    assert repl.app.client.calls[0] == {"kind": "list", "refresh": True}


def test_think(make):
    repl = make()
    repl.handle("/think high")
    repl.handle("/think ludicrous")
    repl.handle("hi")
    assert repl.app.client.calls[0]["think"] == "high"


def test_copy_reply_and_code(make, monkeypatch):
    copied = []
    monkeypatch.setattr(repl_mod, "copy_to_clipboard",
                        lambda text, term=None: copied.append(text) or "fake")
    repl = make(FakeClient(chunks=["Run:\n```sh\nls\n```\n"]))
    repl.handle("hi")
    repl.handle("/copy")
    repl.handle("/copy code")
    assert copied == ["Run:\n```sh\nls\n```\n", "ls"]


def test_clear_starts_new_session(make):
    repl = make()
    repl.handle("one")
    first = repl.session
    repl.handle("/clear")
    repl.handle("two")
    assert repl.session != first and len(repl.messages) == 2


def test_history_resume(make):
    repl = make()
    repl.handle("remember me")
    first = repl.session
    repl.handle("/clear")
    repl.handle(f"/history {first}")
    assert repl.session == first and repl.messages[0].text == "remember me"


def test_usage_and_help(make):
    repl = make()
    repl.handle("hi")
    repl.handle("/usage")
    repl.handle("/help")
    text = output(repl)
    assert "412" in text and "/history" in text


def test_cmd_opens_shell_card(make, monkeypatch):
    seen = []
    monkeypatch.setattr(repl_mod, "shell_card",
                        lambda app, request, model: seen.append((request, model)))
    make().handle("/cmd show disk usage")
    assert seen == [("show disk usage", "gemini-3.5-flash-lite")]


def test_helpers():
    assert last_code_block("```\na\n```\ntext\n~~~py\nb\n~~~\n") == "b"
    assert last_code_block("none") == ""
    assert fuzzy_matches("38f", ["gemini-3.8-flash", "other"]) == ["gemini-3.8-flash"]


@pytest.mark.parametrize("error", [VibeError("server down"), RateLimitError("slow")])
def test_chat_errors_keep_the_repl_alive(make, error):
    repl = make(FakeClient(errors=[error]))
    assert repl.handle("hi") is True
    assert error.message in output(repl) and repl.messages == []


def test_private_mode_saves_no_preferences(make, isolated_env):
    repl = make()
    repl.private = True
    repl.handle("/think high")
    repl.handle("/model lite")
    assert repl.app.think == "high" and repl.model == "gemini-3.5-flash-lite"
    assert not list(isolated_env.rglob("config.toml"))


def test_history_lists_only_chat_sessions(make):
    repl = make()
    shell = repl.app.history.new_session("shell", "ls")
    repl.app.history.add_message(shell, "user", "ls")
    repl.handle(f"/history {shell}")
    assert repl.session is None and repl.messages == []
