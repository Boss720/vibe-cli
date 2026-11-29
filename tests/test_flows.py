from __future__ import annotations

import io
from pathlib import Path

import pytest

from fakes import FakeClient, Tty, suggestion
from vibe import flows
from vibe import ui as ui_mod
from vibe.models import ExecResult, RateLimitError, VibeError
from vibe.runner import run_command
from vibe.store import Config, History
from vibe.ui import UI


@pytest.fixture
def harness(monkeypatch):
    """An interactive app whose keys, typed lines and executions are scripted."""
    state = {"keys": [], "lines": [], "ran": [], "results": [], "copied": []}

    def fake_run(command, shell, sink=None):
        state["ran"].append(command)
        return state["results"].pop(0) if state["results"] else ExecResult(0)

    monkeypatch.setattr(ui_mod, "read_key", lambda: state["keys"].pop(0))
    monkeypatch.setattr(ui_mod, "read_line", lambda prompt: state["lines"].pop(0))
    monkeypatch.setattr(flows, "run_command", fake_run)
    monkeypatch.setattr(flows, "copy_to_clipboard",
                        lambda text, term=None: state["copied"].append(text) or "fake")

    def make(client, interactive=True):
        app = flows.App(UI(stdout=Tty(), stderr=Tty()), Config(), client,
                        History(enabled=False), interactive=interactive)
        return app

    state["app"] = make
    return state


def test_enter_runs_a_safe_command(harness):
    harness["keys"] = ["enter"]
    code = flows.shell_card(harness["app"](FakeClient([suggestion("ls")])), "list", "m")
    assert code == 0 and harness["ran"] == ["ls"]


@pytest.mark.parametrize("key", ["q", "esc"])
def test_cancel_runs_nothing(harness, key):
    harness["keys"] = [key]
    assert flows.shell_card(harness["app"](FakeClient([suggestion()])), "list", "m") == 0
    assert harness["ran"] == []


def test_unknown_keys_are_ignored(harness):
    harness["keys"] = ["z", "", "y", "q"]
    flows.shell_card(harness["app"](FakeClient([suggestion()])), "list", "m")
    assert harness["ran"] == []


def test_non_interactive_never_executes(harness):
    app = harness["app"](FakeClient([suggestion()]), interactive=False)
    assert flows.shell_card(app, "list", "m") == 0
    assert harness["ran"] == []


@pytest.mark.parametrize("typed", ["", "y", "no", "yes please"])
def test_destructive_needs_literal_yes(harness, typed):
    harness["keys"] = ["enter", "q"]
    harness["lines"] = [typed]
    client = FakeClient([suggestion("rm -rf build", "safe")])  # model is wrong on purpose
    flows.shell_card(harness["app"](client), "clean", "m")
    assert harness["ran"] == []


def test_destructive_runs_after_yes(harness):
    harness["keys"] = ["r"]
    harness["lines"] = ["yes"]
    flows.shell_card(harness["app"](FakeClient([suggestion("rm -rf build")])), "clean", "m")
    assert harness["ran"] == ["rm -rf build"]


def test_model_destructive_verdict_alone_also_gates(harness):
    harness["keys"] = ["enter", "q"]
    harness["lines"] = [""]
    client = FakeClient([suggestion("./nuke.sh", "destructive")])
    flows.shell_card(harness["app"](client), "x", "m")
    assert harness["ran"] == []


def test_edit_rechecks_the_local_guard(harness, monkeypatch):
    monkeypatch.setattr(flows, "_edit_command", lambda command: "rm -rf /tmp/x")
    harness["keys"] = ["e", "enter", "q"]
    harness["lines"] = [""]
    flows.shell_card(harness["app"](FakeClient([suggestion("ls")])), "x", "m")
    assert harness["ran"] == []


def test_editing_cannot_lower_the_model_verdict(harness, monkeypatch):
    monkeypatch.setattr(flows, "_edit_command", lambda command: "echo ok")
    harness["keys"] = ["e", "enter", "q"]
    harness["lines"] = [""]
    client = FakeClient([suggestion("./nuke.sh", "destructive")])
    flows.shell_card(harness["app"](client), "x", "m")
    assert harness["ran"] == []


def test_copy_and_explain_return_to_the_menu(harness):
    harness["keys"] = ["c", "?", "q"]
    client = FakeClient([suggestion("ls")])
    flows.shell_card(harness["app"](client), "x", "m")
    assert harness["copied"] == ["ls"]
    assert [c["kind"] for c in client.calls] == ["suggest", "explain"]


def test_fix_loop_sends_failure_back(harness):
    harness["keys"] = ["enter", "f", "enter"]
    harness["results"] = [ExecResult(2, "bad flag"), ExecResult(0)]
    client = FakeClient([suggestion("ls --bad"), suggestion("ls")])
    assert flows.shell_card(harness["app"](client), "x", "m") == 0
    assert harness["ran"] == ["ls --bad", "ls"]
    repair = client.calls[1]
    assert (repair["failed_command"], repair["stderr"], repair["exit_code"]) == (
        "ls --bad", "bad flag", 2)


def test_declining_fix_returns_exit_code(harness):
    harness["keys"] = ["enter", "q"]
    harness["results"] = [ExecResult(7, "nope")]
    assert flows.shell_card(harness["app"](FakeClient([suggestion()])), "x", "m") == 7


def test_interrupted_command_does_not_offer_fix(harness):
    harness["keys"] = ["enter"]
    harness["results"] = [ExecResult(130, "", True)]
    assert flows.shell_card(harness["app"](FakeClient([suggestion()])), "x", "m") == 130


def test_model_text_is_sanitised_before_execution(harness):
    harness["keys"] = ["enter"]
    client = FakeClient([suggestion("echo \x1b[8mhidden‮")])
    flows.shell_card(harness["app"](client), "x", "m")
    assert harness["ran"] == ["echo [8mhidden"]


def test_429_offers_flash_lite_fallback(harness):
    harness["keys"] = ["f", "q"]
    client = FakeClient([RateLimitError("slow down", model="big"), suggestion()])
    flows.shell_card(harness["app"](client), "x", "big-model")
    assert [c["model"] for c in client.calls] == ["big-model", "gemini-3.5-flash-lite"]


def test_429_cancel(harness):
    harness["keys"] = ["q"]
    client = FakeClient([RateLimitError("slow down")])
    with pytest.raises(flows.Cancelled):
        flows.shell_card(harness["app"](client), "x", "big-model")


def test_429_retry_counts_down(harness, monkeypatch):
    slept = []
    monkeypatch.setattr(flows.time, "sleep", slept.append)
    harness["keys"] = ["r", "q"]
    client = FakeClient([RateLimitError("slow", retry_after=2.0), suggestion()])
    flows.shell_card(harness["app"](client), "x", "gemini-3.5-flash-lite")
    assert slept == [1, 1] and len(client.calls) == 2


def test_429_non_interactive_raises_with_hint(harness):
    app = harness["app"](FakeClient(errors=[RateLimitError("slow")]), interactive=False)
    with pytest.raises(RateLimitError) as caught:
        flows.ask(app, "why", "big-model")
    assert "gemini-3.5-flash-lite" in caught.value.hint


def test_print_command_is_plain_and_warns_on_stderr():
    ui = UI(stdout=io.StringIO(), stderr=io.StringIO())
    app = flows.App(ui, Config(), FakeClient([suggestion("rm -rf x")]), History(enabled=False))
    assert flows.print_command(app, "clean", "m") == 0
    assert ui.stdout.getvalue() == "rm -rf x\n"
    assert "DESTRUCTIVE" in ui.stderr.getvalue()


def test_ask_pipes_data_as_untrusted_block():
    ui = UI(stdout=io.StringIO(), stderr=io.StringIO())
    client = FakeClient(chunks=["fix: thing"])
    app = flows.App(ui, Config(), client, History(enabled=False))
    flows.ask(app, "write a commit", "m", "diff --git a b")
    assert ui.stdout.getvalue() == "fix: thing\n"
    call = client.calls[0]
    assert "<piped_input>\ndiff --git a b\n</piped_input>" in call["messages"][0].text
    assert "no Markdown code fences" in call["system"]


def test_history_does_not_store_piped_data(tmp_path: Path):
    history = History(path=tmp_path / "h.db")
    app = flows.App(UI(stdout=io.StringIO(), stderr=io.StringIO()), Config(),
                    FakeClient(), history)
    flows.ask(app, "why", "m", "SUPERSECRET")
    history.close()
    assert b"SUPERSECRET" not in (tmp_path / "h.db").read_bytes()


def test_read_piped_truncates_the_middle():
    data = b"H" * 50 + b"m" * 1000 + b"T" * 50
    text, truncated = flows.read_piped(io.BytesIO(data), head=50, tail=50)
    assert truncated and text.startswith("H" * 50) and text.endswith("T" * 50)
    assert "m" not in text.replace("omitted", "").replace("middle", "")
    assert flows.read_piped(io.BytesIO(b"abc")) == ("abc", False)


def test_read_piped_rejects_binary():
    with pytest.raises(VibeError):
        flows.read_piped(io.BytesIO(b"\x7fELF\x00\x00"))


def test_run_command_streams_and_captures_stderr():
    sink = io.BytesIO()
    result = run_command("echo oops >&2; exit 3", "bash", sink)
    assert result.exit_code == 3 and "oops" in result.stderr_tail
    assert b"oops" in sink.getvalue() and not result.interrupted


def test_run_command_does_not_hang_on_background_children():
    result = run_command("sleep 3 & exit 0", "bash", io.BytesIO())
    assert result.exit_code == 0


@pytest.mark.parametrize("mode", ["ask", "print", "card"])
def test_nothing_from_piped_exchanges_is_persisted(tmp_path: Path, harness, mode):
    history = History(path=tmp_path / "h.db")
    client = FakeClient([suggestion("echo ECHOED-SECRET")], chunks=["ECHOED-SECRET"])
    app = flows.App(UI(stdout=io.StringIO(), stderr=io.StringIO()), Config(), client,
                    history, interactive=False)
    if mode == "ask":
        flows.ask(app, "why", "m", "ECHOED-SECRET")
    elif mode == "print":
        flows.print_command(app, "why", "m", "ECHOED-SECRET")
    else:
        flows.shell_card(app, "why", "m", "ECHOED-SECRET")
    assert history.list_sessions() == []
    history.close()
