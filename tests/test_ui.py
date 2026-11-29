from __future__ import annotations

import io
import re

import pytest

from fakes import Tty, meta, suggestion
from vibe.ui import UI, sanitize, sanitize_command, stable_split

ANSI = re.compile(r"\x1b")
DOC = "# Title\n\nSome **bold** text.\n\n```bash\necho hi\n\necho there\n```\n\n- a\n- b\n"


def strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\][^\x07]*\x07|\x1b\[[0-9;?]*[A-Za-z]", "", text)


def pipe_ui():
    return UI(stdout=io.StringIO(), stderr=io.StringIO())


def tty_ui(**kwargs):
    return UI(stdout=Tty(), stderr=Tty(), **kwargs)


def test_piped_stream_is_raw_text_without_ansi_spinner_or_footer():
    ui = pipe_ui()
    with ui.thinking():
        text = ui.stream(iter([DOC[:11], DOC[11:]]))
    ui.footer(meta())
    out = ui.stdout.getvalue()
    assert out == DOC == text
    assert not ANSI.search(out)
    assert "Thinking" not in out and "tokens" not in out
    assert ui.stderr.getvalue() == ""


def test_piped_output_neutralises_model_escape_sequences():
    ui = pipe_ui()
    ui.stream(iter(["ok\x1b]52;c;ZXZpbA==\x07\x1b[2J done"]))
    assert "\x1b" not in ui.stdout.getvalue() and "\x07" not in ui.stdout.getvalue()


def test_piped_stream_ends_with_single_newline():
    ui = pipe_ui()
    ui.stream(iter(["feat: add thing"]))
    assert ui.stdout.getvalue() == "feat: add thing\n"


def test_piped_errors_are_plain():
    ui = pipe_ui()
    ui.error("boom", "try again")
    assert ui.stderr.getvalue() == "vibe: boom\n  try again\n"
    assert ui.stdout.getvalue() == ""


def test_tty_stream_renders_markdown_once():
    ui = tty_ui()
    ui.stream(iter(list(DOC)))
    out = ui.stdout.getvalue()
    assert ANSI.search(out)
    plain = strip_ansi(out)
    assert "**bold**" not in plain
    assert "echo hi" in plain and "echo there" in plain


def test_tty_stream_keeps_partial_output_when_interrupted():
    def chunks():
        yield "partial answer"
        raise KeyboardInterrupt

    ui = tty_ui()
    with pytest.raises(KeyboardInterrupt):
        ui.stream(chunks())
    assert "partial answer" in strip_ansi(ui.stdout.getvalue())


@pytest.mark.parametrize("quiet,footer,shown", [(False, True, True), (True, True, False),
                                                (False, False, False)])
def test_footer_visibility(quiet, footer, shown):
    ui = tty_ui(quiet=quiet, footer=footer)
    ui.footer(meta("m1"))
    assert ("m1 · 0.8s · 412 in / 128 out tokens" in strip_ansi(ui.stdout.getvalue())) is shown


@pytest.mark.parametrize("risk,label", [("safe", "SAFE"), ("caution", "CAUTION"),
                                        ("destructive", "DESTRUCTIVE"), ("???", "CAUTION")])
def test_card_shows_text_risk_label(risk, label):
    ui = tty_ui()
    ui.command_card(suggestion("ls", warnings=["touches [red]disk[/]"]), risk, ["why"])
    plain = strip_ansi(ui.stdout.getvalue())
    assert label in plain and "ls" in plain and "local guard: why" in plain
    assert "[red]disk[/]" in plain  # model text is never parsed as markup


@pytest.mark.parametrize("width", ["40", "80", "200"])
def test_card_and_action_bar_fit_the_terminal(width, monkeypatch):
    monkeypatch.setenv("COLUMNS", width)
    ui = tty_ui()
    ui.command_card(suggestion("find . -type f " + "-name '*.log' " * 12), "caution")
    ui.action_bar([("⏎/r", "run"), ("e", "edit"), ("c", "copy"), ("?", "explain"),
                   ("q", "cancel")])
    for line in strip_ansi(ui.stdout.getvalue()).splitlines():
        assert len(line) <= min(int(width), 100)


def test_no_color_is_respected(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    ui = tty_ui()
    ui.command_card(suggestion(), "safe")
    assert not re.search(r"\x1b\[[0-9;]*(38|48);", ui.stdout.getvalue())


def test_sanitize_strips_controls_and_bidi():
    assert sanitize("a\x1b[31mb‮c\r\nd\te") == "a[31mbc\nd\te"
    assert sanitize_command("  rm​ -r x \r") == "rm -r x"


def test_stable_split_respects_fences_and_lists():
    assert stable_split("para") == 0
    assert stable_split("one\n\ntwo") == 5
    assert stable_split("```\na\n\nb\n```\n") == 0
    assert stable_split("- a\n\n  more of a\n") == 0
    assert stable_split("````\n```\n\nx\n````\n\nafter") == len("````\n```\n\nx\n````\n\n")
