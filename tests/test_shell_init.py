from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from vibe.models import VibeError
from vibe.shell_init import SUPPORTED, render_init


@pytest.mark.parametrize("shell", SUPPORTED)
def test_snippet_uses_print_command_and_never_executes(shell):
    snippet = render_init(shell)
    assert "--print-command --" in snippet and "VIBE_SHELL" in snippet
    assert "@" not in snippet.replace("$@", "")  # every placeholder was filled
    for forbidden in ("accept-line", "AcceptLine", "Invoke-Expression $", "eval \"$output"):
        assert forbidden not in snippet


@pytest.mark.parametrize("shell,binding", [
    ("zsh", "bindkey '^O' _vibe_widget"),
    ("bash", '"\\C-o": _vibe_widget'),
    ("fish", "bind \\co _vibe_widget"),
    ("powershell", "-Chord 'Ctrl+o'"),
])
def test_key_binding_syntax(shell, binding):
    assert binding in render_init(shell, key="Ctrl-O")


def test_powershell_uses_ref_buffer_api():
    snippet = render_init("pwsh")
    assert "GetBufferState([ref]$line, [ref]$cursor)" in snippet
    assert "Replace(0, $line.Length, $result)" in snippet


@pytest.mark.parametrize("key", ["alt-g", "ctrl-gh", "f1", "ctrl-[", "ctrl-c", "ctrl-d",
                                 "ctrl-i", "ctrl-j", "ctrl-m", "ctrl-q", "ctrl-s", "ctrl-z"])
def test_bad_keys(key):
    with pytest.raises(VibeError):
        render_init("bash", key=key)


@pytest.mark.parametrize("command", ["vibe; rm -rf /", "v$(id)", "v`id`", "a|b", "-x", "a b", ""])
def test_bad_command_names(command):
    with pytest.raises(VibeError):
        render_init("bash", command)


def test_unknown_shell():
    with pytest.raises(VibeError):
        render_init("tcsh")


def test_bash_syntax():
    result = subprocess.run(["bash", "-n"], input=render_init("bash"), text=True,
                            capture_output=True)
    assert result.returncode == 0, result.stderr


def run_widget(tmp_path: Path, stub: str, line: str) -> subprocess.CompletedProcess:
    """Source the snippet in bash, call the widget with ``line`` and print the buffer."""
    fake = tmp_path / "vibe"
    fake.write_text("#!/bin/bash\n" + stub)
    fake.chmod(0o755)
    script = tmp_path / "run.sh"
    script.write_text(
        render_init("bash")
        + 'READLINE_LINE=$1\nREADLINE_POINT=0\n_vibe_widget\n'
        + 'printf "LINE=%s|POINT=%s" "$READLINE_LINE" "$READLINE_POINT"\n'
    )
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", TMPDIR=str(tmp_path))
    return subprocess.run(["bash", str(script), line], env=env, cwd=tmp_path,
                          capture_output=True, text=True, timeout=10)


def test_bash_replaces_line_without_executing(tmp_path):
    marker = tmp_path / "executed"
    result = run_widget(tmp_path, f'echo "touch {marker}"\n', "make a marker")
    command = f"touch {marker}"
    assert result.stdout == f"LINE={command}|POINT={len(command)}"
    assert not marker.exists()


def test_bash_passes_buffer_as_one_unevaluated_argument(tmp_path):
    request = f"say $(touch {tmp_path}/pwned) 'quoted'; `id`"
    stub = f'printf "%s\\n" "$VIBE_SHELL" "$@" > {tmp_path}/args\necho ok\n'
    run_widget(tmp_path, stub, request)
    assert (tmp_path / "args").read_text() == f"bash\n--print-command\n--\n{request}\n"
    assert not (tmp_path / "pwned").exists()


def test_bash_failure_keeps_line_and_shows_error(tmp_path):
    result = run_widget(tmp_path, 'echo "vibe: no key" >&2\nexit 3\n', "list files")
    assert result.stdout == "LINE=list files|POINT=0"
    assert "vibe: no key" in result.stderr
    assert not list(tmp_path.glob("vibe.??????"))  # temp file removed


def test_bash_shows_destructive_warning_on_success(tmp_path):
    stub = 'echo "rm -rf x"\necho "vibe: DESTRUCTIVE command" >&2\n'
    result = run_widget(tmp_path, stub, "clean")
    assert result.stdout.startswith("LINE=rm -rf x|")
    assert "DESTRUCTIVE" in result.stderr


def test_bash_blank_line_is_noop(tmp_path):
    result = run_widget(tmp_path, f"touch {tmp_path}/called\n", "   ")
    assert result.stdout == "LINE=   |POINT=0"
    assert not (tmp_path / "called").exists()
