"""Run approved commands and talk to the clipboard."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import threading
from typing import Any, BinaryIO

from vibe.models import ExecResult, VibeError

STDERR_TAIL_BYTES = 8000


def shell_argv(shell: str, command: str) -> list[str]:
    """Argument vector that runs ``command`` in the user's shell."""
    if shell in ("powershell", "pwsh"):
        exe = shutil.which("pwsh") or shutil.which("powershell")
        if not exe:
            raise VibeError("PowerShell was not found on PATH.")
        return [exe, "-NoProfile", "-Command", command]
    if shell == "cmd":
        return [os.environ.get("COMSPEC", "cmd.exe"), "/c", command]
    exe = shutil.which(shell) if shell in ("bash", "zsh", "fish", "sh", "dash", "ksh") else None
    exe = exe or shutil.which("bash") or shutil.which("sh")
    if not exe:
        raise VibeError(f"Shell '{shell}' was not found on PATH.")
    return [exe, "-c", command]


def run_command(command: str, shell: str, stderr_sink: BinaryIO | None = None) -> ExecResult:
    """Execute with live output, keeping the tail of stderr for the fix loop.

    stdin and stdout are inherited so interactive programs keep working.
    """
    sink = stderr_sink if stderr_sink is not None else getattr(sys.stderr, "buffer", None)
    tail = bytearray()
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        proc = subprocess.Popen(shell_argv(shell, command), stderr=subprocess.PIPE)
    except OSError as exc:
        raise VibeError(f"Could not start the shell: {exc}") from exc

    def pump() -> None:
        assert proc.stderr is not None
        while True:
            try:
                data = os.read(proc.stderr.fileno(), 4096)
            except (OSError, ValueError):
                return
            if not data:
                return
            tail.extend(data)
            del tail[:-STDERR_TAIL_BYTES]
            if sink is not None:
                try:
                    sink.write(data)
                    sink.flush()
                except (OSError, ValueError):
                    pass

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()

    interrupted = False

    def on_sigint(_signum: int, _frame: Any) -> None:
        # The child shares our process group and receives the signal itself.
        # A Python handler (unlike SIG_IGN) is not inherited by children.
        nonlocal interrupted
        interrupted = True

    in_main = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGINT, on_sigint) if in_main else None
    try:
        code = proc.wait()
    finally:
        if in_main:
            signal.signal(signal.SIGINT, previous)
    reader.join(timeout=0.5)  # background children may hold stderr open

    if code < 0:
        interrupted = interrupted or -code == signal.SIGINT
        code = 128 - code
    return ExecResult(
        exit_code=code,
        stderr_tail=bytes(tail).decode("utf-8", errors="replace"),
        interrupted=interrupted or code == 130,
    )


def copy_to_clipboard(text: str, terminal: Any = None) -> str | None:
    """Copy ``text``; return the method used, or None when nothing worked."""
    candidates: list[list[str]] = []
    if sys.platform == "darwin":
        candidates.append(["pbcopy"])
    elif os.name == "nt":
        candidates.append(["clip"])
    else:
        if os.environ.get("WAYLAND_DISPLAY"):
            candidates.append(["wl-copy"])
        if os.environ.get("DISPLAY"):
            candidates += [["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]]
        candidates.append(["clip.exe"])  # WSL

    for argv in candidates:
        if not shutil.which(argv[0]):
            continue
        encoding = "utf-16" if argv[0].startswith("clip") else "utf-8"
        try:
            # Output is discarded: xclip stays alive to serve the selection and
            # would otherwise keep captured pipes open.
            subprocess.run(
                argv, input=text.encode(encoding), check=True, timeout=3,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return argv[0]
        except (OSError, subprocess.SubprocessError):
            continue

    if terminal is not None and terminal.isatty():
        # OSC 52 works over SSH in many terminals; there is no acknowledgement.
        import base64

        payload = base64.b64encode(text.encode("utf-8")).decode("ascii")
        terminal.write(f"\x1b]52;c;{payload}\x07")
        terminal.flush()
        return "terminal (OSC 52, unconfirmed)"
    return None
