"""Terminal presentation: theme, command cards, streaming Markdown, single-key input.

``rich`` is imported lazily so that raw pipe output never pays for it.
"""

from __future__ import annotations

import os
import re
import sys
import time
from contextlib import contextmanager
from typing import Any, Iterable, Iterator, TextIO

from vibe.models import CommandSuggestion, RateLimitError, ResponseMeta, VibeError

# Design tokens. Every colour is paired with a glyph or word, so meaning never
# depends on colour alone. Pill foregrounds are picked for >= 4.5:1 contrast.
CYAN = "#22d3ee"
VIOLET = "#a78bfa"
EMERALD = "#34d399"
AMBER = "#fbbf24"
CRIMSON = "#fb7185"
CRIMSON_BG = "#be123c"
MUTED = "#94a3b8"

THEME = {
    "vibe.accent": f"bold {CYAN}",
    "vibe.alt": f"bold {VIOLET}",
    "vibe.muted": MUTED,
    "vibe.ok": EMERALD,
    "vibe.warn": AMBER,
    "vibe.error": f"bold {CRIMSON}",
    "vibe.key": f"bold {CYAN}",
    "markdown.h1": f"bold {CYAN}",
    "markdown.h2": f"bold {CYAN}",
    "markdown.h3": f"bold {VIOLET}",
    "markdown.code": f"bold {VIOLET}",
    "markdown.item.bullet": CYAN,
    "markdown.item.number": CYAN,
}

RISK_STYLES = {
    # risk: (pill label, pill style, border colour)
    "safe": (" ● SAFE ", f"bold #022c22 on {EMERALD}", EMERALD),
    "caution": (" ▲ CAUTION ", f"bold #1c1300 on {AMBER}", AMBER),
    "destructive": (" ✖ DESTRUCTIVE ", f"bold #ffffff on {CRIMSON_BG}", CRIMSON),
}

CODE_THEME = "dracula"
MAX_CARD_WIDTH = 100

# C0 (except tab/newline), DEL, C1, and bidirectional overrides that can make a
# command read differently from what runs.
_UNSAFE_CHARS = re.compile(
    "[\x00-\x08\x0b-\x1f\x7f-\x9f‎‏‪-‮⁦-⁩﻿]"
)
_ZERO_WIDTH = re.compile("[​-‍⁠]")


def sanitize(text: str) -> str:
    """Remove characters that could drive or deceive the terminal."""
    return _UNSAFE_CHARS.sub("", text.replace("\r\n", "\n"))


def sanitize_command(text: str) -> str:
    """Like :func:`sanitize`, also dropping zero-width characters."""
    return _ZERO_WIDTH.sub("", sanitize(text)).strip()


def format_footer(meta: ResponseMeta) -> str:
    parts = [meta.model or "gemini", f"{meta.seconds:.1f}s"]
    if meta.usage.input_tokens or meta.usage.output_tokens:
        parts.append(f"{meta.usage.input_tokens} in / {meta.usage.output_tokens} out tokens")
    return " · ".join(parts)


def stable_split(text: str) -> int:
    """Index up to which streamed Markdown can be rendered permanently.

    That is the last blank line outside a code fence that is followed by an
    unindented line (indented lines may continue a list item).
    """
    fence = ""
    boundary = 0
    offset = 0
    blank_seen = False
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if blank_seen and not fence and stripped and line[0] not in " \t":
            boundary = offset
        marker = re.match(r"(`{3,}|~{3,})", stripped)
        if marker:
            token = marker.group(1)
            if not fence:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence) and stripped.strip() == token:
                fence = ""
        blank_seen = not stripped and line.endswith("\n")
        offset += len(line)
    return boundary


class UI:
    """All user-visible output goes through here."""

    def __init__(
        self,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
        quiet: bool = False,
        footer: bool = True,
        force_tty: bool | None = None,
    ) -> None:
        self.stdout = stdout or sys.stdout
        self.stderr = stderr or sys.stderr
        self.out_tty = _isatty(self.stdout) if force_tty is None else force_tty
        self.err_tty = _isatty(self.stderr) if force_tty is None else force_tty
        self.show_footer = footer and not quiet
        self.quiet = quiet
        self._console: Any = None
        self._err_console: Any = None

    # -- consoles -----------------------------------------------------------

    def _make_console(self, stream: TextIO, tty: bool) -> Any:
        from rich.console import Console
        from rich.theme import Theme

        return Console(
            file=stream,
            theme=Theme(THEME),
            force_terminal=tty,
            no_color=True if "NO_COLOR" in os.environ else None,
            highlight=False,
        )

    @property
    def console(self) -> Any:
        if self._console is None:
            self._console = self._make_console(self.stdout, self.out_tty)
        return self._console

    @property
    def err_console(self) -> Any:
        if self._err_console is None:
            self._err_console = self._make_console(self.stderr, self.err_tty)
        return self._err_console

    # -- plain output -------------------------------------------------------

    def raw(self, text: str) -> None:
        """Write undecorated text to stdout."""
        self.stdout.write(sanitize(text))
        self.stdout.flush()

    def _message(self, glyph: str, text: str, style: str, hint: str = "") -> None:
        text, hint = sanitize(text), sanitize(hint)
        if not self.err_tty:
            self.stderr.write(f"vibe: {text}\n" + (f"  {hint}\n" if hint else ""))
            self.stderr.flush()
            return
        from rich.table import Table
        from rich.text import Text

        grid = Table.grid(padding=(0, 1))
        grid.add_column(no_wrap=True)
        grid.add_column(overflow="fold")
        grid.add_row(Text(glyph, style=style), Text(text, style=style))
        if hint:
            grid.add_row("", Text(hint, style="vibe.muted"))
        self.err_console.print(grid)

    def info(self, text: str) -> None:
        self._message("◇", text, "vibe.muted")

    def success(self, text: str) -> None:
        self._message("✔", text, "vibe.ok")

    def warn(self, text: str, hint: str = "") -> None:
        self._message("▲", text, "vibe.warn", hint)

    def error(self, error: VibeError | str, hint: str = "") -> None:
        if isinstance(error, VibeError):
            self._message("✖", error.message, "vibe.error", hint or error.hint)
        else:
            self._message("✖", str(error), "vibe.error", hint)

    def rate_limit(self, error: RateLimitError) -> None:
        detail = error.message
        if error.daily:
            detail += " (daily quota: resets at midnight Pacific time)"
        elif error.retry_after:
            detail += f" (retry in about {int(error.retry_after + 0.999)}s)"
        self.warn(detail, error.hint)

    # -- command card -------------------------------------------------------

    def command_card(
        self,
        suggestion: CommandSuggestion,
        risk: str,
        reasons: Iterable[str] = (),
        shell: str = "bash",
        title: str = "COMMAND",
    ) -> None:
        from rich.console import Group
        from rich.panel import Panel
        from rich.syntax import Syntax
        from rich.table import Table
        from rich.text import Text

        label, pill_style, border = RISK_STYLES.get(risk, RISK_STYLES["caution"])
        lexer = {"powershell": "powershell", "fish": "fish"}.get(shell, "bash")

        code = Table.grid(padding=(0, 1))
        code.add_column(no_wrap=True)
        code.add_column(ratio=1)
        code.expand = True
        code.add_row(
            Text("❯", style="vibe.accent"),
            Syntax(
                sanitize_command(suggestion.command),
                lexer,
                theme=CODE_THEME,
                background_color="default",
                word_wrap=True,
            ),
        )
        body: list[Any] = [code]
        if suggestion.explanation:
            body += [Text(""), Text(sanitize(suggestion.explanation))]

        notes = [("▲", "vibe.warn", w) for w in suggestion.warnings]
        notes += [("◆", "vibe.error" if risk == "destructive" else "vibe.warn",
                   f"local guard: {r}") for r in reasons]
        if notes:
            grid = Table.grid(padding=(0, 1))
            grid.add_column(no_wrap=True)
            grid.add_column(overflow="fold")
            for glyph, style, note in notes:
                grid.add_row(Text(glyph, style=style), Text(sanitize(note), style=style))
            body += [Text(""), grid]

        header = Text.assemble((f"◢ VIBE // {title} ", "vibe.accent"), (label, pill_style))
        self.console.print(
            Panel(
                Group(*body),
                title=header,
                title_align="left",
                border_style=border,
                padding=(1, 2),
                width=min(self.console.width, MAX_CARD_WIDTH),
            )
        )

    def action_bar(self, actions: Iterable[tuple[str, str]]) -> None:
        """Print ``[key] label`` pairs, wrapping between pairs on narrow screens."""
        from rich.text import Text

        width = min(self.console.width, MAX_CARD_WIDTH)
        line = Text(" ")
        for key, label in actions:
            item = Text.assemble((f"[{key}]", "vibe.key"), f" {label}   ")
            if len(line.plain) > 1 and len(line.plain) + len(item.plain.rstrip()) > width:
                self.console.print(line)
                line = Text(" ")
            line.append_text(item)
        self.console.print(line)

    def exit_status(self, code: int) -> None:
        from rich.text import Text

        if code == 0:
            self.console.print(Text(" ✔ exit 0", style="vibe.ok"))
        else:
            self.console.print(Text(f" ✖ command failed with exit code {code}", style="vibe.error"))

    def rule(self, label: str) -> None:
        from rich.rule import Rule
        from rich.text import Text

        self.console.print(Rule(Text(label, style="vibe.muted"), style="vibe.muted", align="left"))

    # -- progress, streaming, footer ----------------------------------------

    @contextmanager
    def thinking(self, label: str = "Thinking…") -> Iterator[None]:
        """Braille spinner on a TTY; silent otherwise."""
        if not self.out_tty:
            yield
            return
        with self.console.status(f"[vibe.muted]{label}[/]", spinner="dots", spinner_style=CYAN):
            yield

    def stream(self, chunks: Iterable[str]) -> str:
        """Render a response as it arrives and return the sanitized text."""
        if not self.out_tty:
            return self._stream_raw(chunks)
        return self._stream_markdown(chunks)

    def _stream_raw(self, chunks: Iterable[str]) -> str:
        text = ""
        for chunk in chunks:
            clean = sanitize(chunk)
            text += clean
            self.stdout.write(clean)
            self.stdout.flush()
        if text and not text.endswith("\n"):
            self.stdout.write("\n")
            self.stdout.flush()
        return text

    def _markdown(self, text: str) -> Any:
        from rich.markdown import Markdown

        # hyperlinks=False keeps real URLs visible instead of hiding them
        # behind model-chosen link text.
        return Markdown(text, code_theme=CODE_THEME, hyperlinks=False)

    def _stream_markdown(self, chunks: Iterable[str]) -> str:
        from rich.live import Live
        from rich.segment import Segment, Segments
        from rich.spinner import Spinner
        from rich.text import Text

        console = self.console
        text = ""
        done = 0  # characters already printed permanently
        blocks = 0

        def tail_view(pending: str) -> Any:
            # Only the unfinished block is redrawn, clipped to the screen, so
            # long answers never flicker or duplicate lines.
            lines = console.render_lines(self._markdown(pending), console.options, pad=False)
            limit = max(console.height - 2, 4)
            segments: list[Any] = []
            for line in lines[-limit:]:
                segments.extend(line)
                segments.append(Segment.line())
            return Segments(segments)

        def commit(block: str) -> None:
            nonlocal blocks
            if not block.strip():
                return
            if blocks:
                console.print()
            # Blocks render with uneven outer margins; trim them so that exactly
            # one blank line separates blocks.
            lines = console.render_lines(self._markdown(block), console.options, pad=False)
            while lines and _blank(lines[0]):
                lines.pop(0)
            while lines and _blank(lines[-1]):
                lines.pop()
            segments: list[Any] = []
            for line in lines:
                segments.extend(line)
                segments.append(Segment.line())
            console.print(Segments(segments), end="")
            blocks += 1

        spinner = Spinner("dots", text=Text("Thinking…", style="vibe.muted"), style=CYAN)
        live = Live(spinner, console=console, transient=True, refresh_per_second=12,
                    redirect_stdout=False, redirect_stderr=False)
        last_draw = 0.0
        live.start()
        try:
            for chunk in chunks:
                text += sanitize(chunk)
                cut = stable_split(text[done:])
                if cut:
                    live.update(Text(""))
                    commit(text[done:done + cut])
                    done += cut
                    last_draw = 0.0
                now = time.monotonic()
                if text[done:].strip() and now - last_draw >= 0.06:
                    live.update(tail_view(text[done:]), refresh=True)
                    last_draw = now
        finally:
            # Also runs on Ctrl+C or API errors, so partial output is kept.
            live.update(Text(""))
            live.stop()
            commit(text[done:])
        return text

    def footer(self, meta: ResponseMeta) -> None:
        if not (self.show_footer and self.out_tty):
            return
        from rich.text import Text

        self.console.print(
            Text(f"─ {format_footer(meta)}", style="vibe.muted"), overflow="ellipsis", no_wrap=True
        )

    def banner(self, model: str, think: str, private: bool) -> None:
        from rich.panel import Panel
        from rich.text import Text

        body = Text.assemble(
            ("◢◤ V I B E", "vibe.accent"),
            ("  //  neural shell interface\n", "vibe.alt"),
            (f"model {model}  ·  think {think}", "vibe.muted"),
            ("  ·  PRIVATE (nothing saved)" if private else "", "vibe.warn"),
            ("\n/help for commands · Alt+Enter for newline · Ctrl+D to exit", "vibe.muted"),
        )
        self.console.print(
            Panel(body, border_style=VIOLET, padding=(0, 2),
                  width=min(self.console.width, MAX_CARD_WIDTH))
        )


def _blank(line: list[Any]) -> bool:
    """True for a rendered line with no text and no background fill."""
    return all(
        not segment.text.strip() and not (segment.style and segment.style.bgcolor
                                          and not segment.style.bgcolor.is_default)
        for segment in line
    )


def _isatty(stream: Any) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError, OSError):
        return False


# -- keyboard ---------------------------------------------------------------


def reattach_tty() -> bool:
    """After consuming piped stdin, point fd 0 back at the terminal."""
    try:
        if os.isatty(0):
            return True
        device = "CONIN$" if os.name == "nt" else "/dev/tty"
        fd = os.open(device, os.O_RDWR)
    except OSError:
        return False
    os.dup2(fd, 0)
    if fd != 0:
        os.close(fd)
    sys.stdin = open(0, "r", encoding="utf-8", errors="replace", closefd=False)
    return True


def flush_input() -> None:
    """Discard type-ahead so a buffered Enter can never trigger an action."""
    try:
        if os.name == "nt":
            import msvcrt

            while msvcrt.kbhit():
                msvcrt.getwch()
        else:
            import termios

            termios.tcflush(0, termios.TCIFLUSH)
    except Exception:  # not a terminal
        pass


def discard_terminal_input() -> None:
    """Drop keys typed while a hotkey widget waited.

    Otherwise an Enter pressed during the wait would run the new line unread.
    """
    try:
        if os.name == "nt":
            return flush_input()
        import signal
        import termios

        fd = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
        try:
            # Shells may leave us outside the foreground process group.
            previous = signal.signal(signal.SIGTTOU, signal.SIG_IGN)
            try:
                termios.tcflush(fd, termios.TCIFLUSH)
            finally:
                signal.signal(signal.SIGTTOU, previous)
        finally:
            os.close(fd)
    except Exception:  # no controlling terminal
        pass


def read_key() -> str:
    """Read one keypress: a lowercase character, ``enter``, ``esc`` or ``""``.

    End of input is reported as ``esc`` so that it always cancels.
    """
    flush_input()
    if os.name == "nt":
        import msvcrt

        char = msvcrt.getwch()
        if char in ("\x00", "\xe0"):
            msvcrt.getwch()
            return ""
        return _name_key(char)

    import select
    import termios
    import tty

    try:
        saved = termios.tcgetattr(0)
    except termios.error:
        return "esc"
    try:
        tty.setcbreak(0, termios.TCSANOW)  # keeps Ctrl+C working
        data = os.read(0, 1)
        if data == b"\x1b" and select.select([0], [], [], 0.05)[0]:
            os.read(0, 32)  # swallow arrow / function key sequences
            return ""
    finally:
        termios.tcsetattr(0, termios.TCSADRAIN, saved)
    if not data:
        return "esc"
    return _name_key(data.decode("utf-8", errors="ignore"))


def _name_key(char: str) -> str:
    if char in ("\r", "\n"):
        return "enter"
    if char in ("\x1b", "\x04"):
        return "esc"
    if char == "\x03":
        raise KeyboardInterrupt
    return char.lower()


def read_line(prompt: str) -> str:
    """Read a freshly typed line from the terminal. Empty string on end of input."""
    flush_input()
    try:
        return input(prompt)
    except EOFError:
        return ""
