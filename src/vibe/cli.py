"""Fast entry point. Keep module-level imports minimal: ``--help`` must be instant."""

from __future__ import annotations

import argparse
import os
import sys

from vibe import __version__

EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_AUTH = 3
EXIT_RATE_LIMIT = 75
EXIT_INTERRUPT = 130

KEY_URL = "https://aistudio.google.com/apikey"

EPILOG = """\
examples:
  vibe "find the 10 largest files modified this week"
  cat trace.log | vibe "why is this failing?"
  git diff --staged | vibe "write a conventional commit message"
  vibe                       interactive chat
  vibe auth                  verify your API key
  eval "$(vibe --init zsh)"  bind Ctrl+G in your shell
"""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):  # type: ignore[override, no-untyped-def]
        # The message can echo arbitrary bytes from the command line.
        super().error("".join(c if c.isprintable() else "?" for c in message))


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="vibe",
        description="Plain English to shell commands, powered by NanoGPT or Google AI Studio.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("request", nargs="*", help="what you want, in plain English")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("-x", "--exec", action="store_true", dest="shell",
                      help="force shell command mode (asks before running)")
    mode.add_argument("-a", "--ask", action="store_true", help="answer a question instead")
    mode.add_argument("--print-command", action="store_true",
                      help="print only the command; never run it")
    parser.add_argument("-m", "--model", help="override the model for this run")
    parser.add_argument("--think", choices=["off", "low", "medium", "high"])
    parser.add_argument("-q", "--quiet", action="store_true", help="hide the metadata footer")
    parser.add_argument("--private", "--no-history", action="store_true", dest="private",
                        help="save nothing locally")
    parser.add_argument("--list-models", action="store_true", help="list models for your key")
    parser.add_argument("--refresh", action="store_true", help="refresh the model cache")
    parser.add_argument("--init", metavar="SHELL",
                        help="print hotkey setup for zsh, bash, fish or powershell")
    parser.add_argument("--key", default="ctrl-g", help="hotkey for --init (default: ctrl-g)")
    parser.add_argument("--debug", action="store_true", help="show tracebacks")
    parser.add_argument("--version", action="version", version=f"vibe {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["auth"] and all(a in ("--logout", "--debug") for a in argv[1:]):
        debug = "--debug" in argv
        return _guard(lambda: _auth(logout="--logout" in argv), debug)

    parser = build_parser()
    try:
        # Intermixed parsing allows options after the free-form request.
        args = (parser.parse_args(argv) if "--" in argv
                else parser.parse_intermixed_args(argv))
    except SystemExit as exc:
        return int(exc.code or 0)

    if args.init:
        def emit() -> int:
            from vibe.shell_init import render_init

            sys.stdout.write(render_init(args.init, key=args.key))
            return 0

        return _guard(emit, args.debug)
    try:
        return _guard(lambda: _run(args), args.debug)
    finally:
        if args.print_command:
            # Success or failure, the widget must come back with an empty input queue.
            from vibe.ui import discard_terminal_input

            discard_terminal_input()


def _guard(action, debug: bool) -> int:  # type: ignore[no-untyped-def]
    """Turn every failure into a clean message and exit code."""
    try:
        code = action()
        sys.stdout.flush()
        return code
    except KeyboardInterrupt:
        sys.stderr.write("\n")
        return EXIT_INTERRUPT
    except BrokenPipeError:
        # The reader went away (e.g. `| head`); silence the final flush too.
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except (OSError, ValueError):
            pass
        return 0
    except Exception as exc:
        if debug:
            raise
        from vibe.models import AuthError, RateLimitError, VibeError

        from vibe.ui import UI

        ui = UI()
        if isinstance(exc, RateLimitError):
            ui.rate_limit(exc)
            return EXIT_RATE_LIMIT
        if isinstance(exc, VibeError):
            ui.error(exc)
            return EXIT_AUTH if isinstance(exc, AuthError) else EXIT_ERROR
        ui.error(f"Unexpected {type(exc).__name__}: {exc}", "Run again with --debug for details.")
        return EXIT_ERROR


def _make_client(key: str, api_version: str):  # type: ignore[no-untyped-def]
    from vibe.client import GeminiClient
    from vibe.store import cache_dir

    return GeminiClient(key, cache_dir=cache_dir(), api_version=api_version or None)


def _make_nanogpt_client(filename: str):
    from vibe.nanogpt import NanoGPTClient, read_key
    from vibe.store import cache_dir

    return NanoGPTClient(read_key(filename), cache_dir())


def _read_secret() -> str:
    if not sys.stdin.isatty():
        return sys.stdin.readline().strip()
    from prompt_toolkit import prompt

    try:
        return prompt([("bold #22d3ee", " API key ❯ ")], is_password=True).strip()
    except EOFError:
        return ""


def _auth(logout: bool = False) -> int:
    from vibe.models import AuthError
    from vibe.store import delete_api_key, key_warnings, load_config, save_api_key
    from vibe.ui import UI

    ui = UI()
    config = load_config()
    if config.nanogpt_key_file:
        if logout:
            ui.info("The NanoGPT key is managed through nanogpt_key_file in config.toml.")
            return 0
        with ui.thinking("Validating NanoGPT key…"):
            _make_nanogpt_client(config.nanogpt_key_file).validate_key()
        ui.success("NanoGPT key verified.")
        return 0
    if logout:
        removed = delete_api_key()
        for message in key_warnings():
            ui.warn(message)
        if removed:
            ui.success("Removed the stored key from: " + ", ".join(removed))
        else:
            ui.info("No stored key found. Environment variables are not changed.")
        return 0

    ui.info(f"Create a free Google AI Studio key at {KEY_URL}")
    ui.info("Input is hidden. The key is checked once, then stored locally.")
    key = _read_secret()
    if not key:
        raise AuthError("No key entered.", "Run `vibe auth` again.")
    client = _make_client(key, config.api_version)
    with ui.thinking("Validating key…"):
        client.validate_key()
    where = save_api_key(key)
    for message in key_warnings():
        ui.warn(message)
    ui.success(f"Key verified and saved to the {where}. vibe is ready.")
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if os.environ.get(name):
            ui.warn(f"{name} is set and takes priority over the saved key.")
            break
    return 0


def _read_stdin() -> tuple[str, bool]:
    """Return (piped text, stdin was a real pipe or file)."""
    if sys.stdin is None or sys.stdin.isatty():
        return "", False
    import stat

    try:
        mode = os.fstat(sys.stdin.fileno()).st_mode
    except (OSError, ValueError):
        return "", False
    # /dev/null and other devices are not data the user piped in.
    if not (stat.S_ISFIFO(mode) or stat.S_ISREG(mode) or stat.S_ISSOCK(mode)):
        return "", False
    from vibe.flows import read_piped
    from vibe.ui import UI

    text, truncated = read_piped(sys.stdin.buffer)
    if truncated:
        UI().warn("Input was large; the middle was left out.")
    return text, True


def _resolve_key(interactive: bool) -> str:
    from vibe.models import AuthError
    from vibe.store import key_warnings, resolve_api_key
    from vibe.ui import UI

    info = resolve_api_key()
    ui = UI()
    for message in key_warnings():
        ui.warn(message)
    if info:
        return info.key
    if interactive:
        ui.info("No API key found. Let's set one up.")
        _auth()
        info = resolve_api_key()
        if info:
            return info.key
    raise AuthError(
        "No Google AI Studio API key found.",
        f"Run `vibe auth` or set GEMINI_API_KEY. Keys: {KEY_URL}",
    )


def _run(args: argparse.Namespace) -> int:
    from vibe.models import VibeError
    from vibe.store import History, load_config
    from vibe.ui import UI, reattach_tty

    config = load_config()
    ui = UI(quiet=args.quiet, footer=config.footer)
    request = " ".join(args.request).strip()
    if args.print_command:
        ui.out_tty = False  # stdout carries the command and nothing else

    # The hotkey widget owns the terminal; its stdin is never input data.
    piped, was_piped = ("", False) if args.print_command else _read_stdin()
    if was_piped and not piped.strip():
        raise VibeError("Nothing arrived on stdin.", "Check the command on the left of the pipe.")

    if args.list_models or (args.refresh and not request):
        if config.nanogpt_key_file:
            client = _make_nanogpt_client(config.nanogpt_key_file)
        else:
            client = _make_client(_resolve_key(False), config.api_version)
        for model in client.list_models(refresh=args.refresh):
            ui.raw(model.name + "\n")
        return 0

    if not request and not piped:
        if args.shell or args.ask or args.print_command:
            ui.error("Tell vibe what you want.", 'Example: vibe -x "show disk usage"')
            return EXIT_USAGE
        if not (ui.out_tty and sys.stdin.isatty()):
            ui.error("Interactive chat needs a terminal.", 'Try: vibe "your request"')
            return EXIT_USAGE

    if args.shell or args.print_command:
        mode = "shell"
    elif args.ask or piped:
        mode = "ask"
    elif request:
        mode = "shell"
    else:
        mode = "chat"
    if mode == "shell" and not request:
        request = "Suggest the command that addresses the piped input."

    # A person can answer prompts only when we can read keys and show cards.
    can_prompt = False
    if ui.out_tty and not args.print_command:
        can_prompt = reattach_tty()

    if config.nanogpt_key_file:
        from vibe.nanogpt import DEFAULT_MODEL

        client = _make_nanogpt_client(config.nanogpt_key_file)
        if config.shell_model.startswith("gemini-"):
            config.shell_model = DEFAULT_MODEL
        if config.chat_model.startswith("gemini-"):
            config.chat_model = DEFAULT_MODEL
    else:
        key = _resolve_key(can_prompt and not piped)
        client = _make_client(key, config.api_version)
    if args.refresh:
        client.list_models(refresh=True)

    history = History(enabled=config.history and not args.private)
    if history.error:
        ui.warn(f"History disabled: {history.error}")

    from vibe import flows

    app = flows.App(ui, config, client, history, think=args.think or config.think,
                    interactive=can_prompt)
    try:
        if mode == "chat":
            from vibe.repl import Repl

            return Repl(app, args.model or config.chat_model, private=args.private).run()
        if mode == "ask":
            return flows.ask(app, request or flows.DEFAULT_PIPE_REQUEST,
                             args.model or config.chat_model, piped)
        model = args.model or config.shell_model
        if args.print_command or not ui.out_tty:
            return flows.print_command(app, request, model, piped)
        return flows.shell_card(app, request, model, piped)
    except flows.Cancelled:
        return EXIT_RATE_LIMIT
    finally:
        history.close()
