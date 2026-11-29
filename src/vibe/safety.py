"""Bounded static checks for shell commands proposed by the model."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import NamedTuple

from .models import RISK_LEVELS, RiskReport

_MAX_INPUT = 131_072
_MAX_DEPTH = 24
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z_0-9]*=")
_DEVICE = re.compile(r"/dev/(?:sd|nvme|disk|vd|xvd|mmcblk)[^/]*(?:/|$)", re.I)
_FORK_BOMB = re.compile(
    r":\s*\(\s*\)\s*\{\s*:\s*\|\s*:\s*&\s*;?\s*\}\s*;?\s*:"
)
_SQL = re.compile(r"(?:^|;)\s*(?:drop\s+\w|truncate\s+\w|delete\s+from\b)", re.I)
_PYTHON = re.compile(r"python(?:[23](?:\.\d+)?)?")
_PYTHON_EFFECTS = {
    "rmtree", "unlink", "remove", "rmdir", "system", "popen", "Popen",
    "execl", "execle", "execlp", "execlpe", "execv", "execve", "execvp", "execvpe",
    "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe",
}
_SUBPROCESS_CALLS = {"run", "call", "check_call", "check_output"}
_SHORT_SHELL_FLAGS = frozenset("abefhkmnptuvxBCHPirsDl")
_SHELL_VALUE_FLAGS = {"-rcfile", "--rcfile", "--init-file", "-O", "+O", "-o", "+o"}
_POWERSHELL_VALUE_FLAGS = {"-executionpolicy", "-inputformat", "-outputformat",
                           "-workingdirectory", "-configurationname", "-windowstyle"}
_TRANSFORMS = {"cat", "tee", "grep", "head", "tail"}
_SHELLS = {"sh", "bash", "zsh", "dash", "ash", "ksh", "fish", "cmd", "powershell", "pwsh"}
_WRAPPERS = {"sudo", "env", "nice", "timeout", "xargs", "command", "exec",
             "nohup", "doas", "time", "builtin", "stdbuf", "setsid", "busybox", "pkexec"}
_VALUE_FLAGS = {
    "sudo": {"-u", "-g", "-h", "-p", "-C", "-r", "-t", "-T", "-D", "-R",
             "--user", "--group", "--host", "--prompt", "--close-from", "--role",
             "--type", "--command-timeout", "--chdir", "--chroot"},
    "doas": {"-u", "-C"},
    "env": {"-u", "-C", "--unset", "--chdir", "--argv0"},
    "nice": {"-n", "--adjustment"},
    "timeout": {"-s", "-k", "--signal", "--kill-after"},
    "xargs": {"-J", "-a", "-d", "-E", "-I", "-L", "-n", "-P", "-s", "--arg-file",
              "--delimiter", "--eof", "--replace", "--max-lines", "--max-args",
              "--max-procs", "--max-chars"},
    "exec": {"-a"},
    "stdbuf": {"-i", "-o", "-e", "--input", "--output", "--error"},
    "time": {"-f", "-o", "--format", "--output"},
}
_PACKAGES = {
    "apt", "apt-get", "dnf", "yum", "pacman", "zypper", "brew", "pip", "pip3",
    "npm", "pnpm", "yarn", "uv", "gem", "snap", "flatpak", "apk",
}
_PACKAGE_ACTIONS = {"install", "uninstall", "remove", "purge", "autoremove", "add", "upgrade"}
_CAUTION = {"cp", "mv", "chmod", "chown", "truncate", "kill", "pkill", "killall", "tee", "eval", "source", "."}
_CONTROLS = {"if", "then", "else", "elif", "while", "until", "do", "!", "{"}
_SQL_CLIENTS = {"psql", "mysql", "mariadb", "sqlite3", "sqlcmd", "duckdb"}
_DYNAMIC = "\x00"
_EMPTY_PARENS = re.compile(r"\(\s*\)")
_STDIN_SHELLS = {"sh", "bash", "zsh", "dash", "ash", "ksh"}
_SSH_VALUE_FLAGS = {"-" + flag for flag in "BbcDEeFIiJLlmOoPpQRSWw"}


@dataclass(frozen=True)
class _Payload:
    downloaded: bool = False
    literal: str | None = None

    def __or__(self, other: _Payload) -> _Payload:
        return _Payload(self.downloaded or other.downloaded,
                        other.literal if other.literal is not None else self.literal)

    def __bool__(self) -> bool:
        return self.downloaded or self.literal is not None


_EMPTY = _Payload()
_DOWNLOAD = _Payload(downloaded=True)


class _Token(NamedTuple):
    text: str
    operator: bool = False
    fetched: bool = False
    expands: bool = False


def _name(word: str) -> str:
    return word.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].lower().removesuffix(".exe")


def _options(args: list[str]) -> list[str]:
    end = args.index("--") if "--" in args else len(args)
    return [arg for arg in args[:end] if arg.startswith("-") and arg != "-"]


def _flag(options: list[str], short: str, *long: str) -> bool:
    return any(
        arg.split("=", 1)[0] in long
        or (short and not arg.startswith("--") and short in arg[1:])
        for arg in options
    )


def _path(word: str) -> str:
    # Normalize redundant separators and dot segments for literal paths.
    parts = []
    for part in word.split("/"):
        if part == ".." and parts and parts[-1] not in {"..", "~", "$HOME", "${HOME}"}:
            parts.pop()
        elif part and part != ".":
            parts.append(part)
    return ("/" if word.startswith("/") else "") + "/".join(parts)


def _disk(word: str) -> bool:
    return _DEVICE.match(_path(word)) is not None


def _protected(word: str) -> bool:
    path = _path(word)
    if path == "/etc" or path.startswith("/etc/"):
        return True
    parts = path.split("/")
    return parts[0] in {"~", "$HOME", "${HOME}"} and (
        len(parts) == 1
        or len(parts) == 2 and parts[1].startswith(".") and parts[1] not in {".cache", ".venv"}
        or parts[1] in {".config", ".ssh", ".gnupg", ".aws"}
    )


class _Guard:
    def __init__(self) -> None:
        self.report = RiskReport()

    def mark(self, risk: str, reason: str) -> None:
        if RISK_LEVELS.index(risk) > RISK_LEVELS.index(self.report.risk):
            self.report.risk = risk
        if reason not in self.report.reasons:
            self.report.reasons.append(reason)

    def uncertain(self) -> None:
        self.mark("caution", "Shell syntax could not be fully assessed.")

    def danger(self, reason: str) -> None:
        self.mark("destructive", reason)

    def scan(self, source: str, depth: int = 0) -> None:
        if depth > _MAX_DEPTH or len(source) > _MAX_INPUT:
            self.danger("Command exceeds the local analysis limit.")
            return
        _Scanner(self, source.replace("\r\n", "\n")).scan(depth)

    def unwrap(self, words: list[_Token], depth: int) -> int:
        index = 0
        while index < len(words):
            word = words[index].text
            if word in _CONTROLS or _ASSIGNMENT.match(word):
                index += 1
                continue
            if word == "function":
                self.uncertain()
                index += 2
                continue
            name = _name(word)
            if name not in _WRAPPERS:
                break
            index += 1
            if name in {"sudo", "doas", "xargs", "exec"}:
                self.mark("caution", f"{name} can change how a command runs.")
            if name == "command" and index < len(words) and words[index].text in {"-v", "-V"}:
                return len(words)
            while index < len(words):
                option = words[index].text
                if option == "--":
                    index += 1
                    break
                if not option.startswith("-") or option == "-":
                    break
                index += 1
                if name == "env" and (option == "--split-string" or option.startswith(("-S", "--split-string="))):
                    _, _, value = option.partition("=")
                    if option.startswith("-S"):
                        value = option[2:]
                    if not value and index < len(words):
                        value = words[index].text
                        index += 1
                    self.uncertain()
                    self.scan(value, depth + 1)
                else:
                    value_flags = _VALUE_FLAGS.get(name, ())
                    if option in value_flags or (
                        not option.startswith("--") and "-" + option[-1] in value_flags
                        and all("-" + char not in value_flags for char in option[1:-1])
                    ):
                        index += 1
            if name == "timeout":
                index += 1
        return index

    def command(self, words: list[_Token], payload: _Payload, depth: int) -> _Payload:
        start = self.unwrap(words, depth)
        if start >= len(words):
            return _EMPTY
        executable = words[start].text
        name = _name(executable)
        args = [word.text for word in words[start + 1:]]
        options = _options(args)
        if name in {"curl", "wget", "iwr", "irm", "invoke-webrequest", "invoke-restmethod"}:
            return _DOWNLOAD
        if depth > _MAX_DEPTH:
            self.danger("Command exceeds the local analysis limit.")
            return _EMPTY
        if name in _SHELLS | {"eval", "source", ".", "iex", "invoke-expression", "su"} or _PYTHON.fullmatch(name):
            self.interpreter(name, words[start + 1:], payload, depth)
        if words[start].expands and executable.startswith("{") and executable.endswith("}") and "," in executable:
            alternatives = executable[1:-1].split(",")
            self.command([_Token(part) for part in alternatives] + words[start + 1:], _EMPTY, depth + 1)
        if words[start].expands and "/" in executable and fnmatchcase("rm", name):
            name = "rm"
        if name == "rm":
            if _flag(options, "r", "--recursive") or _flag(options, "R") or _flag(options, "f", "--force"):
                self.danger("rm uses recursive or forced deletion.")
            else:
                self.mark("caution", "rm deletes files.")
        elif name == "find":
            if "-delete" in args:
                self.danger("find deletes matching files.")
            action = None
            for index, arg in enumerate(args):
                if action is not None and arg in {";", "+"}:
                    operands = args[action:index]
                    target = self.unwrap([_Token(word) for word in operands], depth)
                    if target < len(operands) and _name(operands[target]) == "rm":
                        self.danger("find invokes rm on matching files.")
                    else:
                        self.command([_Token(word) for word in operands], _EMPTY, depth + 1)
                    action = None
                elif action is None and arg in {"-exec", "-execdir", "-ok", "-okdir"}:
                    action = index + 1
            if action is not None:
                self.uncertain()
        elif name == "dd":
            if any(arg.startswith("of=") and _path(arg[3:]) != "/dev/null" for arg in args):
                self.danger("dd writes directly to its output target.")
        elif name.startswith("mkfs") or name in {
            "wipefs", "shred", "fdisk", "parted", "shutdown", "reboot", "halt",
            "poweroff", "format-volume", "sgdisk", "blkdiscard", "dropdb",
        }:
            self.danger(f"{name} can destroy data or disrupt the system.")
        elif name in {"chmod", "chown"}:
            recursive = _flag(options, "R", "--recursive")
            if recursive and (
                any(arg.startswith("/") and (_path(arg) == "/" or _path(arg) == "/etc" or _path(arg).startswith("/etc/")) for arg in args)
                or name == "chmod" and any(arg in {"777", "0777"} for arg in args)
            ):
                self.danger("Recursive permission or ownership change affects sensitive targets.")
        elif name == "kill" and "-1" in args and (
            "-9" in args or any(arg.upper() in {"KILL", "SIGKILL", "-KILL", "-SIGKILL", "-S9"} for arg in args)
        ):
            self.danger("kill targets all permitted processes with SIGKILL.")
        elif name == "ssh":
            self.ssh(args, depth)
        elif name == "systemctl" and {"poweroff", "reboot", "halt", "kexec"}.intersection(args):
            self.danger("systemctl would stop or restart the system.")
        elif name == "git":
            self.git(args)
        elif name in {"docker", "kubectl", "terraform"}:
            self.infrastructure(name, args)
        elif name in {"remove-item", "ri", "rmdir", "rd", "rm"} and any(
            len(arg) >= 2 and "-recurse".startswith(arg.lower()) for arg in args
        ):
            self.danger("Remove-Item recursively deletes files.")
        elif name in {"del", "erase", "rmdir", "rd"} and any(
            "s" in arg.lower().split("/") for arg in args if arg.startswith("/")
        ):
            self.danger("The cmd command recursively deletes files.")
        elif name in _SQL_CLIENTS and (
            _SQL.search(payload.literal or "") or any(_SQL.search(query) for query in self.sql_queries(args))
        ):
            self.danger("SQL can delete data or database objects.")
        elif name in {"drop", "truncate"} and _SQL.match(" ".join([name, *args])):
            if args and args[0].lower() in {"table", "database", "schema", "view", "index"}:
                self.danger("SQL can delete data or database objects.")
        elif name == "redis-cli" and any(arg.lower() in {"flushall", "flushdb"} for arg in args):
            self.danger("Redis flush deletes stored keys.")
        if name in {"tee", "cp", "mv", "install"}:
            operands = [arg for arg in args if not arg.startswith("-")]
            destinations = operands if name == "tee" or _flag(options, "", "--target-directory") else operands[-1:]
            if any(_disk(arg) for arg in destinations):
                self.danger("A command may write directly to a disk device.")
        if name in _CAUTION or name in _PACKAGES and (
            _PACKAGE_ACTIONS.intersection(args) or name == "pacman" and any(arg.startswith(("-S", "-R", "-U")) for arg in options)
        ):
            self.mark("caution", f"{name} can modify local state.")
        if _DYNAMIC in name or name in {"eval", "source", ".", "for", "case", "function"}:
            self.uncertain()
        if name in {"echo", "printf"} and args:
            return _Payload(literal=" ".join(args[1:] if args[0] in {"-n", "-e", "-E", "%s", r"%s\n"} else args))
        if name in _TRANSFORMS:
            return payload
        return _EMPTY

    def ssh(self, args: list[str], depth: int) -> None:
        """Assess the command that ssh would run on the remote host."""
        self.mark("caution", "ssh runs on a remote system.")
        index = 0
        while index < len(args) and args[index].startswith("-"):
            index += 2 if args[index] in _SSH_VALUE_FLAGS else 1
        remote = args[index + 1:]  # args[index] is the destination
        if remote:
            self.scan(" ".join(remote), depth + 1)

    def interpreter(self, name: str, words: list[_Token], payload: _Payload, depth: int) -> None:
        args = [word.text for word in words]
        python = bool(_PYTHON.fullmatch(name))
        if name in {"eval", "source", ".", "iex", "invoke-expression"}:
            if payload.downloaded or any(word.fetched for word in words):
                self.danger("Downloaded content is passed to an interpreter.")
            if name == "eval" and args:
                self.scan(" ".join(args), depth + 1)
            return

        command = None
        reads_stdin = True
        index = 0
        while index < len(args):
            arg = args[index]
            lower = arg.lower()
            index += 1
            if name in {"powershell", "pwsh"} and lower in {"-enc", "-encodedcommand"}:
                self.uncertain()
                return
            if arg in _SHELL_VALUE_FLAGS or name in {"powershell", "pwsh"} and lower in _POWERSHELL_VALUE_FLAGS:
                index += 1
                continue
            if (
                name in {"powershell", "pwsh"} and lower in {"-command", "-c"}
                or name == "cmd" and lower in {"/c", "/k"}
                or name == "fish" and arg in {"-C", "--init-command", "--command"}
            ):
                command = index
                break
            if arg.startswith("-c") or arg.startswith("-") and "c" in arg and set(arg[1:]) <= _SHORT_SHELL_FLAGS | {"c"}:
                if arg.startswith("-c") and len(arg) > 2 and not set(arg[2:]) <= _SHORT_SHELL_FLAGS:
                    words = [_Token(arg[2:], fetched=words[index - 1].fetched), *words[index:]]
                    args = [word.text for word in words]
                    index = 0
                command = index
                break
            if name in _STDIN_SHELLS and re.fullmatch(r"-[A-Za-z]*s[A-Za-z]*", arg):
                break
            if python and arg.startswith("-m"):
                reads_stdin = False
                break
            if arg == "-":
                break
            if arg == "--":
                reads_stdin = index >= len(args) or args[index] == "-"
                break
            if not arg.startswith(("-", "+")) and not (name == "cmd" and arg.startswith("/")):
                if name == "su":
                    continue
                reads_stdin = False
                if not python and words[index - 1].fetched:
                    self.danger("Downloaded content is passed to an interpreter.")
                break

        if command is not None:
            if command >= len(words):
                if payload.downloaded:
                    self.danger("Downloaded content is passed to an interpreter.")
                else:
                    self.uncertain()
                return
            if words[command].fetched:
                self.danger("Downloaded content is passed to an interpreter.")
            code = words[command].text
            if python:
                self.python_code(code)
            elif name in {"cmd", "powershell", "pwsh"} and len(words) > command + 1:
                self.command(words[command:], _EMPTY, depth + 1)
            else:
                self.scan(code, depth + 1)
            return

        if reads_stdin:
            if payload.downloaded:
                self.danger("Downloaded content is passed to an interpreter.")
            if payload.literal is not None:
                if python:
                    self.python_code(payload.literal)
                else:
                    self.scan(payload.literal, depth + 1)

    def python_code(self, code: str) -> None:
        try:
            tree = ast.parse(code)
        except (SyntaxError, RecursionError, ValueError):
            self.uncertain()
            return
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            function = node.func
            if isinstance(function, ast.Attribute):
                if function.attr in _PYTHON_EFFECTS or (
                    function.attr in _SUBPROCESS_CALLS
                    and isinstance(function.value, ast.Name)
                    and function.value.id == "subprocess"
                ):
                    self.danger("Inline Python can delete files or launch commands.")
                    return
            elif isinstance(function, ast.Name) and function.id in _PYTHON_EFFECTS | {"exec", "eval"}:
                self.danger("Inline Python can delete files or launch commands.")
                return
        self.uncertain()

    def sql_queries(self, args: list[str]):
        for index, arg in enumerate(args):
            if arg in {"-c", "-e", "-Q", "--command", "--execute"} and index + 1 < len(args):
                yield args[index + 1]
            elif arg.startswith(("--command=", "--execute=")):
                yield arg.split("=", 1)[1]

    def git(self, args: list[str]) -> None:
        index = 0
        while index < len(args) and args[index].startswith("-"):
            index += 2 if args[index] in {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env"} else 1
        if index >= len(args):
            return
        action = args[index]
        rest = args[index + 1:]
        options = _options(rest)
        dry_run = _flag(options, "n", "--dry-run")
        if action == "push" and not dry_run and (
            _flag(options, "f", "--force", "--force-with-lease", "--delete", "--mirror")
            or _flag(options, "d")
            or any(arg.startswith(("+", ":")) for arg in rest)
        ):
            self.danger("git push can overwrite or delete remote refs.")
        elif action == "branch" and (
            _flag(options, "D")
            or _flag(options, "d", "--delete") and _flag(options, "f", "--force")
        ):
            self.danger("git branch force-deletes a branch.")
        elif action == "stash" and rest[:1] in (["drop"], ["clear"]):
            self.danger("git stash entries would be permanently discarded.")
        elif action == "reset" and "--hard" in options:
            self.danger("git reset --hard discards working tree changes.")
        elif action == "clean" and not dry_run and _flag(options, "f", "--force"):
            self.danger("git clean forcibly removes untracked files.")

    def infrastructure(self, name: str, args: list[str]) -> None:
        value_options = {
            "docker": {"--context", "--host", "-H", "-c", "--config", "-l", "--log-level"},
            "kubectl": {"-v", "--v", "--namespace", "-n", "--context", "--kubeconfig", "--server", "-s",
                        "--cluster", "--user", "--as", "--as-group", "--token", "--request-timeout"},
            "terraform": set(),
        }[name]
        commands = []
        index = 0
        while index < len(args) and len(commands) < 2:
            arg = args[index]
            index += 1
            if arg in value_options:
                index += 1
            elif not arg.startswith("-"):
                commands.append(arg)
        if (name, commands[:1]) in (("kubectl", ["delete"]), ("terraform", ["destroy"])) or (
            name == "terraform" and commands[:1] == ["apply"] and "-destroy" in args
        ) or (
            name == "docker" and (
                commands in (["system", "prune"], ["volume", "prune"])
                or commands == ["compose", "down"] and _flag(_options(args), "v", "--volumes")
            )
        ):
            self.danger(f"{name} can delete managed resources.")


class _Scanner:
    def __init__(self, guard: _Guard, source: str) -> None:
        self.guard = guard
        self.source = source
        self.index = 0

    def scan(self, depth: int, closing: str = "", payload: _Payload = _EMPTY) -> _Payload:
        if depth > _MAX_DEPTH:
            self.guard.danger("Command exceeds the local analysis limit.")
            raise ValueError("Shell nesting limit")
        words: list[_Token] = []
        output = group_output = _EMPTY
        heredocs: list[tuple[str, bool]] = []
        pending = False
        source = self.source
        while self.index < len(source):
            char = source[self.index]
            if char == closing:
                if pending:
                    self.guard.uncertain()
                output |= self.segment(words, payload | group_output, depth)
                self.index += 1
                return output | group_output
            if source.startswith("\\\n", self.index):
                self.index += 2
                continue
            if char in " \t\r":
                self.index += 1
                continue
            if char == "#":
                end = source.find("\n", self.index + 1)
                self.index = len(source) if end < 0 else end
                continue
            pair = source[self.index:self.index + 2]
            if char == ":" and not words and _FORK_BOMB.match(source, self.index):
                self.guard.danger("A fork bomb can exhaust system resources.")
            if char == "(":
                definition = _EMPTY_PARENS.match(source, self.index)
                if words and definition:
                    # `name() { ... }`: assess the body as commands.
                    self.guard.uncertain()
                    words.clear()
                    self.index = definition.end()
                    continue
                pending = False
                self.index += 1
                group_output |= self.scan(depth + 1, ")", payload)
                continue
            if char in ";\n|&)" and pair != "&>":
                if char == "\n" and pending:
                    self.index += 1
                    self.skip_heredocs(heredocs)
                    heredocs.clear()
                    continue
                binary = char == "|" or pair == "&&"
                if binary and not (words or group_output):
                    self.guard.uncertain()
                pending = binary
                result = self.segment(words, payload | group_output, depth) | group_output
                group_output = _EMPTY
                output |= result
                words.clear()
                if char == ")":
                    self.guard.uncertain()
                if char == "|" and pair != "||":
                    payload = result
                else:
                    payload = _EMPTY
                self.index += 2 if pair in {"&&", "||", "|&", ";;"} else 1
                if char == "\n" and heredocs:
                    self.skip_heredocs(heredocs)
                    heredocs.clear()
                continue
            pending = False
            if pair == "&>" or char in "<>" and pair not in {"<(", ">("}:
                if words and words[-1].text.isdigit() and source[self.index - 1].isdigit():
                    words.pop()
                self.index += 1
                operator = char
                if pair in {">>", ">|", ">&", "<>", "<<", "<&", "&>"}:
                    operator = pair
                    self.index += 1
                if operator == "&>" and source[self.index:self.index + 1] == ">":
                    operator = "&>>"
                    self.index += 1
                if operator == "<<" and source[self.index:self.index + 1] == "<":
                    operator = "<<<"
                    self.index += 1
                if operator == "<<":
                    strip_tabs = source[self.index:self.index + 1] == "-"
                    self.index += int(strip_tabs)
                    while self.index < len(source) and source[self.index] in " \t":
                        self.index += 1
                    before = self.index
                    delimiter = self.word(depth, closing, expand=False)
                    if self.index != before:
                        heredocs.append((delimiter.text, strip_tabs))
                        words.extend((_Token(operator, operator=True), delimiter))
                    self.guard.uncertain()
                    continue
                words.append(_Token(operator, operator=True))
                continue
            words.append(self.word(depth, closing))
        if closing or pending or heredocs:
            self.guard.uncertain()
        return self.segment(words, payload | group_output, depth) | group_output | output

    def skip_heredocs(self, heredocs: list[tuple[str, bool]]) -> None:
        source = self.source
        for delimiter, strip_tabs in heredocs:
            while self.index < len(source):
                end = source.find("\n", self.index)
                if end == -1:
                    end = len(source)
                line = source[self.index:end]
                self.index = min(len(source), end + 1)
                if (line.lstrip("\t") if strip_tabs else line) == delimiter:
                    break

    def word(self, depth: int, closing: str, *, expand: bool = True) -> _Token:
        source = self.source
        parts: list[str] = []
        quote = ""
        fetched = expands = False
        while self.index < len(source):
            char = source[self.index]
            pair = source[self.index:self.index + 2]
            if not quote and pair not in {"<(", ">("} and (char in " \t\r\n;|&()<>" or char == closing):
                break
            self.index += 1
            if char == quote or char == "'" and quote == "$'":
                quote = ""
                continue
            if not quote and char in "'\"":
                quote = char
                continue
            if char == "\\" and quote != "'":
                next_char = source[self.index:self.index + 1]
                if not next_char:
                    self.guard.uncertain()
                elif not quote or quote == "$'" or next_char in '$\x60"\\\n':
                    self.index += 1
                    if next_char != "\n":
                        parts.append({"n": "\n", "r": "\r", "t": "\t"}.get(next_char, next_char)
                                     if quote == "$'" else next_char)
                    continue
            if expand and quote not in {"'", "$'"} and (
                pair == "$(" or char == "\x60" or not quote and pair in {"<(", ">("}
            ):
                if char != "\x60":
                    self.index += 1
                fetched |= self.scan(depth + 1, "\x60" if char == "\x60" else ")").downloaded
                parts.append(_DYNAMIC)
                continue
            if expand and quote not in {"'", "$'"} and char == "$" and pair != "$'":
                if not (source.startswith("$HOME", self.index - 1) or
                        source.startswith("${HOME}", self.index - 1)):
                    self.guard.uncertain()
                    parts.append(_DYNAMIC)
            if expand and not quote and pair == "$'":
                quote = "$'"
                self.index += 1
                continue
            expands |= expand and not quote and char in "{?*["
            parts.append(char)
        if quote:
            self.guard.uncertain()
        return _Token("".join(parts), fetched=fetched, expands=expands)

    def segment(self, tokens: list[_Token], payload: _Payload, depth: int) -> _Payload:
        words = []
        index = 0
        while index < len(tokens):
            token = tokens[index]
            index += 1
            if not token.operator:
                words.append(token)
                continue
            if index >= len(tokens) or tokens[index].operator:
                self.guard.uncertain()
                continue
            target = tokens[index]
            index += 1
            if token.text in {">", ">|", ">>", "<>", ">&", "&>", "&>>"}:
                if _disk(target.text) or token.text not in {">>", "&>>"} and _protected(target.text):
                    self.guard.danger("Output is redirected to a protected path or disk device.")
                elif token.text != ">&" or not target.text.isdigit():
                    self.guard.mark("caution", "Output redirection can modify files.")
            if token.text == "<<<":
                payload = _Payload(target.fetched, target.text)
            elif token.text == "<" and target.fetched:
                payload = _DOWNLOAD
        return self.guard.command(words, payload, depth)


def assess_command(command: str) -> RiskReport:
    guard = _Guard()
    try:
        if isinstance(command, str) and len(command) > _MAX_INPUT:
            guard.danger("Command exceeds the local analysis limit.")
        elif not isinstance(command, str) or not command.strip() or _DYNAMIC in command:
            guard.uncertain()
        else:
            guard.scan(command)
    except Exception:
        guard.uncertain()
    return guard.report


def combine_risk(model_risk: str, local: RiskReport) -> str:
    normalized = model_risk.strip().lower() if isinstance(model_risk, str) else ""
    model_level = RISK_LEVELS.index(normalized) if normalized in RISK_LEVELS else 1
    return RISK_LEVELS[max(model_level, RISK_LEVELS.index(local.risk))]


def needs_typed_confirmation(risk: str) -> bool:
    return risk == "destructive"


def is_confirmation(text: str) -> bool:
    return isinstance(text, str) and text.strip().lower() == "yes"
