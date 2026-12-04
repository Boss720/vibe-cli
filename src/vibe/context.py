"""Collect a small, metadata-only snapshot for command suggestions."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import heapq
import os
from pathlib import Path
import platform
import re
import subprocess

from .models import EnvContext

_SHELLS = {
    "bash", "zsh", "fish", "powershell", "sh", "dash", "ash", "ksh",
    "tcsh", "csh", "nu", "cmd", "xonsh", "elvish",
}
_PRIVATE_NAMES = {
    ".git", ".netrc", ".npmrc", ".pypirc", ".ssh", ".aws", ".gnupg",
    ".azure", ".kube", ".docker", ".password-store", ".git-credentials",
    "kubeconfig", "id_ed25519", "id_ecdsa", "id_dsa", ".pgpass", ".my.cnf", ".htpasswd",
}
_PRIVATE_SUFFIXES = (
    ".env", ".tfstate", ".pem", ".key", ".crt", ".cer", ".cert", ".p12", ".pfx",
    ".jks", ".keystore", ".kdbx", ".ppk", ".der",
)

_WORD_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_PRIVATE_WORD = re.compile(
    r"(?:^|[^a-z0-9])(?:tokens?|ed25519|ecdsa|apikey|api[-_. ]+key|private[-_. ]+key)"
    r"(?:$|[^a-z0-9])",
    re.I,
)


def _clean(value: str) -> str:
    return "".join(char for char in value if char.isprintable())[:120]


def _shell_name(value: str) -> str:
    name = value.replace("\\", "/").rsplit("/", 1)[-1].lower().lstrip("-")
    name = name.removesuffix(".exe")
    return "powershell" if name == "pwsh" else name


def _windows_parent_shell() -> str:
    """Identify PowerShell or cmd through any Python launcher processes."""
    import ctypes
    from ctypes import wintypes

    class ProcessEntry(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD),
            ("usage", wintypes.DWORD),
            ("pid", wintypes.DWORD),
            ("heap", ctypes.c_size_t),
            ("module", wintypes.DWORD),
            ("threads", wintypes.DWORD),
            ("parent_pid", wintypes.DWORD),
            ("priority", wintypes.LONG),
            ("flags", wintypes.DWORD),
            ("executable", wintypes.WCHAR * 260),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    snapshot_processes = kernel.CreateToolhelp32Snapshot
    snapshot_processes.argtypes = (wintypes.DWORD, wintypes.DWORD)
    snapshot_processes.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    first, next_entry = kernel.Process32FirstW, kernel.Process32NextW
    for iterate in (first, next_entry):
        iterate.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessEntry))
        iterate.restype = wintypes.BOOL

    snapshot = snapshot_processes(0x00000002, 0)  # TH32CS_SNAPPROCESS
    if snapshot == ctypes.c_void_p(-1).value:
        return ""
    entries: dict[int, tuple[int, str]] = {}
    try:
        entry = ProcessEntry()
        entry.size = ctypes.sizeof(entry)
        advance = first
        while advance(snapshot, ctypes.byref(entry)):
            entries[entry.pid] = (entry.parent_pid, entry.executable)
            advance = next_entry
    finally:
        kernel.CloseHandle(snapshot)

    pid = os.getppid()
    # Limit the walk to nearby launchers and guard against stale process IDs.
    for _ in range(5):
        pid, executable = entries.get(pid, (0, ""))
        shell = _shell_name(executable)
        if shell in _SHELLS:
            return shell
        if not pid:
            break
    return ""


def detect_shell(env: Mapping[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    override = _shell_name(source.get("VIBE_SHELL", ""))
    if override in _SHELLS:
        return override
    # With an explicit environment the caller supplies the shell hints.
    if env is None:
        try:
            parent = (
                _windows_parent_shell() if os.name == "nt"
                else Path(f"/proc/{os.getppid()}/comm").read_text().strip()
            )
        except (OSError, UnicodeError):
            parent = ""
        name = _shell_name(parent)
        if name in _SHELLS:
            return name
    name = _shell_name(source.get("SHELL", ""))
    if name in _SHELLS:
        return name
    return "cmd" if os.name == "nt" else "sh"


def _private(name: str) -> bool:
    words = _WORD_BOUNDARY.sub(" ", name)
    name = name.casefold()
    return (
        name in _PRIVATE_NAMES
        or name.startswith((".env", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa"))
        or any(name.endswith(suffix) or suffix + "." in name for suffix in _PRIVATE_SUFFIXES)
        or any(part in name for part in ("secret", "credential", "password"))
        or _PRIVATE_WORD.search(words) is not None
    )


def _visible_names(cwd: Path) -> Iterator[str]:
    try:
        with os.scandir(cwd) as entries:
            for entry in entries:
                name = _clean(entry.name)
                if not name or _private(entry.name) or _private(name):
                    continue
                try:
                    directory = entry.is_dir(follow_symlinks=False)
                except OSError:
                    directory = False
                yield name + "/" if directory else name
    except OSError:
        return


def _git_executable(cwd: Path) -> Path | None:
    workspace = cwd.resolve()
    name = "git.exe" if os.name == "nt" else "git"
    for entry in os.defpath.split(os.pathsep):
        directory = Path(entry)
        if not directory.is_absolute():
            continue
        candidate = (directory / name).resolve()
        if not candidate.is_relative_to(workspace) and candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def _git_context(cwd: Path) -> tuple[bool, str]:
    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(executable), *args],
            cwd=cwd,
            env={"PATH": str(executable.parent), "GIT_CONFIG_NOSYSTEM": "1",
                 "GIT_CONFIG_GLOBAL": os.devnull, "GIT_OPTIONAL_LOCKS": "0"},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=0.25,
            check=False,
        )
    try:
        executable = _git_executable(cwd)
        if executable is None:
            return False, ""
        result = git("rev-parse", "--git-dir", "--abbrev-ref", "HEAD")
        # rev-parse still prints the git directory before an unborn HEAD fails.
        lines = result.stdout.splitlines()
        if not lines:
            return False, ""
        if result.returncode:
            symbolic = git("symbolic-ref", "--quiet", "--short", "HEAD")
            branch = _clean(symbolic.stdout.rstrip("\n")) if symbolic.returncode == 0 else ""
        else:
            branch = _clean(lines[-1]) if len(lines) > 1 else ""
        return True, "" if branch == "HEAD" else branch
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired):
        return False, ""


def collect_context(
    cwd: str | Path | None = None,
    max_files: int = 40,
    env: Mapping[str, str] | None = None,
) -> EnvContext:
    path = Path(os.path.abspath(cwd if cwd is not None else "."))
    limit = max(0, max_files)
    files = heapq.nsmallest(limit + 1, _visible_names(path))
    git_repo, git_branch = _git_context(path)
    return EnvContext(
        os_name=platform.system(),
        os_version=platform.release(),
        arch=platform.machine(),
        shell=detect_shell(env),
        cwd_name=_clean(path.name),
        git_repo=git_repo,
        git_branch=git_branch,
        files=files[:limit],
        files_truncated=len(files) > limit,
    )


def format_context(ctx: EnvContext) -> str:
    lines = [
        f"OS: {ctx.os_name} {ctx.os_version} ({ctx.arch})",
        f"Shell: {ctx.shell}",
        f"Directory: {ctx.cwd_name}",
    ]
    if ctx.git_repo:
        lines.append(f"Git: {ctx.git_branch or 'repository'}")
    if ctx.files or ctx.files_truncated:
        names = ", ".join(ctx.files)
        if ctx.files_truncated:
            names = f"{names}, …" if names else "…"
        lines.append(f"Files: {names}")
    return "\n".join(lines)
