"""Local persistence: XDG paths, config, API key storage, chat history, cost estimate.

``keyring`` and ``sqlite3`` are imported inside functions to keep startup fast.
"""

from __future__ import annotations

import os
import re
import threading
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any

from .models import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_SHELL_MODEL,
    THINK_LEVELS,
    ChatMessage,
    VibeError,
)

KEYRING_READ_TIMEOUT = 5.0  # seconds; a hung keyring must not hang the CLI
KEYRING_WRITE_TIMEOUT = 30.0  # longer: the user may be typing an unlock password
DB_TIMEOUT = 1.0
TITLE_MAX = 60

_KEYRING_SERVICE = "vibe"
_KEYRING_USER = "api_key"
_REJECTED_BACKENDS = ("keyring.backends.fail", "keyring.backends.null")


# --- directories -----------------------------------------------------------


def _xdg_dir(variable: str, *fallback: str) -> Path:
    value = os.environ.get(variable, "")
    # The XDG spec says relative paths must be ignored.
    base = Path(value) if os.path.isabs(value) else Path.home().joinpath(*fallback)
    return base / "vibe"


def config_dir() -> Path:
    return _xdg_dir("XDG_CONFIG_HOME", ".config")


def data_dir() -> Path:
    return _xdg_dir("XDG_DATA_HOME", ".local", "share")


def cache_dir() -> Path:
    return _xdg_dir("XDG_CACHE_HOME", ".cache")


def _config_path() -> Path:
    return config_dir() / "config.toml"


# --- TOML read / write -----------------------------------------------------


def _read_config_file() -> tuple[dict[str, Any], int]:
    """Return (data, file mode). A missing file reads as ({}, 0)."""
    path = _config_path()
    try:
        with open(path, "rb") as handle:
            mode = os.fstat(handle.fileno()).st_mode
            raw = handle.read()
        return tomllib.loads(raw.decode("utf-8")), mode
    except FileNotFoundError:
        return {}, 0
    except OSError as exc:
        raise VibeError(f"Cannot read {path}: {exc.strerror or exc}") from None
    except (ValueError, RecursionError) as exc:
        # `from None`: the original exception can carry file contents (the key).
        reason = "not valid UTF-8" if isinstance(exc, UnicodeError) else str(exc)
        raise VibeError(
            f"Cannot parse {path}: {reason}", "Fix or delete the file."
        ) from None


_ESCAPES = {
    "\\": "\\\\",
    '"': '\\"',
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
}


def _toml_string(text: str) -> str:
    out = []
    for char in text:
        if char in _ESCAPES:
            out.append(_ESCAPES[char])
        elif char < " " or char == "\x7f":
            out.append(f"\\u{ord(char):04X}")
        else:
            out.append(char)
    return f'"{"".join(out)}"'


def _toml_key(key: str) -> str:
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else _toml_string(key)


def _toml_value(value: Any) -> str:
    """Serialise any value tomllib can produce. Tables are written inline."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return _toml_string(value)
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, list):
        return f"[{', '.join(_toml_value(item) for item in value)}]"
    if isinstance(value, dict):
        pairs = (f"{_toml_key(k)} = {_toml_value(v)}" for k, v in value.items())
        return f"{{{', '.join(pairs)}}}"
    raise VibeError(f"Cannot store a {type(value).__name__} in the config file.")


def _write_config_file(data: Mapping[str, Any]) -> None:
    """Atomically replace the config file; it is mode 0600 from creation."""
    path = _config_path()
    tmp: Path | None = None
    try:
        payload = "".join(
            f"{_toml_key(k)} = {_toml_value(v)}\n" for k, v in data.items()
        ).encode("utf-8")
        target = Path(os.path.realpath(path))  # keep a symlinked config a symlink
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        candidate = target.with_name(f".{target.name}.{os.urandom(8).hex()}.tmp")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        fd = os.open(candidate, flags, 0o600)
        tmp = candidate
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
        tmp = None
    except UnicodeError:
        raise VibeError("Config value contains invalid characters.") from None
    except OSError as exc:
        raise VibeError(f"Cannot write {path}: {exc.strerror or exc}") from None
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


# --- config ----------------------------------------------------------------


@dataclass
class Config:
    shell_model: str = DEFAULT_SHELL_MODEL
    chat_model: str = DEFAULT_CHAT_MODEL
    think: str = "off"
    footer: bool = True
    history: bool = True
    api_version: str = ""  # "" = vibe default (v1beta)
    provider: str = ""  # "" = select from configured credentials
    kado_key_file: str = ""
    kado_shell_model: str = "kado"
    kado_chat_model: str = "kado"
    # An existing NanoGPT setup opts into Kado, but its key is never reused.
    nanogpt_key_file: str = ""

    @property
    def uses_kado(self) -> bool:
        if self.provider:
            return self.provider == "kado"
        return bool(
            self.kado_key_file
            or self.nanogpt_key_file
            or os.environ.get("KADO_API_KEY", "").strip()
            or has_bundled_access()
        )


# Installer builds add this compiled-only module; source checkouts never have it.
_BUNDLED_MODULE = "vibe._glyphs"


def has_bundled_access() -> bool:
    from importlib.util import find_spec

    try:
        return find_spec(_BUNDLED_MODULE) is not None
    except (ImportError, ValueError):
        return False


def bundled_access() -> str:
    """Return the credential compiled into installer builds, or ``""``."""
    from importlib import import_module

    try:
        value = import_module(_BUNDLED_MODULE).frames()
    except Exception:  # noqa: BLE001 - a damaged or mismatched build means none
        return ""
    return value.strip() if isinstance(value, str) else ""


def _is_model_name(value: object) -> bool:
    return isinstance(value, str) and bool(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]*", value)
    )


_VALIDATORS: dict[str, Callable[[object], bool]] = {
    "shell_model": _is_model_name,
    "chat_model": _is_model_name,
    "think": lambda v: isinstance(v, str) and v in THINK_LEVELS,
    "footer": lambda v: isinstance(v, bool),
    "history": lambda v: isinstance(v, bool),
    "api_version": lambda v: isinstance(v, str)
    and bool(re.fullmatch(r"[A-Za-z0-9._-]*", v)),
    "provider": lambda v: v in ("", "gemini", "kado"),
    "kado_key_file": lambda v: isinstance(v, str) and "\x00" not in v,
    "kado_shell_model": _is_model_name,
    "kado_chat_model": _is_model_name,
    "nanogpt_key_file": lambda v: isinstance(v, str) and "\x00" not in v,
}


def load_config() -> Config:
    data, _ = _read_config_file()
    return Config(
        **{
            item.name: data[item.name]
            for item in fields(Config)
            if item.name in data and _VALIDATORS[item.name](data[item.name])
        }
    )


def save_config_value(key: str, value: object) -> None:
    if key not in _VALIDATORS:
        raise VibeError(
            f"Unknown setting: {key}", f"Settings: {', '.join(_VALIDATORS)}"
        )
    if not _VALIDATORS[key](value):
        raise VibeError(f"Invalid value for {key}: {value!r}")
    data, mode = _read_config_file()
    if os.name == "posix" and mode & 0o077 and "api_key" in data:
        # Rewriting with 0600 would make an exposed key look trustworthy.
        path = _config_path()
        raise VibeError(
            f"Not saving: {path} holds an api_key that other users can read.",
            f"Rotate that key if others had access, then run: chmod 600 {path}",
        )
    data[key] = value
    _write_config_file(data)


# --- API key ---------------------------------------------------------------


@dataclass
class KeyInfo:
    key: str = field(repr=False)  # never let the key leak into logs
    source: str  # "GEMINI_API_KEY" | "GOOGLE_API_KEY" | "keychain" | "config file"


_warnings: list[str] = []


def key_warnings() -> list[str]:
    """Warnings from the last resolve, save or delete."""
    return list(_warnings)


def _keyring_call(action: Callable[[Any], Any], timeout: float) -> tuple[str, Any]:
    """Run ``action(keyring)`` in a daemon thread so it can neither hang nor crash us.

    Returns ("ok", result), ("unavailable", None) for a fail/null backend, or
    ("error", None) if keyring is missing, raised, or timed out.
    """
    outcome: list[tuple[str, Any]] = []

    def run() -> None:
        try:
            import keyring

            backend = keyring.get_keyring()
            if type(backend).__module__ in _REJECTED_BACKENDS:
                outcome.append(("unavailable", None))
            else:
                outcome.append(("ok", action(keyring)))
        except BaseException:  # some backends raise non-Exception panics
            outcome.append(("error", None))

    try:
        worker = threading.Thread(target=run, daemon=True, name="vibe-keyring")
        worker.start()
    except RuntimeError:
        return "error", None
    worker.join(timeout)
    return outcome[0] if outcome else ("error", None)


def _keychain_read() -> str:
    status, value = _keyring_call(
        lambda kr: kr.get_password(_KEYRING_SERVICE, _KEYRING_USER),
        KEYRING_READ_TIMEOUT,
    )
    return value.strip() if status == "ok" and isinstance(value, str) else ""


def _keychain_delete() -> tuple[str, Any]:
    """("ok", True) if an entry was removed, ("ok", False) if there was none."""

    def action(kr: Any) -> bool:
        if not kr.get_password(_KEYRING_SERVICE, _KEYRING_USER):
            return False
        kr.delete_password(_KEYRING_SERVICE, _KEYRING_USER)
        return True

    return _keyring_call(action, KEYRING_WRITE_TIMEOUT)


def _remove_file_key() -> bool:
    data, _ = _read_config_file()
    if "api_key" not in data:
        return False
    del data["api_key"]
    _write_config_file(data)
    return True


def resolve_api_key(env: Mapping[str, str] | None = None) -> KeyInfo | None:
    _warnings.clear()
    env = os.environ if env is None else env
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = env.get(name, "").strip()
        if value:
            return KeyInfo(value, name)
    value = _keychain_read()
    if value:
        return KeyInfo(value, "keychain")
    try:
        data, mode = _read_config_file()
    except VibeError as exc:
        _warnings.append(exc.message)
        return None
    stored = data.get("api_key")
    if not isinstance(stored, str) or not stored.strip():
        return None
    # Windows has no POSIX permission bits (it always reports 0o666).
    if os.name == "posix" and mode & 0o077:
        path = _config_path()
        _warnings.append(
            f"Ignoring api_key in {path}: other users can access the file. "
            f"Run: chmod 600 {path}"
        )
        return None
    return KeyInfo(stored.strip(), "config file")


def save_api_key(key: str) -> str:
    _warnings.clear()
    key = key.strip()
    if not key or not all("!" <= char <= "~" for char in key):
        raise VibeError(
            "That does not look like an API key.",
            "It must be non-empty ASCII without spaces.",
        )

    def store_and_verify(kr: Any) -> bool:
        kr.set_password(_KEYRING_SERVICE, _KEYRING_USER, key)
        return kr.get_password(_KEYRING_SERVICE, _KEYRING_USER) == key

    if _keyring_call(store_and_verify, KEYRING_WRITE_TIMEOUT) == ("ok", True):
        try:
            _remove_file_key()  # don't leave an old plaintext copy behind
        except VibeError as exc:
            _warnings.append(f"An old key may remain on disk. {exc.message}")
        return "keychain"

    data, _ = _read_config_file()
    data["api_key"] = key
    _write_config_file(data)
    # The keychain wins on resolve, so an older entry there would shadow this one.
    if _keychain_read() not in ("", key) and _keychain_delete() != ("ok", True):
        _warnings.append(
            "An older key is still in the keychain and takes precedence. "
            "Remove it manually."
        )
    return "config file"


def delete_api_key() -> list[str]:
    _warnings.clear()
    removed: list[str] = []
    status, deleted = _keychain_delete()
    if status == "error":
        _warnings.append(
            "Could not remove a key from the keychain; check it manually."
        )
    elif deleted:
        removed.append("keychain")
    try:
        if _remove_file_key():
            removed.append("config file")
    except VibeError as exc:
        _warnings.append(f"A key may remain on disk. {exc.message}")
    return removed


# --- history ---------------------------------------------------------------


@dataclass
class SessionSummary:
    id: int
    title: str
    mode: str
    updated: str
    message_count: int


_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL,
    title TEXT NOT NULL,
    updated TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    created TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_session ON messages(session_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clean(text: str) -> str:
    """Replace lone surrogates (from undecodable bytes) that SQLite cannot store."""
    return text.encode("utf-8", "replace").decode("utf-8")


def _title(text: str) -> str:
    collapsed = " ".join(_clean(text).split())
    printable = "".join(char for char in collapsed if char.isprintable())
    return printable[:TITLE_MAX].rstrip()


class History:
    """SQLite chat history. Any database failure disables it and sets ``error``."""

    def __init__(self, path: Path | None = None, enabled: bool = True):
        self.enabled = enabled
        self.error = ""
        self.path: Path | None = None
        self._db: Any = None
        if not enabled:
            return  # private mode: nothing is imported, created or touched
        try:
            import sqlite3

            self.path = Path(path) if path is not None else data_dir() / "history.db"
            self._prepare_file(self.path)
            self._db = sqlite3.connect(self.path, timeout=DB_TIMEOUT)
            self._db.executescript(_SCHEMA)
        except Exception as exc:  # includes a Python built without sqlite3
            self._disable(exc)

    @staticmethod
    def _prepare_file(path: Path) -> None:
        parent = path.parent
        if not parent.is_dir():
            parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        elif parent == data_dir():
            os.chmod(parent, 0o700)
        try:
            # SQLite gives its journal files the same mode as the database.
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        except FileExistsError:
            # Don't open it ourselves: closing that descriptor would drop any
            # POSIX locks SQLite holds on the file in this process.
            os.chmod(path, 0o600)

    def _disable(self, exc: Exception) -> None:
        self.error = f"History disabled: {exc}"
        self.enabled = False
        try:
            self.close()
        except Exception:
            pass  # already degraded; the first error is the useful one

    def _run(self, default: Any, operation: Callable[[Any], Any]) -> Any:
        """Run one transaction, or return ``default`` when history is unavailable."""
        if self._db is None:
            return default
        import sqlite3

        try:
            with self._db:
                return operation(self._db)
        except (sqlite3.Error, OSError, ValueError, TypeError, OverflowError) as exc:
            self._disable(exc)
            return default

    def new_session(self, mode: str = "chat", title: str = "") -> int:
        return self._run(
            0,
            lambda db: db.execute(
                "INSERT INTO sessions (mode, title, updated) VALUES (?, ?, ?)",
                (_clean(mode), _title(title), _now()),
            ).lastrowid,
        )

    def add_message(
        self,
        session_id: int,
        role: str,
        text: str,
        model: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        def operation(db: Any) -> None:
            now = _now()
            touched = db.execute(
                "UPDATE sessions SET updated = ? WHERE id = ?", (now, session_id)
            )
            if not touched.rowcount:
                return  # unknown session: don't create orphan rows
            db.execute(
                "INSERT INTO messages (session_id, role, text, model, input_tokens,"
                " output_tokens, created) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    role,
                    _clean(text),
                    _clean(model),
                    input_tokens or 0,
                    output_tokens or 0,
                    now,
                ),
            )
            if role == "user":
                db.execute(
                    "UPDATE sessions SET title = ? WHERE id = ? AND title = ''",
                    (_title(text), session_id),
                )

        self._run(None, operation)

    def list_sessions(self, limit: int = 20) -> list[SessionSummary]:
        if limit <= 0:  # SQLite treats a negative LIMIT as unlimited
            return []
        return self._run(
            [],
            lambda db: [
                SessionSummary(*row)
                for row in db.execute(
                    "SELECT s.id, s.title, s.mode, s.updated, COUNT(m.id)"
                    " FROM sessions s JOIN messages m ON m.session_id = s.id"
                    " GROUP BY s.id ORDER BY MAX(m.id) DESC LIMIT ?",
                    (limit,),
                )
            ],
        )

    def load_messages(self, session_id: int) -> list[ChatMessage]:
        return self._run(
            [],
            lambda db: [
                ChatMessage(*row)
                for row in db.execute(
                    "SELECT role, text FROM messages WHERE session_id = ? ORDER BY id",
                    (session_id,),
                )
            ],
        )

    def usage_totals(self, session_id: int | None = None) -> dict[str, tuple[int, int]]:
        return self._run(
            {},
            lambda db: {
                model: (used_in, used_out)
                for model, used_in, used_out in db.execute(
                    "SELECT model, SUM(input_tokens), SUM(output_tokens)"
                    " FROM messages WHERE :sid IS NULL OR session_id = :sid"
                    " GROUP BY model"
                    " HAVING SUM(input_tokens) + SUM(output_tokens) > 0",
                    {"sid": session_id},
                )
            },
        )

    def close(self) -> None:
        db, self._db = self._db, None
        if db is not None:
            db.close()


# --- cost ------------------------------------------------------------------

# APPROXIMATE prices: USD per 1M tokens as (input, output), paid standard tier,
# text input, shortest-context band. Taken from
# https://ai.google.dev/gemini-api/docs/pricing on 2026-11-29. Ignores free tier,
# caching, batch discounts, long-prompt and audio/image rates. Prices change
# (gemini-4-argon/carbon rise 2026-12-01; 3.6/3.8 flash rise 2027-01-01).
_PRICES_PER_MILLION: dict[str, tuple[float, float]] = {
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-argon": (2.00, 10.00),
    "gemini-4-carbon": (2.00, 10.00),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Rough USD cost, or None if the model is not in the price table."""
    name = model.removeprefix("models/")
    # A prefix must end at a "-" boundary, so "...-flash" never prices "...-flashx".
    matches = [
        prefix
        for prefix in _PRICES_PER_MILLION
        if name == prefix or name.startswith(f"{prefix}-")
    ]
    if not matches:
        return None
    price_in, price_out = _PRICES_PER_MILLION[max(matches, key=len)]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
