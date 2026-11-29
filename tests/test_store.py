from __future__ import annotations

import os
import sqlite3
import stat
import subprocess
import sys
import threading
import tomllib
import types
from pathlib import Path

import pytest

from vibe import store
from vibe.models import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_SHELL_MODEL,
    ChatMessage,
    VibeError,
)

KEY = "test-key-123"


class FakeKeyring(types.ModuleType):
    """Stand-in for the `keyring` module; never touches a real keychain."""

    def __init__(self, backend_module: str = "keyring.backends.fake") -> None:
        super().__init__("keyring")
        self.entries: dict[tuple[str, str], str] = {}
        self.calls: list[str] = []
        self.fail: dict[str, BaseException] = {}
        self.block: set[str] = set()
        self.release = threading.Event()
        self.drop_writes = False
        self.backend = type("Keyring", (), {"__module__": backend_module})()

    def _enter(self, name: str) -> None:
        self.calls.append(name)
        if name in self.block:
            self.release.wait(10)
        if name in self.fail:
            raise self.fail[name]

    def get_keyring(self):
        self._enter("get_keyring")
        return self.backend

    def get_password(self, service, user):
        self._enter("get_password")
        return self.entries.get((service, user))

    def set_password(self, service, user, password):
        self._enter("set_password")
        if not self.drop_writes:
            self.entries[(service, user)] = password

    def delete_password(self, service, user):
        self._enter("delete_password")
        del self.entries[(service, user)]


@pytest.fixture(autouse=True)
def ring(monkeypatch):
    fake = FakeKeyring()
    monkeypatch.setitem(sys.modules, "keyring", fake)
    yield fake
    fake.release.set()


def config_file() -> Path:
    return store.config_dir() / "config.toml"


def write_config(text: str, mode: int = 0o600) -> Path:
    path = config_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)
    return path


def read_toml() -> dict:
    return tomllib.loads(config_file().read_text(encoding="utf-8"))


def mode_of(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


# --- directories -----------------------------------------------------------


def test_dirs_follow_xdg(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "c"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "d"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "k"))
    assert store.config_dir() == tmp_path / "c" / "vibe"
    assert store.data_dir() == tmp_path / "d" / "vibe"
    assert store.cache_dir() == tmp_path / "k" / "vibe"


@pytest.mark.parametrize("value", [None, "", "relative/dir"])
def test_dirs_fall_back_to_home(isolated_env, monkeypatch, value):
    for name in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
        if value is None:
            monkeypatch.delenv(name)
        else:
            monkeypatch.setenv(name, value)
    assert store.config_dir() == isolated_env / ".config" / "vibe"
    assert store.data_dir() == isolated_env / ".local" / "share" / "vibe"
    assert store.cache_dir() == isolated_env / ".cache" / "vibe"


def test_import_does_not_load_heavy_modules():
    src = Path(store.__file__).resolve().parents[1]
    code = (
        "import sys, vibe.store; "
        "print([m for m in ('keyring', 'sqlite3') if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(src)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "[]"


# --- load_config -----------------------------------------------------------


def test_missing_config_gives_defaults_without_creating_anything():
    cfg = store.load_config()
    assert cfg == store.Config()
    assert cfg.shell_model == DEFAULT_SHELL_MODEL
    assert cfg.chat_model == DEFAULT_CHAT_MODEL
    assert (cfg.think, cfg.footer, cfg.history, cfg.api_version) == ("off", True, True, "")
    assert not store.config_dir().exists()


def test_load_config_reads_values_and_ignores_unknown_keys():
    write_config(
        'shell_model = "gemini-a"\nchat_model = "gemini-b"\nthink = "high"\n'
        'footer = false\nhistory = false\napi_version = "v1beta"\n'
        'mystery = 1\napi_key = "x"\n[extra]\na = 1\n'
    )
    assert store.load_config() == store.Config(
        "gemini-a", "gemini-b", "high", False, False, "v1beta"
    )


def test_invalid_values_fall_back_to_defaults():
    write_config(
        'shell_model = ""\nchat_model = 7\nthink = "max"\nfooter = "no"\n'
        'history = 0\napi_version = "a\\nb"\n'
    )
    assert store.load_config() == store.Config()


@pytest.mark.parametrize("content", [b"think = ", b"\xff\xfe\x00garbage"])
def test_unparseable_config_raises_vibe_error(content):
    path = write_config("")
    path.write_bytes(content)
    with pytest.raises(VibeError) as info:
        store.load_config()
    assert str(path) in info.value.message


def test_unreadable_config_raises_vibe_error():
    config_file().mkdir(parents=True)
    with pytest.raises(VibeError):
        store.load_config()


# --- save_config_value -----------------------------------------------------


def test_save_creates_private_file_and_dir():
    store.save_config_value("think", "low")
    assert store.load_config().think == "low"
    assert mode_of(config_file()) == 0o600
    assert mode_of(store.config_dir()) == 0o700


def test_save_preserves_other_keys_of_every_type():
    original = (
        'api_key = "secret"\nfooter = false\ncount = 3\nratio = 1.5\n'
        "big = inf\nwhen = 2026-01-02T03:04:05Z\nday = 2026-01-02\nat = 03:04:05\n"
        'list = [1, "two", [true], { k = "v" }]\nempty = []\n'
        '"odd key.x" = "q"\n[tbl]\na = 1\n[tbl.sub]\n"b c" = "d"\n[[arr]]\nn = 1\n'
        "[[arr]]\nn = 2\n[void]\n"
    )
    write_config(original)
    store.save_config_value("think", "medium")
    expected = tomllib.loads(original)
    expected["think"] = "medium"
    assert read_toml() == expected


def test_save_escapes_strings_correctly():
    nasty = 'q"uote \\back\nnew\ttab\r\b\f\x00\x1b\x7f é 🚀 \'\'\' """ ]'
    write_config("")
    path = config_file()
    # Seed the nasty value through TOML's own unicode escapes.
    path.write_text(
        'note = "' + "".join(f"\\U{ord(c):08X}" for c in nasty) + '"\n'
        f'"{"".join(f"{chr(92)}U{ord(c):08X}" for c in nasty)}" = 1\n',
        encoding="utf-8",
    )
    store.save_config_value("footer", False)
    data = read_toml()
    assert data["note"] == nasty
    assert data[nasty] == 1
    assert data["footer"] is False


def test_save_overwrites_loose_permissions():
    write_config("footer = true\n", mode=0o644)
    store.save_config_value("history", False)
    assert mode_of(config_file()) == 0o600


def test_save_refuses_to_launder_an_exposed_key():
    write_config('api_key = "k"\n', mode=0o644)
    with pytest.raises(VibeError, match="other users can read"):
        store.save_config_value("history", False)
    assert mode_of(config_file()) == 0o644
    assert store.resolve_api_key({}) is None


@pytest.mark.parametrize(
    "key,value",
    [
        ("nope", 1),
        ("api_key", "x"),
        ("think", "max"),
        ("footer", "false"),
        ("shell_model", ""),
        ("chat_model", 'a"\nb = 1'),
    ],
)
def test_save_rejects_bad_key_or_value(key, value):
    with pytest.raises(VibeError):
        store.save_config_value(key, value)
    assert not config_file().exists()


def test_save_refuses_to_clobber_broken_file():
    path = write_config("broken = ")
    with pytest.raises(VibeError):
        store.save_config_value("think", "low")
    assert path.read_text() == "broken = "


def test_save_is_atomic_when_replace_fails(monkeypatch):
    path = write_config('think = "high"\n')

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(VibeError):
        store.save_config_value("think", "low")
    assert path.read_text() == 'think = "high"\n'
    assert os.listdir(path.parent) == ["config.toml"]


def test_secret_files_are_created_0600_from_the_start(monkeypatch, ring):
    ring.backend.__class__.__module__ = "keyring.backends.fail"
    real_open = os.open
    created: list[int] = []

    def spy(path, flags, mode=0o777, **kwargs):
        fd = real_open(path, flags, mode, **kwargs)
        if flags & os.O_CREAT:
            created.append(stat.S_IMODE(os.fstat(fd).st_mode))
        return fd

    monkeypatch.setattr(os, "open", spy)
    old = os.umask(0)
    try:
        store.save_api_key(KEY)
    finally:
        os.umask(old)
    assert created == [0o600]


def test_save_follows_symlinked_config(tmp_path):
    target = tmp_path / "dotfiles.toml"
    target.write_text('think = "low"\n')
    config_file().parent.mkdir(parents=True)
    config_file().symlink_to(target)
    store.save_config_value("think", "high")
    assert config_file().is_symlink()
    assert tomllib.loads(target.read_text())["think"] == "high"


# --- resolve_api_key -------------------------------------------------------


def test_resolve_order(ring):
    write_config('api_key = "from-file"\n')
    ring.entries[("vibe", "api_key")] = "from-ring"
    env = {"GEMINI_API_KEY": "gem", "GOOGLE_API_KEY": "goo"}
    assert store.resolve_api_key(env) == store.KeyInfo("gem", "GEMINI_API_KEY")
    del env["GEMINI_API_KEY"]
    assert store.resolve_api_key(env) == store.KeyInfo("goo", "GOOGLE_API_KEY")
    assert store.resolve_api_key({}) == store.KeyInfo("from-ring", "keychain")
    ring.entries.clear()
    assert store.resolve_api_key({}) == store.KeyInfo("from-file", "config file")


def test_resolve_uses_process_env_by_default(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "  padded \n")
    assert store.resolve_api_key() == store.KeyInfo("padded", "GEMINI_API_KEY")


def test_resolve_skips_blank_values_and_returns_none(ring):
    write_config('api_key = "  "\n')
    ring.entries[("vibe", "api_key")] = ""
    assert store.resolve_api_key({"GEMINI_API_KEY": " "}) is None
    assert store.key_warnings() == []


def test_key_repr_does_not_leak():
    assert KEY not in repr(store.KeyInfo(KEY, "keychain"))


@pytest.mark.parametrize("mode", [0o640, 0o604, 0o660, 0o644])
def test_loose_config_file_key_is_skipped_with_warning(mode):
    write_config(f'api_key = "{KEY}"\n', mode=mode)
    assert store.resolve_api_key({}) is None
    (warning,) = store.key_warnings()
    assert str(config_file()) in warning
    assert KEY not in warning
    # warnings describe only the latest resolve
    store.resolve_api_key({"GEMINI_API_KEY": "g"})
    assert store.key_warnings() == []


def test_loose_file_without_key_does_not_warn():
    write_config('think = "low"\n', mode=0o644)
    assert store.resolve_api_key({}) is None
    assert store.key_warnings() == []


def test_broken_config_during_resolve_warns_instead_of_raising():
    write_config(f'api_key = "{KEY}\n')
    assert store.resolve_api_key({}) is None
    (warning,) = store.key_warnings()
    assert KEY not in warning


@pytest.mark.parametrize("module", ["keyring.backends.fail", "keyring.backends.null"])
def test_rejected_backends_are_never_used(ring, module):
    ring.backend.__class__.__module__ = module
    ring.entries[("vibe", "api_key")] = "ghost"
    assert store.resolve_api_key({}) is None
    assert store.save_api_key(KEY) == "config file"
    assert ring.calls == ["get_keyring"] * len(ring.calls)


class Panic(BaseException):
    pass


@pytest.mark.parametrize("step", ["get_keyring", "get_password"])
@pytest.mark.parametrize("error", [RuntimeError("x"), Panic()])
def test_raising_keyring_falls_back_to_file(ring, step, error):
    ring.fail[step] = error
    write_config('api_key = "from-file"\n')
    assert store.resolve_api_key({}).source == "config file"


def test_missing_keyring_package_falls_back(monkeypatch):
    monkeypatch.setitem(sys.modules, "keyring", None)
    write_config('api_key = "from-file"\n')
    assert store.resolve_api_key({}).source == "config file"
    assert store.save_api_key(KEY) == "config file"


def test_blocking_keyring_times_out(ring, monkeypatch):
    monkeypatch.setattr(store, "KEYRING_READ_TIMEOUT", 0.05)
    ring.block.add("get_password")
    write_config('api_key = "from-file"\n')
    assert store.resolve_api_key({}).source == "config file"
    assert not ring.release.is_set()


# --- save_api_key / delete_api_key -----------------------------------------


def test_save_prefers_keychain_and_drops_plaintext_copy(ring):
    write_config('api_key = "old"\nthink = "low"\n')
    assert store.save_api_key(f"  {KEY}\n") == "keychain"
    assert ring.entries == {("vibe", "api_key"): KEY}
    assert read_toml() == {"think": "low"}


def test_save_to_keychain_creates_no_config_file():
    assert store.save_api_key(KEY) == "keychain"
    assert not config_file().exists()


@pytest.mark.parametrize("how", ["raise", "drop", "block"])
def test_save_falls_back_to_private_file(ring, monkeypatch, how):
    monkeypatch.setattr(store, "KEYRING_WRITE_TIMEOUT", 0.05)
    if how == "raise":
        ring.fail["set_password"] = RuntimeError("locked")
    elif how == "drop":
        ring.drop_writes = True
    else:
        ring.block.add("set_password")
    write_config('think = "low"\n', mode=0o644)
    assert store.save_api_key(KEY) == "config file"
    assert read_toml() == {"think": "low", "api_key": KEY}
    assert mode_of(config_file()) == 0o600
    assert store.resolve_api_key({}) == store.KeyInfo(KEY, "config file")


def test_file_fallback_removes_stale_keychain_entry(ring):
    ring.entries[("vibe", "api_key")] = "stale"
    ring.fail["set_password"] = RuntimeError("read only")
    assert store.save_api_key(KEY) == "config file"
    assert store.resolve_api_key({}).key == KEY


def test_file_fallback_warns_if_stale_keychain_entry_stays(ring):
    ring.entries[("vibe", "api_key")] = "stale"
    ring.fail["set_password"] = RuntimeError("read only")
    ring.fail["delete_password"] = RuntimeError("read only")
    assert store.save_api_key(KEY) == "config file"
    assert any("keychain" in w for w in store.key_warnings())


@pytest.mark.parametrize("bad", ["", "   ", "a b", "a\nb", "a\x00b", "kéy"])
def test_save_rejects_malformed_key_without_echoing_it(ring, bad):
    with pytest.raises(VibeError) as info:
        store.save_api_key(bad)
    if bad.strip():
        assert bad not in info.value.message
    assert ring.entries == {} and not config_file().exists()


def test_delete_reports_every_place_removed(ring):
    ring.entries[("vibe", "api_key")] = "r"
    write_config('api_key = "f"\nthink = "low"\n', mode=0o644)
    assert store.delete_api_key() == ["keychain", "config file"]
    assert ring.entries == {}
    assert read_toml() == {"think": "low"}
    assert mode_of(config_file()) == 0o600
    assert store.delete_api_key() == []


def test_delete_failure_is_not_reported_as_removed(ring):
    ring.entries[("vibe", "api_key")] = "r"
    ring.fail["delete_password"] = RuntimeError("denied")
    assert store.delete_api_key() == []
    assert any("keychain" in w for w in store.key_warnings())


def test_delete_with_broken_config_warns(ring):
    ring.entries[("vibe", "api_key")] = "r"
    write_config("broken = ")
    assert store.delete_api_key() == ["keychain"]
    assert any(str(config_file()) in w for w in store.key_warnings())


# --- History ---------------------------------------------------------------


def db_path() -> Path:
    return store.data_dir() / "history.db"


def test_history_round_trip_and_permissions():
    old = os.umask(0)
    try:
        history = store.History()
        sid = history.new_session()
        history.add_message(sid, "user", "hello\n  there")
        history.add_message(sid, "model", "hi", "gemini-a", 10, 20)
    finally:
        os.umask(old)
    assert sid > 0
    assert mode_of(db_path()) == 0o600
    assert mode_of(store.data_dir()) == 0o700
    history.close()

    again = store.History()
    assert again.load_messages(sid) == [
        ChatMessage("user", "hello\n  there"),
        ChatMessage("model", "hi"),
    ]
    (summary,) = again.list_sessions()
    assert (summary.id, summary.title, summary.mode, summary.message_count) == (
        sid,
        "hello there",
        "chat",
        2,
    )
    assert summary.updated.startswith("20")
    assert again.error == ""
    again.close()


def test_existing_loose_db_is_tightened(tmp_path):
    path = tmp_path / "h.db"
    path.touch(mode=0o644)
    path.chmod(0o644)
    shared = mode_of(tmp_path)
    store.History(path).close()
    assert mode_of(path) == 0o600
    # a caller-supplied, pre-existing directory is left alone
    assert mode_of(tmp_path) == shared


def test_title_is_trimmed_sanitised_and_set_once():
    history = store.History()
    sid = history.new_session("shell")
    history.add_message(sid, "model", "greeting")
    history.add_message(sid, "user", "\x1b[31m" + "word " * 50)
    history.add_message(sid, "user", "second")
    named = history.new_session("chat", "  My title ")
    history.add_message(named, "user", "ignored for title")
    titles = {s.id: s.title for s in history.list_sessions()}
    assert len(titles[sid]) <= store.TITLE_MAX
    assert titles[sid].startswith("[31mword word")
    assert titles[named] == "My title"


def test_sessions_ordered_by_activity_empty_hidden_and_limited():
    history = store.History()
    first = history.new_session()
    second = history.new_session()
    history.new_session()  # empty
    history.add_message(first, "user", "a")
    history.add_message(second, "user", "b")
    assert [s.id for s in history.list_sessions()] == [second, first]
    history.add_message(first, "model", "again")
    assert [s.id for s in history.list_sessions()] == [first, second]
    assert [s.id for s in history.list_sessions(limit=1)] == [first]
    assert history.list_sessions(limit=0) == []


def test_unknown_session_is_ignored():
    history = store.History()
    history.add_message(0, "user", "orphan")
    history.add_message(99, "user", "orphan", "m", 1, 1)
    assert history.usage_totals() == {}
    assert history.load_messages(99) == []
    assert history.enabled


def test_usage_totals():
    history = store.History()
    one, two = history.new_session(), history.new_session()
    history.add_message(one, "user", "q")
    history.add_message(one, "model", "a", "m1", 10, 20)
    history.add_message(one, "model", "a", "m1", 1, 2)
    history.add_message(two, "model", "a", "m1", 100, 200)
    history.add_message(two, "model", "a", "m2", 5, 6)
    assert history.usage_totals(one) == {"m1": (11, 22)}
    assert history.usage_totals() == {"m1": (111, 222), "m2": (5, 6)}


def test_unencodable_text_does_not_disable_history():
    history = store.History()
    sid = history.new_session()
    history.add_message(sid, "user", "bad \udcff byte")
    assert history.enabled and history.error == ""
    assert history.load_messages(sid) == [ChatMessage("user", "bad ? byte")]


def assert_noop(history):
    assert history.new_session() == 0
    history.add_message(1, "user", "x")
    assert history.list_sessions() == []
    assert history.load_messages(1) == []
    assert history.usage_totals() == {}
    assert history.usage_totals(1) == {}
    history.close()
    history.close()


def test_private_mode_touches_nothing(monkeypatch):
    monkeypatch.setitem(sys.modules, "sqlite3", None)  # must not even import it
    history = store.History(enabled=False)
    assert_noop(history)
    assert history.error == ""
    assert not store.data_dir().exists()


def test_private_mode_leaves_existing_database_unchanged(tmp_path):
    path = tmp_path / "h.db"
    path.write_bytes(b"untouched")
    path.chmod(0o644)
    assert_noop(store.History(path, enabled=False))
    assert path.read_bytes() == b"untouched"
    assert mode_of(path) == 0o644


def test_closed_history_is_noop():
    history = store.History()
    history.close()
    assert_noop(history)


def test_corrupt_database_degrades_and_is_preserved(tmp_path):
    path = tmp_path / "h.db"
    junk = b"this is not a database" * 100
    path.write_bytes(junk)
    history = store.History(path)
    assert history.error and not history.enabled
    assert_noop(history)
    assert path.read_bytes() == junk


def test_unusable_path_degrades(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    history = store.History(blocker / "h.db")
    assert history.error and not history.enabled
    assert_noop(history)


def test_locked_database_degrades(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_TIMEOUT", 0.05)
    path = tmp_path / "h.db"
    history = store.History(path)
    sid = history.new_session()
    other = sqlite3.connect(path)
    other.execute("BEGIN EXCLUSIVE")
    try:
        history.add_message(sid, "user", "x")
        assert "locked" in history.error
        assert not history.enabled
        assert_noop(history)
        late = store.History(path)
        assert late.error and not late.enabled
    finally:
        other.close()


@pytest.mark.parametrize(
    "call",
    [
        lambda h: h.new_session(),
        lambda h: h.list_sessions(),
        lambda h: h.load_messages(1),
        lambda h: h.usage_totals(),
    ],
)
def test_every_method_survives_database_errors(tmp_path, call):
    path = tmp_path / "h.db"
    history = store.History(path)
    other = sqlite3.connect(path)
    other.executescript("DROP TABLE messages; DROP TABLE sessions;")
    other.close()
    assert call(history) in (0, [], {})
    assert history.error and not history.enabled


# --- estimate_cost ---------------------------------------------------------


@pytest.fixture
def prices(monkeypatch):
    table = {"gemini-x": (1.0, 2.0), "gemini-x-lite": (0.1, 0.2)}
    monkeypatch.setattr(store, "_PRICES_PER_MILLION", table)


def test_cost_longest_prefix(prices):
    assert store.estimate_cost("gemini-x", 1_000_000, 500_000) == pytest.approx(2.0)
    assert store.estimate_cost("gemini-x-lite-001", 1_000_000, 1_000_000) == pytest.approx(0.3)
    assert store.estimate_cost("models/gemini-x-preview", 1_000_000, 0) == pytest.approx(1.0)
    assert store.estimate_cost("gemini-x", 0, 0) == 0.0


@pytest.mark.parametrize("model", ["", "gpt-9", "gemini", "gemini-xl"])
def test_cost_unknown_model(prices, model):
    assert store.estimate_cost(model, 10, 10) is None


def test_default_models_have_a_price():
    for model in (DEFAULT_SHELL_MODEL, DEFAULT_CHAT_MODEL):
        assert store.estimate_cost(model, 1000, 1000) > 0
