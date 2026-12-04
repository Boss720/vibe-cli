from __future__ import annotations

import base64
import hashlib
import importlib.util
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

import vibe
from vibe import installer
from vibe.kado import read_key
from vibe.models import AuthError
from vibe.store import config_dir, has_bundled_access, load_config, save_config_value

KEY = "kado_live_TESTONLY_0123456789abcdefghijklmnopqrstuv"
BUILDER_PATH = Path(__file__).resolve().parents[1] / "packaging" / "build_installers.py"


@pytest.fixture(scope="module")
def builder():
    spec = importlib.util.spec_from_file_location("build_installers", BUILDER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def bundled(builder, tmp_path, monkeypatch):
    """Install a sourceless bundled module into the vibe package search path."""
    package_dir = tmp_path / "bundle"
    package_dir.mkdir()
    subprocess.run(
        [sys.executable, "-I", "-c", builder._COMPILE_SCRIPT, str(package_dir / "_glyphs.pyc"),
         hashlib.sha256(KEY.encode()).hexdigest()],
        input=builder.bundled_module_source(KEY), text=True, check=True,
    )
    monkeypatch.setattr(vibe, "__path__", [*vibe.__path__, str(package_dir)])
    monkeypatch.delitem(sys.modules, "vibe._glyphs", raising=False)
    yield package_dir
    sys.modules.pop("vibe._glyphs", None)


def test_module_source_decodes_without_containing_key(builder):
    sources = {builder.bundled_module_source(KEY) for _ in range(3)}
    assert len(sources) == 3  # fresh salt, pepper and layout per build
    for source in sources:
        namespace = {}
        exec(compile(source, "<bundled>", "exec"), namespace)
        assert namespace["frames"]() == KEY
        builder.assert_not_exposed(KEY, {"source": source.encode()})


def test_exposure_check_catches_plain_and_encoded_key(builder):
    for blob in (b"x" + KEY.encode(), base64.b64encode(b"ab" + KEY.encode()), KEY.encode().hex().encode()):
        with pytest.raises(RuntimeError, match="readable"):
            builder.assert_not_exposed(KEY, {"blob": blob})


def test_add_to_wheel_records_new_file(builder, tmp_path):
    wheel = tmp_path / "demo-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("demo/__init__.py", "")
        archive.writestr("demo-1.0.dist-info/RECORD", "demo/__init__.py,,0\n")
    builder.add_to_wheel(wheel, "demo/_glyphs.pyc", b"payload")

    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        record = archive.read("demo-1.0.dist-info/RECORD").decode()
        assert archive.read("demo/_glyphs.pyc") == b"payload"
    assert names[-1] == "demo-1.0.dist-info/RECORD"
    digest = base64.urlsafe_b64encode(hashlib.sha256(b"payload").digest()).rstrip(b"=").decode()
    assert f"demo/_glyphs.pyc,sha256={digest},7" in record.splitlines()
    with pytest.raises(ValueError, match="already"):
        builder.add_to_wheel(wheel, "demo/_glyphs.pyc", b"again")


def test_compiled_module_has_no_readable_key(bundled, builder):
    pyc = (bundled / "_glyphs.pyc").read_bytes()
    builder.assert_not_exposed(KEY, {"pyc": pyc})
    assert b"TESTONLY" not in pyc


def test_bundled_key_is_last_fallback(bundled, monkeypatch, tmp_path):
    assert has_bundled_access()
    assert load_config().uses_kado
    assert read_key("") == KEY

    own = tmp_path / "own.key"
    own.write_text("own-file-key\n", encoding="utf-8")
    assert read_key(str(own)) == "own-file-key"
    monkeypatch.setenv("KADO_API_KEY", "env-key")
    assert read_key(str(own)) == "env-key"


def test_explicit_gemini_provider_ignores_bundled_key(bundled):
    save_config_value("provider", "gemini")
    assert not load_config().uses_kado


def test_no_bundle_means_no_fallback():
    assert not has_bundled_access()
    with pytest.raises(AuthError, match="No Kado API key"):
        read_key("")


class _RecordingClient:
    seen: list[str] = []
    reject: set[str] = set()

    def __init__(self, key, _cache_dir):
        self.key = key

    def validate_key(self):
        self.seen.append(self.key)
        if self.key in self.reject:
            raise AuthError("Key rejected.")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(_RecordingClient, "seen", [])
    monkeypatch.setattr(_RecordingClient, "reject", set())
    monkeypatch.setattr(installer, "KadoClient", _RecordingClient)
    return _RecordingClient


def test_installer_uses_bundled_key_without_saving_it(bundled, client, tmp_path):
    installer.configure_kado(tmp_path)

    config = load_config()
    assert config.provider == "kado"
    assert not config.kado_key_file
    assert not (config_dir() / "kado.key").exists()
    assert KEY not in (config_dir() / "config.toml").read_text(encoding="utf-8")
    assert client.seen == [KEY]


def test_installer_prefers_sidecar_over_bundled_key(bundled, client, tmp_path):
    (tmp_path / "kado.key").write_text("sidecar-key\n", encoding="utf-8")
    installer.configure_kado(tmp_path)
    assert client.seen == ["sidecar-key"]
    assert Path(load_config().kado_key_file).read_text(encoding="utf-8") == "sidecar-key\n"


def test_rejected_bundled_key_prompts_for_own_key(bundled, client, monkeypatch, tmp_path):
    client.reject.add(KEY)
    monkeypatch.setattr(installer.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(installer, "_read_secret", lambda: "typed-key")
    installer.configure_kado(tmp_path)
    assert client.seen == [KEY, "typed-key"]
    assert Path(load_config().kado_key_file).read_text(encoding="utf-8") == "typed-key\n"


def test_rejected_bundled_key_fails_without_terminal(bundled, client, monkeypatch, tmp_path):
    client.reject.add(KEY)
    monkeypatch.setattr(installer.sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(AuthError, match="rejected"):
        installer.configure_kado(tmp_path)
    assert load_config().provider == ""
