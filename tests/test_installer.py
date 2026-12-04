from __future__ import annotations

import os
from pathlib import Path

import pytest

from vibe import installer
from vibe.models import AuthError
from vibe.store import config_dir, load_config, save_config_value


@pytest.mark.parametrize("credential_source", ["environment", "sidecar"])
def test_installer_saves_key_and_selects_kado(monkeypatch, tmp_path, credential_source):
    secret = "installer-test-key"
    if credential_source == "environment":
        monkeypatch.setenv("KADO_API_KEY", secret)
    else:
        (tmp_path / "kado.key").write_text(secret + "\n", encoding="utf-8")
    save_config_value("nanogpt_key_file", "old-key")
    save_config_value("history", False)
    validated = []

    class FakeClient:
        def __init__(self, key, _cache_dir):
            self.key = key

        def validate_key(self):
            validated.append(self.key)

    monkeypatch.setattr(installer, "KadoClient", FakeClient)
    installer.configure_kado(tmp_path)

    config = load_config()
    assert config.provider == "kado"
    assert not config.history
    assert not config.nanogpt_key_file
    target = Path(config.kado_key_file)
    assert target == config_dir() / "kado.key"
    assert target.read_text(encoding="utf-8") == secret + "\n"
    if os.name == "posix":
        assert target.stat().st_mode & 0o077 == 0
    assert validated == [secret]


def test_installer_keeps_existing_settings_if_key_is_rejected(monkeypatch, tmp_path):
    (tmp_path / "kado.key").write_text("rejected-test-key", encoding="utf-8")
    save_config_value("provider", "gemini")

    class RejectingClient:
        def __init__(self, _key, _cache_dir):
            pass

        def validate_key(self):
            raise AuthError("Key rejected.")

    monkeypatch.setattr(installer, "KadoClient", RejectingClient)
    with pytest.raises(AuthError, match="Key rejected"):
        installer.configure_kado(tmp_path)
    assert load_config().provider == "gemini"
    assert not (config_dir() / "kado.key").exists()
