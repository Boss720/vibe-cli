"""Provision Kado for an installed copy of Vibe."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from vibe.cli import _read_secret
from vibe.kado import KadoClient, read_key, validate_key_text
from vibe.models import AuthError, VibeError
from vibe.store import (
    _read_config_file,
    _write_config_file,
    bundled_access,
    cache_dir,
    config_dir,
)

KEY_FILENAME = "kado.key"


def _save_key(key: str) -> Path:
    directory = config_dir()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / KEY_FILENAME
    fd, temporary_name = tempfile.mkstemp(dir=directory, prefix=".kado-")
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(key + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def configure_kado(installer_dir: Path) -> None:
    settings, _ = _read_config_file()
    configured_path = settings.get("kado_key_file")
    sidecar = installer_dir / KEY_FILENAME
    save_key = False
    bundled = False

    if os.environ.get("KADO_API_KEY", "").strip():
        key = read_key("")
        save_key = True
    elif sidecar.is_file():
        key = read_key(str(sidecar))
        save_key = True
    elif isinstance(configured_path, str) and configured_path:
        key = read_key(configured_path)
    elif key := bundled_access():
        # Read again from the installed build at run time; never saved to disk.
        bundled = True
    elif sys.stdin.isatty():
        key = validate_key_text(_read_secret())
        save_key = True
    else:
        raise AuthError("Set KADO_API_KEY or place kado.key beside the installer.")

    try:
        KadoClient(key, cache_dir()).validate_key()
    except AuthError:
        if not (bundled and sys.stdin.isatty()):
            raise
        print("Built-in Kado access was not accepted. Enter your own Kado key.", file=sys.stderr)
        key = validate_key_text(_read_secret())
        save_key = True
        KadoClient(key, cache_dir()).validate_key()
    if save_key:
        settings["kado_key_file"] = str(_save_key(key))
    settings["provider"] = "kado"
    settings.pop("nanogpt_key_file", None)
    _write_config_file(settings)


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python -m vibe.installer INSTALLER_DIRECTORY", file=sys.stderr)
        return 2
    try:
        configure_kado(Path(sys.argv[1]))
    except VibeError as error:
        print(f"Kado setup failed: {error.message}", file=sys.stderr)
        if error.hint:
            print(error.hint, file=sys.stderr)
        return 1
    except (OSError, ValueError, EOFError):
        print("Kado setup failed while reading or saving settings.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nKado setup canceled.", file=sys.stderr)
        return 130
    print("Kado key verified. Run vibe in your terminal.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
