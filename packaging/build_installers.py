"""Build the three standalone Vibe installer scripts from a single wheel."""

from __future__ import annotations

import argparse
import base64
import subprocess
import tempfile
from pathlib import Path

PACKAGING = Path(__file__).resolve().parent
ROOT = PACKAGING.parent
INSTALLERS = (
    ("windows", "install-windows.cmd.in", "install-vibe-windows.cmd"),
    ("macos", "install-posix.sh.in", "install-vibe-macos.command"),
    ("linux", "install-posix.sh.in", "install-vibe-linux.sh"),
)


def build_installers(output_dir: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="vibe-wheel-") as build_dir:
        subprocess.run(
            ["uv", "build", "--wheel", "--out-dir", build_dir], cwd=ROOT, check=True
        )
        (wheel,) = Path(build_dir).glob("vibe_cli-*.whl")
        wheel_name = wheel.name
        payload = base64.encodebytes(wheel.read_bytes()).decode("ascii").rstrip("\n")

    output_dir.mkdir(parents=True, exist_ok=True)
    for platform, template_name, installer_name in INSTALLERS:
        template = (PACKAGING / template_name).read_text(encoding="utf-8")
        if any(template.count(token) != 1 for token in ("@@WHEEL_NAME@@", "@@WHEEL_BASE64@@")):
            raise ValueError(f"Expected one wheel name and payload in {template_name}")
        script = (
            template.replace("@@PLATFORM@@", platform)
            .replace("@@WHEEL_NAME@@", wheel_name)
            .replace("@@WHEEL_BASE64@@", payload)
        )
        installer = output_dir / installer_name
        newline = "\r\n" if platform == "windows" else "\n"
        installer.write_text(script, encoding="utf-8", newline=newline)
        if platform != "windows":
            installer.chmod(0o755)
        print(installer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist" / "installers")
    build_installers(parser.parse_args().output_dir)
