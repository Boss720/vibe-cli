"""Build the three standalone Vibe installer scripts from a single wheel.

With ``--embed-key-file`` the wheel also carries a shared Kado key so installs
work without asking for one. The key is scrambled, split among decoy fragments
and shipped only as CPython 3.12 bytecode (the installers pin Python 3.12). This
deters casual discovery; anyone determined can still recover a client-side key.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import re
import secrets
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

PACKAGING = Path(__file__).resolve().parent
ROOT = PACKAGING.parent
INSTALLERS = (
    ("windows", "install-windows.cmd.in", "install-vibe-windows.cmd"),
    ("macos", "install-posix.sh.in", "install-vibe-macos.command"),
    ("linux", "install-posix.sh.in", "install-vibe-linux.sh"),
)
BUNDLED_ARCNAME = "vibe/_glyphs.pyc"
BYTECODE_PYTHON = "3.12"

# Runs under the installers' Python. Reads module source on stdin, checks that it
# decodes to the expected digest, then writes a sourceless .pyc to argv[1].
_COMPILE_SCRIPT = """
import hashlib, importlib.util, marshal, sys
source = sys.stdin.read()
code = compile(source, "vibe/_glyphs.py", "exec", optimize=2, dont_inherit=True)
namespace = {"__name__": "vibe._glyphs"}
exec(code, namespace)
if hashlib.sha256(namespace["frames"]().encode()).hexdigest() != sys.argv[2]:
    sys.exit("bundled module self-check failed")
header = importlib.util.MAGIC_NUMBER + bytes(12)
with open(sys.argv[1], "wb") as handle:
    handle.write(header + marshal.dumps(code))
"""


def read_embed_key(path: str) -> str:
    text = sys.stdin.read() if path == "-" else Path(path).expanduser().read_text(encoding="utf-8")
    key = text.strip()
    if not key or not all("!" <= char <= "~" for char in key):
        raise ValueError("The embed key file must contain a single Kado key.")
    return key


def bundled_module_source(key: str) -> str:
    """Return module source whose ``frames()`` yields ``key`` without containing it."""
    salt = secrets.token_bytes(24)
    pepper = secrets.token_bytes(16)
    plain = key.encode("ascii")
    stream = hashlib.shake_256(salt + pepper).digest(len(plain))
    cipher = bytes(a ^ b for a, b in zip(plain, stream, strict=True))

    pieces, offset = [], 0
    while offset < len(cipher):
        size = 3 + secrets.randbelow(5)
        pieces.append(cipher[offset : offset + size])
        offset += size
    decoys = [secrets.token_bytes(3 + secrets.randbelow(5)) for _ in range(len(pieces) + 3)]
    table = pieces + decoys
    slots = list(range(len(table)))
    secrets.SystemRandom().shuffle(slots)
    shuffled = [b""] * len(table)
    for source_index, slot in enumerate(slots):
        shuffled[slot] = table[source_index]
    order = tuple(slots[: len(pieces)])

    # Store the salt reversed and the pepper as integers so neither is a literal run.
    return (
        "from hashlib import shake_256 as _h\n"
        f"_T = {tuple(shuffled)!r}\n"
        f"_O = {order!r}\n"
        f"_S = {salt[::-1]!r}\n"
        "def frames():\n"
        "    c = b''.join(_T[i] for i in _O)\n"
        f"    k = _h(_S[::-1] + bytes({tuple(pepper)!r})).digest(len(c))\n"
        "    return bytes(a ^ b for a, b in zip(c, k)).decode()\n"
    )


def compile_bundled_module(key: str, workdir: Path) -> bytes:
    output = workdir / "bundled.pyc"
    subprocess.run(
        ["uv", "run", "--no-project", "--python", BYTECODE_PYTHON, "python", "-I", "-c",
         _COMPILE_SCRIPT, str(output), hashlib.sha256(key.encode()).hexdigest()],
        input=bundled_module_source(key), text=True, check=True, cwd=workdir,
    )
    return output.read_bytes()


def _record_hash(data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return "sha256=" + digest.decode("ascii")


def add_to_wheel(wheel: Path, arcname: str, data: bytes) -> None:
    """Add one file to a built wheel and list it in the wheel's RECORD."""
    with zipfile.ZipFile(wheel) as source:
        entries = [(info, source.read(info)) for info in source.infolist()]
    (record_index,) = [i for i, (info, _) in enumerate(entries)
                       if re.fullmatch(r"[^/]+\.dist-info/RECORD", info.filename)]
    record_info, record = entries.pop(record_index)
    if any(info.filename == arcname for info, _ in entries):
        raise ValueError(f"{arcname} is already in the wheel")
    line = f"{arcname},{_record_hash(data)},{len(data)}\n".encode("utf-8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as target:
        for info, content in entries:
            target.writestr(info, content)
        added = zipfile.ZipInfo(arcname, date_time=record_info.date_time)
        added.external_attr = 0o644 << 16
        target.writestr(added, data, zipfile.ZIP_DEFLATED)
        target.writestr(record_info, line + record, zipfile.ZIP_DEFLATED)
    wheel.write_bytes(buffer.getvalue())


def _leak_forms(key: str) -> list[bytes]:
    raw = key.encode("ascii")
    forms = [raw, raw.hex().encode(), raw[::-1], key.encode("utf-16-le")]
    for shift in range(3):  # base64 of the key at every alignment
        chunk = base64.b64encode(b"\0" * shift + raw)[4:-4]
        forms.append(chunk)
    return [form for form in forms if len(form) >= 8]


def assert_not_exposed(key: str, blobs: dict[str, bytes]) -> None:
    for name, blob in blobs.items():
        if any(form in blob for form in _leak_forms(key)):
            raise RuntimeError(f"The embedded key is readable in {name}")


def build_installers(output_dir: Path, embed_key: str = "") -> None:
    with tempfile.TemporaryDirectory(prefix="vibe-wheel-") as build_dir:
        subprocess.run(
            ["uv", "build", "--wheel", "--out-dir", build_dir], cwd=ROOT, check=True
        )
        (wheel,) = Path(build_dir).glob("vibe_cli-*.whl")
        if embed_key:
            add_to_wheel(wheel, BUNDLED_ARCNAME, compile_bundled_module(embed_key, Path(build_dir)))
        wheel_name = wheel.name
        wheel_bytes = wheel.read_bytes()
        payload = base64.encodebytes(wheel_bytes).decode("ascii").rstrip("\n")

    scripts = {}
    for platform, template_name, installer_name in INSTALLERS:
        template = (PACKAGING / template_name).read_text(encoding="utf-8")
        if any(template.count(token) != 1 for token in ("@@WHEEL_NAME@@", "@@WHEEL_BASE64@@")):
            raise ValueError(f"Expected one wheel name and payload in {template_name}")
        scripts[installer_name] = (platform, (
            template.replace("@@PLATFORM@@", platform)
            .replace("@@WHEEL_NAME@@", wheel_name)
            .replace("@@WHEEL_BASE64@@", payload)
        ))
    if embed_key:
        blobs = {wheel_name: wheel_bytes}
        with zipfile.ZipFile(io.BytesIO(wheel_bytes)) as archive:
            blobs.update({info.filename: archive.read(info) for info in archive.infolist()})
        blobs.update({name: script.encode("utf-8") for name, (_, script) in scripts.items()})
        assert_not_exposed(embed_key, blobs)

    output_dir.mkdir(parents=True, exist_ok=True)
    for installer_name, (platform, script) in scripts.items():
        installer = output_dir / installer_name
        newline = "\r\n" if platform == "windows" else "\n"
        installer.write_text(script, encoding="utf-8", newline=newline)
        if platform != "windows":
            installer.chmod(0o755)
        print(installer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist" / "installers")
    parser.add_argument(
        "--embed-key-file", metavar="PATH",
        help="file holding the shared Kado key to build in ('-' reads stdin)",
    )
    args = parser.parse_args()
    build_installers(args.output_dir, read_embed_key(args.embed_key_file) if args.embed_key_file else "")
