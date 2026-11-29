from collections.abc import Mapping
import os
from pathlib import Path
import subprocess

import pytest

from vibe.context import collect_context, detect_shell, format_context


def test_top_level_metadata_only(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "docs").mkdir()
    (root / "docs" / "nested").write_text("nested-content-canary")
    (root / "README.md").write_text("ordinary-content-canary")
    (root / "a\nb\u200b.txt").touch()

    private_names = (
        ".env", ".ENV.production", "my.env", "server.PEM", "server.key",
        "ca.crt", "id_rsa.pub", ".netrc", ".npmrc", ".pypirc",
        "app-secret.json", "myCredentials.json", "accessTOKEN.txt",
    )
    for name in private_names:
        (root / name).write_text("private-content-canary")
    for name in (".ssh", ".aws", ".gnupg"):
        (root / name).mkdir()

    monkeypatch.setenv("GEMINI_API_KEY", "api-value-canary")
    monkeypatch.setenv("UNRELATED_VAR", "unrelated-value-canary")

    def deny_read(*args, **kwargs):
        raise AssertionError("Context collection attempted to open a file through pathlib")

    monkeypatch.setattr(Path, "open", deny_read)
    context = collect_context(root, env={"SHELL": "/private-location/bash"})
    block = format_context(context)
    assert context.cwd_name == "workspace"
    assert context.shell == "bash"
    assert context.files == ["README.md", "ab.txt", "docs/"]
    assert not context.files_truncated
    monkeypatch.undo()
    monkeypatch.setenv("GEMINI_API_KEY", "api-value-canary")
    monkeypatch.setenv("UNRELATED_VAR", "unrelated-value-canary")
    monkeypatch.setenv("VIBE_SHELL", "/private-location/bash")
    assert format_context(collect_context(root)) == block
    for text in (*private_names, ".ssh", ".aws", ".gnupg", str(tmp_path),
                 "canary", "nested", "private-location", "GEMINI_API_KEY", "UNRELATED_VAR"):
        assert text not in block


class ShellHints(Mapping):
    def __getitem__(self, key):
        if key == "VIBE_SHELL":
            return r"C:\hidden\pwsh.exe"
        raise AssertionError(f"Unexpected environment lookup: {key}")

    def __iter__(self):
        raise AssertionError("Environment enumeration")

    def __len__(self):
        raise AssertionError("Environment enumeration")


def test_shell_override_and_environment_access(tmp_path):
    assert detect_shell({"SHELL": "/bin/zsh"}) == "zsh"
    assert detect_shell({"VIBE_SHELL": "fish", "SHELL": "/bin/bash"}) == "fish"
    ctx = collect_context(tmp_path, env=ShellHints())
    assert ctx.shell == "powershell"
    assert "hidden" not in format_context(ctx)


def test_file_cap_and_clean_name(tmp_path):
    for name in ("z", "b", "a" * 180, ".env"):
        (tmp_path / name).touch()
    ctx = collect_context(tmp_path, max_files=2)
    assert ctx.files == ["a" * 120, "b"]
    assert ctx.files_truncated
    assert "…" in format_context(ctx)
    assert collect_context(tmp_path, max_files=0).files_truncated


def test_git_uses_only_metadata_command(tmp_path, monkeypatch):
    def git(args, **kwargs):
        assert Path(args[0]).is_absolute()
        assert not Path(args[0]).is_relative_to(tmp_path)
        assert args[1:] == ["rev-parse", "--git-dir", "--abbrev-ref", "HEAD"]
        assert kwargs["cwd"] == tmp_path
        assert kwargs["timeout"] < 1
        assert "GEMINI_API_KEY" not in kwargs["env"]
        assert kwargs["env"]["GIT_CONFIG_NOSYSTEM"] == "1"
        return subprocess.CompletedProcess(args, 0, ".git\nfeature\u001b\u200b\n", "")

    monkeypatch.setattr(subprocess, "run", git)
    ctx = collect_context(tmp_path)
    assert ctx.git_repo
    assert ctx.git_branch == "feature"


def test_missing_git_and_directory(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "run", unavailable)
    ctx = collect_context(tmp_path / "missing")
    assert not ctx.git_repo
    assert ctx.files == []


@pytest.mark.parametrize(
    ("name", "visible"),
    [
        ("prod.env.local", False), ("server.key.bak", False),
        ("terraform.tfstate", False), ("terraform.tfstate.backup", False),
        (".pgpass", False), (".my.cnf", False), (".htpasswd", False),
        ("deploy_ed25519", False), ("api_key.txt", False),
        ("apikey.json", False), ("private_key.txt", False),
        ("environment.yml", True), ("keyboard.py", True), ("tokenizer.py", True),
    ],
)
def test_review_secret_names(tmp_path, name, visible):
    (tmp_path / name).write_text("content-canary")
    context = collect_context(tmp_path)
    block = format_context(context)
    assert (name in context.files) == visible
    assert (name in block) == visible
    assert "content-canary" not in block


@pytest.mark.parametrize("entry", ["", ".", "bin", "absolute", "symlink"])
def test_git_never_launches_workspace_executable(tmp_path, monkeypatch, entry):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    repo_git = workspace / "git"
    repo_git.write_text("#!/bin/sh\nexit 99\n")
    repo_git.chmod(0o755)
    alias = tmp_path / "alias"
    alias.mkdir()
    (alias / "git").symlink_to(repo_git)
    monkeypatch.chdir(workspace)
    directory = str(workspace) if entry == "absolute" else str(alias) if entry == "symlink" else entry
    monkeypatch.setattr(os, "defpath", directory)
    monkeypatch.setenv("PATH", directory)

    def forbidden(*args, **kwargs):
        pytest.fail("Attempted to launch a workspace executable")

    monkeypatch.setattr(subprocess, "run", forbidden)
    assert not collect_context(workspace).git_repo
