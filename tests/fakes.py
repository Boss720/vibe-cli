"""Test doubles shared by the UI, flow, CLI and REPL tests."""

from __future__ import annotations

import io

from vibe.models import CommandSuggestion, ModelInfo, ResponseMeta, Usage


class Tty(io.StringIO):
    def isatty(self) -> bool:
        return True


def meta(model: str = "fake-model") -> ResponseMeta:
    return ResponseMeta(model=model, seconds=0.8, usage=Usage(412, 128))


class Handle:
    def __init__(self, chunks, model="fake-model", error=None):
        self._chunks = chunks
        self._error = error
        self.meta = meta(model)
        self.text = ""

    def __iter__(self):
        if self._error:
            raise self._error
        for chunk in self._chunks:
            self.text += chunk
            yield chunk


class FakeClient:
    """Queue suggestions or exceptions; record every call."""

    def __init__(self, suggestions=(), chunks=("Hello ", "**world**\n"), errors=()):
        self.suggestions = list(suggestions)
        self.chunks = list(chunks)
        self.errors = list(errors)  # raised by stream(), one per call
        self.calls: list[dict] = []

    def suggest_command(self, request, context_block, shell, model, think="off",
                        failed_command="", stderr="", exit_code=None):
        self.calls.append(dict(kind="suggest", request=request, model=model, shell=shell,
                               failed_command=failed_command, stderr=stderr,
                               exit_code=exit_code))
        item = self.suggestions.pop(0)
        if isinstance(item, Exception):
            raise item
        return item, meta(model)

    def stream(self, messages, model, system="", think="off"):
        self.calls.append(dict(kind="stream", messages=list(messages), model=model,
                               system=system, think=think))
        error = self.errors.pop(0) if self.errors else None
        return Handle(self.chunks, model, error)

    def explain_command(self, command, shell, model, think="off"):
        self.calls.append(dict(kind="explain", command=command, model=model))
        return Handle(["It lists files.\n"], model)

    def list_models(self, refresh=False):
        self.calls.append(dict(kind="list", refresh=refresh))
        return [ModelInfo("gemini-3.8-flash"), ModelInfo("gemini-3.5-flash-lite")]


def suggestion(command="ls -la", risk="safe", warnings=()):
    return CommandSuggestion(command, "Lists files.", risk, list(warnings))
