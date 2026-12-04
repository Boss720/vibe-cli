"""Kado Chat Completions transport for Vibe's shared generation flows."""

from __future__ import annotations

import hmac
import json
import os
import socket
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from vibe.client import GeminiClient
from vibe.models import AuthError, VibeError

_BASE_URL = "https://api.kado.so/v1"
_MAX_REQUEST_BYTES = 2 * 1024 * 1024
_AUTH_HINT = "Set KADO_API_KEY or configure kado_key_file with your Kado key's path."


def read_key(filename: str = "") -> str:
    key = os.environ.get("KADO_API_KEY", "").strip()
    if not key and filename:
        try:
            key = Path(filename).expanduser().read_text(encoding="utf-8").strip()
        except (OSError, RuntimeError, UnicodeError):
            raise AuthError("Cannot read the configured Kado key file.", _AUTH_HINT) from None
    if not key:
        from vibe.store import bundled_access

        key = bundled_access()
    if not key:
        raise AuthError("No Kado API key configured.", _AUTH_HINT)
    return validate_key_text(key)


def validate_key_text(key: str) -> str:
    key = key.strip()
    if not key or not all("!" <= char <= "~" for char in key):
        raise AuthError("Expected a single Kado API key.", _AUTH_HINT)
    return key


class KadoClient(GeminiClient):
    provider_name = "Kado API"
    auth_service = "Kado"
    auth_hint = _AUTH_HINT

    def __init__(self, key: str, cache_dir: Path) -> None:
        super().__init__(key, cache_dir, sdk_client=_KadoAPI(key))

    def _cache_file(self) -> Path:
        return self._cache_dir / "kado-models.json"

    def _build_thinking_config(self, model: str, think: str) -> None:
        # Managed Kado models use gateway defaults.
        return None


class _KadoAPI:
    def __init__(self, key: str) -> None:
        self.key = key
        self.models = self
        # Scope the identifier to this installation's local account and credential.
        # No new state is needed for private invocations.
        account = f"vibe:kado:{socket.gethostname()}:{Path.home()}"
        self.safety_identifier = hmac.digest(key.encode(), account.encode(), "sha256").hex()

    def _request(self, path: str, payload: dict | None = None):
        data = json.dumps(payload).encode() if payload is not None else None
        if data is not None and len(data) > _MAX_REQUEST_BYTES:
            raise VibeError("Kado requests are limited to 2 MiB.", "Reduce the input size.")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        request = Request(_BASE_URL + path, data=data, headers=headers)
        request.add_unredirected_header("Authorization", f"Bearer {self.key}")
        try:
            return urlopen(request, timeout=60)
        except HTTPError as exc:
            # Keep status and retry headers for the shared error handler.
            exc.close()
            raise

    def list(self):
        with self._request("/models") as response:
            models = json.load(response)["data"]
        for model in models:
            yield {
                "name": model["id"],
                "display_name": model.get("name") or model["id"],
                "supported_actions": ["generateContent"],
            }

    def _complete(self, model, contents, config, *, stream):
        config = config or {}
        messages = []
        if system := config.get("system_instruction"):
            messages.append({"role": "system", "content": system})
        if isinstance(contents, str):
            messages.append({"role": "user", "content": contents})
        else:
            messages.extend(
                {
                    "role": "assistant" if item["role"] == "model" else "user",
                    "content": "".join(part["text"] for part in item["parts"]),
                }
                for item in contents
            )
        payload = {
            "model": model,
            "messages": messages,
            "stream": stream,
            "safety_identifier": self.safety_identifier,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        elif config.get("response_schema"):
            payload["response_format"] = {"type": "json_object"}
        return self._request("/chat/completions", payload)

    @staticmethod
    def _result(body, message_field):
        if body.get("error"):
            raise VibeError("Kado returned an error while generating a response.")
        choices = body.get("choices") or []
        message = (choices[0].get(message_field) or {}) if choices else {}
        result = {"text": message.get("content") or ""}
        if usage := body.get("usage"):
            result["usage_metadata"] = {
                "prompt_token_count": usage.get("prompt_tokens"),
                "candidates_token_count": usage.get("completion_tokens"),
            }
        return result

    def generate_content(self, *, model, contents, config):
        with self._complete(model, contents, config, stream=False) as response:
            return self._result(json.load(response), "message")

    def generate_content_stream(self, *, model, contents, config):
        with self._complete(model, contents, config, stream=True) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    return
                if data:
                    yield self._result(json.loads(data), "delta")
