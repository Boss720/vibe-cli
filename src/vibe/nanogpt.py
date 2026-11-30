"""NanoGPT subscription transport for Vibe's shared generation flows."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from vibe.client import GeminiClient
from vibe.models import AuthError, VibeError

DEFAULT_MODEL = "z-ai/glm-latest"
_BASE_URL = "https://nano-gpt.com/api/subscription/v1"


def read_key(filename: str) -> str:
    try:
        key = Path(filename).expanduser().read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        raise AuthError("Cannot read the configured NanoGPT key file.") from None
    if not key or not all("!" <= char <= "~" for char in key):
        raise AuthError("The configured NanoGPT key file must contain only the API key.")
    return key


class NanoGPTClient(GeminiClient):
    provider_name = "NanoGPT API"
    auth_service = "NanoGPT"
    auth_hint = "Check the configured NanoGPT key file and subscription."

    def __init__(self, key: str, cache_dir: Path) -> None:
        super().__init__(key, cache_dir, sdk_client=_SubscriptionAPI(key))

    def _cache_file(self) -> Path:
        return self._cache_dir / "nanogpt-models.json"

    def _build_thinking_config(self, model: str, think: str) -> None:
        # NanoGPT exposes thinking variants as model IDs.
        return None


class _SubscriptionAPI:
    def __init__(self, key: str) -> None:
        self.key = key
        self.models = self

    def _request(self, path: str, payload: dict | None = None):
        request = Request(
            _BASE_URL + path,
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        try:
            return urlopen(request, timeout=60)
        except HTTPError as exc:
            # Keep status and retry headers for the shared error handler.
            exc.close()
            raise

    def list(self):
        with self._request("/models?detailed=true") as response:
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
        payload = {"model": model, "messages": messages, "stream": stream}
        if stream:
            payload["stream_options"] = {"include_usage": True}
        elif config.get("response_schema"):
            payload["response_format"] = {"type": "json_object"}
        return self._request("/chat/completions", payload)

    @staticmethod
    def _result(body, message_field):
        if body.get("error"):
            raise VibeError("NanoGPT returned an error while generating a response.")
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
