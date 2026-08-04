from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import http.client
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any

from skill_alpha_env.config import Settings, get_settings


@dataclass(frozen=True)
class ChatResult:
    content: str
    reasoning_content: str
    model: str | None
    raw: dict[str, Any]
    latency_sec: float


class WorkerClient:
    """Small OpenAI-compatible chat/completions client.

    This intentionally uses the standard library so the environment bootstrap
    does not depend on OpenAI SDK versions.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        model: str | None = None,
        timeout_sec: int = 60,
        max_retries: int | None = None,
        base_retry_sleep_sec: float = 2.0,
        max_retry_sleep_sec: float | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model = model or self.settings.skill_update_model
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries or int(os.environ.get("OPENAI_MAX_RETRIES", "12"))
        self.base_retry_sleep_sec = base_retry_sleep_sec
        self.max_retry_sleep_sec = max_retry_sleep_sec or float(os.environ.get("OPENAI_MAX_RETRY_SLEEP_SEC", "300"))
        self.end_user = os.environ.get("OPENAI_X_END_USER") or os.environ.get("X_END_USER") or ""
        if not self.settings.openai_base_url:
            raise ValueError("OPENAI_BASE_URL is required")
        if not self.settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required")

    @staticmethod
    def _retry_after_seconds(value: str | None) -> float | None:
        if not value:
            return None
        try:
            return max(float(value), 0.0)
        except ValueError:
            pass
        try:
            dt = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        return max(dt.timestamp() - time.time(), 0.0)

    def _sleep_before_retry(self, attempt: int, retry_after: str | None = None, *, rate_limited: bool = False) -> None:
        wait_sec = self._retry_after_seconds(retry_after)
        if wait_sec is None:
            if rate_limited:
                wait_sec = 60.0 * (attempt + 1)
            else:
                wait_sec = self.base_retry_sleep_sec * (2**attempt)
        time.sleep(min(wait_sec, self.max_retry_sleep_sec))

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        model: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatResult:
        request_model = model or self.model
        payload: dict[str, Any] = {
            "model": request_model,
            "messages": messages,
        }
        if request_model.startswith("o"):
            payload["max_completion_tokens"] = max_tokens
        elif request_model.startswith("gpt-5"):
            payload["max_tokens"] = max_tokens
        elif request_model.startswith("claude-opus"):
            payload["max_tokens"] = max_tokens
        else:
            payload["max_tokens"] = max_tokens
            payload["temperature"] = temperature
        if extra_body:
            payload.update(extra_body)

        started = time.time()
        last_error: Exception | None = None
        raw: dict[str, Any]
        for attempt in range(self.max_retries):
            headers = {
                "Authorization": f"Bearer {self.settings.openai_api_key}",
                "Content-Type": "application/json",
            }
            if self.end_user:
                headers["X-End-User"] = self.end_user
            req = urllib.request.Request(
                f"{self.settings.openai_base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                last_error = RuntimeError(f"chat/completions failed: HTTP {exc.code}: {body}")
                if exc.code == 429 or 500 <= exc.code < 600:
                    if attempt < self.max_retries - 1:
                        self._sleep_before_retry(
                            attempt,
                            exc.headers.get("Retry-After"),
                            rate_limited=exc.code == 429,
                        )
                        continue
                raise RuntimeError(f"chat/completions failed: HTTP {exc.code}: {body}") from exc
            except (urllib.error.URLError, http.client.RemoteDisconnected, TimeoutError) as exc:
                last_error = exc
                if attempt < self.max_retries - 1:
                    self._sleep_before_retry(attempt)
                    continue
                raise RuntimeError(f"chat/completions failed after retries: {exc}") from exc
        else:
            raise RuntimeError(f"chat/completions failed after retries: {last_error}")

        latency = time.time() - started
        choice = raw.get("choices", [{}])[0]
        message = choice.get("message", {})
        content = self._message_text(message.get("content", ""))
        reasoning_content = self._message_text(
            message.get("reasoning_content", "")
            or message.get("reasoning", "")
            or message.get("reasoningContent", "")
        )
        # Some reasoning endpoints return the visible answer in alternative
        # fields or include only a reasoning channel. Keep downstream code from
        # treating a non-empty model response as an empty worker answer.
        if not content:
            content = self._message_text(
                message.get("text", "")
                or choice.get("text", "")
                or raw.get("output_text", "")
            )
        if not content and reasoning_content:
            content = reasoning_content
        return ChatResult(
            content=content,
            reasoning_content=reasoning_content,
            model=raw.get("model"),
            raw=raw,
            latency_sec=latency,
        )

    @staticmethod
    def _message_text(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            parts: list[str] = []
            for item in value:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text") or item.get("content") or item.get("reasoning_content")
                    if text is not None:
                        parts.append(str(text))
                else:
                    parts.append(str(item))
            return "\n".join(part for part in parts if part)
        if isinstance(value, dict):
            text = value.get("text") or value.get("content") or value.get("reasoning_content")
            return str(text) if text is not None else json.dumps(value, ensure_ascii=False)
        return str(value)

    def smoke_test(self) -> ChatResult:
        return self.chat(
            [{"role": "user", "content": "Return exactly: pong"}],
            max_tokens=8,
            temperature=0.0,
        )
