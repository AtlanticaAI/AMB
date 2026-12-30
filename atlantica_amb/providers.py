"""Model providers used by the evaluation runner.

The HTTP provider speaks the OpenAI-compatible chat-completions protocol, so it
works with OpenRouter, Fireworks, Modal endpoints, vLLM, and similar services.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import random
import re
import time
import urllib.parse
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Protocol

from .schema import EvalCase


DEFAULT_USER_AGENT = "atlantica-amb/0.1.1 (+https://atlantica.ma)"
_RETRYABLE_HTTP_STATUSES = frozenset({429, 502, 503, 504})
_MAX_RETRY_AFTER_SECONDS = 120.0
_INTERNAL_HOST_SUFFIXES = (".local", ".internal", ".localhost", ".localdomain")
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)


def _is_internal_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    host = hostname.strip().lower().rstrip(".")
    if host == "localhost" or host.endswith(_INTERNAL_HOST_SUFFIXES):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return bool(ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved)


def sanitize_url(url: str) -> str:
    """Scrub credentials, query params, fragments, and internal hosts from a URL."""
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return "<redacted-url>"
    if _is_internal_host(parts.hostname):
        return "<redacted-internal-url>"
    netloc = parts.netloc.rpartition("@")[2]
    return parts._replace(netloc=netloc, query="", fragment="").geturl()


def redact_urls(text: str) -> str:
    """Redact credentials, query params, and internal URLs embedded in error text."""
    def _replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        trimmed = raw.rstrip(".,;:)]}")
        suffix = raw[len(trimmed):]
        return sanitize_url(trimmed) + suffix

    return _URL_IN_TEXT_RE.sub(_replace, text)


def _retry_after_seconds(value: str | None) -> float:
    """Read a ``Retry-After`` header (seconds or an HTTP date), capped; 0 if absent."""
    if not value:
        return 0.0
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return 0.0
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        seconds = (when - datetime.now(timezone.utc)).total_seconds()
    # `not >` also turns NaN into 0
    return min(seconds, _MAX_RETRY_AFTER_SECONDS) if seconds > 0 else 0.0


_REASONING_BLOCKS = re.compile(
    r"^\s*(?:<think>(?:.*?</think>|.*)|<\|channel>thought(?:.*?<channel\|>|.*))\s*",
    flags=re.DOTALL,
)


def strip_reasoning(text: str) -> str:
    """Drop a leading reasoning block some servers leave in the answer.

    Scoring must see only the answer. Servers with a reasoning parser move the
    reasoning to `reasoning_content`; without one, `<think>...</think>` (Qwen,
    Jais) or Gemma's thought channel can appear at the start of `content`,
    including an unclosed block if generation was truncated at `max_tokens`.
    """
    return _REASONING_BLOCKS.sub("", text, count=1)


class ProviderError(RuntimeError):
    """Raised when a provider cannot produce an answer."""

    def __init__(self, message: str) -> None:
        super().__init__(redact_urls(str(message)))


class Provider(Protocol):
    name: str
    model: str

    def complete(self, case: EvalCase) -> str:
        """Return the model's answer for one case."""


class MockProvider:
    """Offline provider for smoke tests.

    It returns the reference answer when one exists, or includes required
    `must_include` tokens for reference-less rubric cases so offline pipeline
    smoke runs stay green without pretending to measure model quality.
    """

    name = "mock"

    def __init__(self, model: str = "mock-v1") -> None:
        self.model = model
        self.last_usage: dict[str, Any] | None = None
        self.last_cost_usd: float | None = None

    def complete(self, case: EvalCase) -> str:
        if case.reference:
            return case.reference
        required: list[str] = []
        for item in case.checks.must_include:
            if isinstance(item, str):
                required.append(item.split("|")[0])
            elif item:
                required.append(str(item[0]))
        suffix = f" ({' '.join(required)})" if required else ""
        return f"[mock output for {case.id}] {case.prompt}{suffix}"


class FixedProvider:
    """Return pre-written answers keyed by case id. Used by the tests."""

    name = "fixed"

    def __init__(self, outputs: dict[str, str], model: str = "fixed-v1") -> None:
        self.outputs = outputs
        self.model = model
        self.last_usage: dict[str, Any] | None = None
        self.last_cost_usd: float | None = None

    def complete(self, case: EvalCase) -> str:
        try:
            return self.outputs[case.id]
        except KeyError:
            raise ProviderError(f"no fixed output for case {case.id!r}") from None


class OpenAICompatibleProvider:
    """Call an OpenAI-compatible ``/chat/completions`` endpoint with HTTP keep-alive."""

    name = "openai"

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "https://openrouter.ai/api/v1",
        api_key: str = "",
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout: float = 60.0,
        extra_headers: dict[str, str] | None = None,
        prompt_usd_per_million: float | None = None,
        completion_usd_per_million: float | None = None,
        extra_body: dict[str, Any] | None = None,
        merge_system: bool = False,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
    ) -> None:
        self.model = model
        # Some chat templates (Gemma 2) reject a system role; fold it into the
        # user turn instead.
        self.merge_system = merge_system
        self.extra_body = dict(extra_body or {})
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/chat/completions"):
            self.url = self.base_url
        else:
            self.url = f"{self.base_url}/chat/completions"
        parts = urllib.parse.urlsplit(self.url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"unsupported base_url: {sanitize_url(base_url)!r}")
        self._scheme = parts.scheme
        self._host = parts.hostname
        self._port = parts.port
        self._request_target = parts.path or "/"
        if parts.query:
            self._request_target = f"{self._request_target}?{parts.query}"
        self._safe_url = sanitize_url(self.url)
        self._conn: http.client.HTTPConnection | None = None

        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.extra_headers = dict(extra_headers or {})
        self.prompt_usd_per_million = prompt_usd_per_million
        self.completion_usd_per_million = completion_usd_per_million
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self.last_usage: dict[str, Any] | None = None
        self.last_cost_usd: float | None = None

    def _get_connection(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self._scheme == "https":
                self._conn = http.client.HTTPSConnection(
                    self._host, self._port, timeout=self.timeout
                )
            else:
                self._conn = http.client.HTTPConnection(
                    self._host, self._port, timeout=self.timeout
                )
        return self._conn

    def _reset_connection(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def close(self) -> None:
        """Close any pooled keep-alive connection."""
        self._reset_connection()

    def __enter__(self) -> "OpenAICompatibleProvider":
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        self.close()
        return False

    @property
    def settings(self) -> dict[str, Any]:
        """What shapes the answers, saved in the run manifest. The key is left out."""
        parts = urllib.parse.urlsplit(self.base_url)
        return {
            "base_url": parts._replace(netloc=parts.netloc.rpartition("@")[2], query="").geturl(),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "merge_system": self.merge_system,
            "extra_body": self.extra_body,
        }

    def _messages(self, case: EvalCase) -> list[dict[str, str]]:
        if case.system and self.merge_system:
            return [{"role": "user", "content": f"{case.system}\n\n{case.prompt}"}]
        messages: list[dict[str, str]] = []
        if case.system:
            messages.append({"role": "system", "content": case.system})
        messages.append({"role": "user", "content": case.prompt})
        return messages

    def _wait(self, attempt: int, retry_after: str | None = None) -> None:
        base = self.retry_backoff_seconds * (2**attempt)
        # Equal jitter in [0.5 * base, base] avoids thundering-herd retries while
        # still honoring any server-supplied Retry-After floor.
        jittered = base * (0.5 + random.random() * 0.5) if base > 0 else 0.0
        delay = max(jittered, _retry_after_seconds(retry_after))
        if delay > 0:
            time.sleep(delay)

    def _post_json(
        self, body_bytes: bytes, headers: dict[str, str]
    ) -> tuple[int, str | None, str]:
        conn = self._get_connection()
        conn.request("POST", self._request_target, body=body_bytes, headers=headers)
        response = conn.getresponse()
        raw = response.read()
        status = response.status
        retry_after = response.getheader("Retry-After")
        if response.will_close:
            self._reset_connection()
        return status, retry_after, raw.decode("utf-8", errors="replace")

    def complete(self, case: EvalCase) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(case),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        for key, value in self.extra_body.items():
            if key not in payload:
                payload[key] = value
        headers = {
            "Content-Type": "application/json",
            "Connection": "keep-alive",
            "User-Agent": DEFAULT_USER_AGENT,
            **self.extra_headers,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        body = ""
        attempts = self.max_retries + 1
        for attempt in range(attempts):
            try:
                status, retry_after, text = self._post_json(body_bytes, headers)
            except TimeoutError as exc:
                self._reset_connection()
                if attempt + 1 < attempts:
                    self._wait(attempt)
                    continue
                raise ProviderError(f"request to {self._safe_url} timed out") from exc
            except (
                ConnectionResetError,
                BrokenPipeError,
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
            ) as exc:
                self._reset_connection()
                if attempt + 1 < attempts:
                    self._wait(attempt)
                    continue
                raise ProviderError(f"could not reach {self._safe_url}: {exc}") from exc
            except (OSError, http.client.HTTPException) as exc:
                self._reset_connection()
                raise ProviderError(f"could not reach {self._safe_url}: {exc}") from exc

            if 200 <= status < 300:
                body = text
                break

            detail = text[:1500]
            if status in _RETRYABLE_HTTP_STATUSES and attempt + 1 < attempts:
                self._wait(attempt, retry_after)
                continue
            raise ProviderError(f"HTTP {status} from {self._safe_url}: {detail}")

        try:
            data = json.loads(body)
            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage")
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                f"unexpected response from {self._safe_url}: {body[:1500]}"
            ) from exc

        # A reasoning model that spent its whole budget thinking returns no
        # content; score that as an empty answer rather than a provider error.
        if content is None:
            content = ""
        # Some providers return a list of content parts instead of a string.
        if isinstance(content, list):
            content = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict)
            )
        if not isinstance(content, str):
            raise ProviderError(
                f"unexpected content type from {self._safe_url}: {type(content).__name__}"
            )

        if isinstance(usage, dict):
            self.last_usage = {
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            }
        else:
            self.last_usage = None

        if (
            self.last_usage
            and self.prompt_usd_per_million is not None
            and self.completion_usd_per_million is not None
        ):
            prompt_tokens = self.last_usage.get("prompt_tokens") or 0
            completion_tokens = self.last_usage.get("completion_tokens") or 0
            self.last_cost_usd = round(
                (
                    prompt_tokens * self.prompt_usd_per_million
                    + completion_tokens * self.completion_usd_per_million
                )
                / 1_000_000,
                8,
            )
        else:
            self.last_cost_usd = None

        return strip_reasoning(content)
