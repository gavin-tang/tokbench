from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .config import ServiceConfig
from .records import RequestRecord
from .tokens import count_text_tokens


@dataclass(frozen=True)
class RequestSpec:
    service: ServiceConfig
    model: str
    prompt: str
    scenario: str
    phase: str = "measurement"
    context_tokens_target: int | None = None
    cache_phase: str | None = None
    qps: float | None = None
    concurrency: int | None = None
    stream: bool | None = None


class OpenAICompatibleClient:
    def __init__(self, service: ServiceConfig, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.service = service
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(service.timeout_seconds),
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat(self, spec: RequestSpec) -> RequestRecord:
        stream = self.service.stream if spec.stream is None else spec.stream
        payload = self._payload(spec, stream=stream)
        headers = self._headers()
        started = time.time()
        start_perf = time.perf_counter()
        try:
            if stream:
                result = await self._stream_chat(payload, headers=headers, start_perf=start_perf)
            else:
                result = await self._plain_chat(payload, headers=headers, start_perf=start_perf)
            ended = time.time()
            latency = time.perf_counter() - start_perf
            prompt_tokens, completion_tokens, estimated = _resolve_tokens(
                prompt=spec.prompt,
                model=spec.model,
                usage=result.usage,
                content=result.content,
                reasoning_content=result.reasoning_content,
            )
            output_tok_per_s = _output_tok_per_s(
                completion_tokens=completion_tokens,
                latency_seconds=latency,
                ttft_seconds=result.ttft_seconds,
            )
            success = result.http_status < 400 and (bool(result.content) or bool(result.reasoning_content))
            return RequestRecord(
                service=spec.service.name,
                model=spec.model,
                scenario=spec.scenario,
                phase=spec.phase,
                context_tokens_target=spec.context_tokens_target,
                cache_phase=spec.cache_phase,
                qps=spec.qps,
                concurrency=spec.concurrency,
                stream=stream,
                started_at=started,
                ended_at=ended,
                success=success,
                http_status=result.http_status,
                error_type=None if success else "empty_response",
                error_message=None if success else "response did not contain content or reasoning_content",
                latency_seconds=latency,
                ttft_seconds=result.ttft_seconds,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                estimated_tokens=estimated,
                output_tok_per_s=output_tok_per_s,
                content_chars=len(result.content),
                reasoning_chars=len(result.reasoning_content),
            )
        except Exception as exc:
            ended = time.time()
            latency = time.perf_counter() - start_perf
            http_status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            return RequestRecord(
                service=spec.service.name,
                model=spec.model,
                scenario=spec.scenario,
                phase=spec.phase,
                context_tokens_target=spec.context_tokens_target,
                cache_phase=spec.cache_phase,
                qps=spec.qps,
                concurrency=spec.concurrency,
                stream=stream,
                started_at=started,
                ended_at=ended,
                success=False,
                http_status=http_status,
                error_type=type(exc).__name__,
                error_message=_safe_error_message(exc),
                latency_seconds=latency,
                ttft_seconds=None,
                prompt_tokens=None,
                completion_tokens=None,
                estimated_tokens=True,
                output_tok_per_s=None,
                content_chars=0,
                reasoning_chars=0,
            )

    def _payload(self, spec: RequestSpec, *, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": spec.model,
            "messages": [{"role": "user", "content": spec.prompt}],
            "temperature": self.service.temperature,
            "max_tokens": self.service.max_output_tokens,
            "stream": stream,
        }
        if stream and self.service.include_usage:
            payload["stream_options"] = {"include_usage": True}
        return payload

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.service.api_key_env:
            api_key = os.environ.get(self.service.api_key_env)
            if not api_key:
                raise RuntimeError(f"environment variable {self.service.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {api_key}"
        headers.update(self.service.headers)
        return headers

    async def _plain_chat(self, payload: dict[str, Any], *, headers: dict[str, str], start_perf: float) -> "_ChatResult":
        response = await self._client.post(_chat_url(self.service.base_url), json=payload, headers=headers)
        response.raise_for_status()
        data = response.json()
        content, reasoning = _extract_plain_content(data)
        return _ChatResult(
            http_status=response.status_code,
            content=content,
            reasoning_content=reasoning,
            usage=data.get("usage") or {},
            ttft_seconds=None,
        )

    async def _stream_chat(self, payload: dict[str, Any], *, headers: dict[str, str], start_perf: float) -> "_ChatResult":
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage: dict[str, Any] = {}
        ttft_seconds: float | None = None
        status_code = 0
        async with self._client.stream("POST", _chat_url(self.service.base_url), json=payload, headers=headers) as response:
            status_code = response.status_code
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line.removeprefix("data:").strip()
                if not raw or raw == "[DONE]":
                    continue
                try:
                    chunk = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                delta = _extract_delta(chunk)
                if delta.content or delta.reasoning_content:
                    if ttft_seconds is None:
                        ttft_seconds = time.perf_counter() - start_perf
                    if delta.content:
                        content_parts.append(delta.content)
                    if delta.reasoning_content:
                        reasoning_parts.append(delta.reasoning_content)
        return _ChatResult(
            http_status=status_code,
            content="".join(content_parts),
            reasoning_content="".join(reasoning_parts),
            usage=usage,
            ttft_seconds=ttft_seconds,
        )


@dataclass(frozen=True)
class _Delta:
    content: str
    reasoning_content: str


@dataclass(frozen=True)
class _ChatResult:
    http_status: int
    content: str
    reasoning_content: str
    usage: dict[str, Any]
    ttft_seconds: float | None


def _chat_url(base_url: str) -> str:
    if base_url.rstrip("/").endswith("/chat/completions"):
        return base_url.rstrip("/")
    return f"{base_url.rstrip('/')}/chat/completions"


def _extract_plain_content(data: dict[str, Any]) -> tuple[str, str]:
    choices = data.get("choices") or []
    if not choices:
        return "", ""
    message = choices[0].get("message") or {}
    return str(message.get("content") or ""), str(message.get("reasoning_content") or "")


def _extract_delta(chunk: dict[str, Any]) -> _Delta:
    choices = chunk.get("choices") or []
    if not choices:
        return _Delta("", "")
    delta = choices[0].get("delta") or {}
    return _Delta(str(delta.get("content") or ""), str(delta.get("reasoning_content") or ""))


def _resolve_tokens(
    *,
    prompt: str,
    model: str,
    usage: dict[str, Any],
    content: str,
    reasoning_content: str,
) -> tuple[int | None, int | None, bool]:
    prompt_tokens = _int_or_none(usage.get("prompt_tokens"))
    completion_tokens = _int_or_none(usage.get("completion_tokens"))
    estimated = False
    if prompt_tokens is None:
        counted = count_text_tokens(prompt, model=model)
        prompt_tokens = counted.value
        estimated = True or counted.estimated
    if completion_tokens is None:
        counted = count_text_tokens(content + reasoning_content, model=model)
        completion_tokens = counted.value
        estimated = True or counted.estimated
    return prompt_tokens, completion_tokens, estimated


def _output_tok_per_s(
    *,
    completion_tokens: int | None,
    latency_seconds: float,
    ttft_seconds: float | None,
) -> float | None:
    if not completion_tokens:
        return None
    generation_seconds = latency_seconds - (ttft_seconds or 0)
    if generation_seconds <= 0:
        generation_seconds = latency_seconds
    if generation_seconds <= 0:
        return None
    return completion_tokens / generation_seconds


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_error_message(exc: Exception) -> str:
    text = str(exc)
    if len(text) > 500:
        text = text[:500] + "..."
    return text
