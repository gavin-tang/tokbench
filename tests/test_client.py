import json
import asyncio

import httpx

from tokbench.client import OpenAICompatibleClient, RequestSpec
from tokbench.config import ModelConfig, ServiceConfig


def _service(stream: bool = True) -> ServiceConfig:
    return ServiceConfig(
        name="svc",
        base_url="https://example.test/v1",
        api_key_env=None,
        models=[ModelConfig(name="m")],
        stream=stream,
    )


def test_plain_chat_accepts_reasoning_content() -> None:
    asyncio.run(_plain_chat_accepts_reasoning_content())


async def _plain_chat_accepts_reasoning_content() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "", "reasoning_content": "thinking"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3},
            },
        )

    service = _service(stream=False)
    client = OpenAICompatibleClient(service, transport=httpx.MockTransport(handler))
    try:
        record = await client.chat(RequestSpec(service=service, model="m", prompt="p", scenario="baseline"))
    finally:
        await client.aclose()

    assert record.success is True
    assert record.reasoning_chars == len("thinking")
    assert record.completion_tokens == 3
    assert record.estimated_tokens is False


def test_stream_chat_extracts_ttft_and_usage() -> None:
    asyncio.run(_stream_chat_extracts_ttft_and_usage())


async def _stream_chat_extracts_ttft_and_usage() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        chunks = [
            {"choices": [{"delta": {"content": "hello"}}]},
            {"choices": [{"delta": {"content": " world"}}]},
            {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
        ]
        body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, content=body.encode(), headers={"Content-Type": "text/event-stream"})

    service = _service(stream=True)
    client = OpenAICompatibleClient(service, transport=httpx.MockTransport(handler))
    try:
        record = await client.chat(RequestSpec(service=service, model="m", prompt="p", scenario="baseline"))
    finally:
        await client.aclose()

    assert record.success is True
    assert record.content_chars == len("hello world")
    assert record.prompt_tokens == 5
    assert record.completion_tokens == 2
    assert record.ttft_seconds is not None
