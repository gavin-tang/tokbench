from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

from .client import OpenAICompatibleClient, RequestSpec
from .config import BenchConfig, LoadStep, ServiceConfig
from .records import RequestRecord
from .reporting import summarize_records
from .tokens import build_prompt_for_target_tokens


class BenchmarkRunner:
    def __init__(self, config: BenchConfig) -> None:
        self.config = config

    async def run(self, scenario: str, *, requests: int | None = None) -> list[RequestRecord]:
        if scenario == "all":
            records: list[RequestRecord] = []
            for item in ("baseline", "context", "cache", "capacity"):
                records.extend(await self.run(item, requests=requests))
            return records
        if scenario == "baseline":
            return await self._run_baseline(requests=requests)
        if scenario == "context":
            return await self._run_context(requests=requests)
        if scenario == "cache":
            return await self._run_cache(requests=requests)
        if scenario == "capacity":
            return await self._run_capacity()
        raise ValueError(f"unknown scenario {scenario!r}")

    async def smoke(self) -> list[RequestRecord]:
        records: list[RequestRecord] = []
        for service in self.config.services:
            async with _managed_client(service) as client:
                for model in service.models:
                    prompt = "Reply with a short benchmark acknowledgement."
                    spec = RequestSpec(
                        service=service,
                        model=model.name,
                        prompt=prompt,
                        scenario="smoke",
                        qps=1,
                        concurrency=1,
                        stream=service.stream,
                    )
                    records.append(await client.chat(spec))
        return records

    async def _run_baseline(self, *, requests: int | None) -> list[RequestRecord]:
        records: list[RequestRecord] = []
        for service in self.config.services:
            total = requests or service.baseline_requests
            prompt, prompt_count = build_prompt_for_target_tokens(256)
            async with _managed_client(service) as client:
                for model in service.models:
                    records.extend(
                        await _run_fixed_rate(
                            total_requests=total,
                            duration_seconds=None,
                            qps=service.baseline_qps,
                            concurrency=service.baseline_concurrency,
                            factory=lambda i, service=service, model=model, prompt=prompt: client.chat(
                                RequestSpec(
                                    service=service,
                                    model=model.name,
                                    prompt=prompt,
                                    scenario="baseline",
                                    context_tokens_target=prompt_count.value,
                                    qps=service.baseline_qps,
                                    concurrency=service.baseline_concurrency,
                                )
                            ),
                        )
                    )
        return records

    async def _run_context(self, *, requests: int | None) -> list[RequestRecord]:
        records: list[RequestRecord] = []
        for service in self.config.services:
            total = requests or service.baseline_requests
            async with _managed_client(service) as client:
                for model in service.models:
                    lengths = [
                        length
                        for length in service.context_lengths
                        if model.max_context_tokens is None or length <= model.max_context_tokens
                    ]
                    for length in lengths:
                        prompt, prompt_count = build_prompt_for_target_tokens(length, model=model.name)
                        records.extend(
                            await _run_fixed_rate(
                                total_requests=total,
                                duration_seconds=None,
                                qps=service.baseline_qps,
                                concurrency=service.baseline_concurrency,
                                factory=lambda i, service=service, model=model, prompt=prompt, prompt_count=prompt_count: client.chat(
                                    RequestSpec(
                                        service=service,
                                        model=model.name,
                                        prompt=prompt,
                                        scenario="context",
                                        context_tokens_target=prompt_count.value,
                                        qps=service.baseline_qps,
                                        concurrency=service.baseline_concurrency,
                                    )
                                ),
                            )
                        )
        return records

    async def _run_cache(self, *, requests: int | None) -> list[RequestRecord]:
        records: list[RequestRecord] = []
        for service in self.config.services:
            warm_requests = requests or service.cache_warm_requests
            async with _managed_client(service) as client:
                for model in service.models:
                    prefix, prefix_count = build_prompt_for_target_tokens(service.cache_context_tokens, model=model.name)

                    async def cold() -> RequestRecord:
                        return await client.chat(
                            RequestSpec(
                                service=service,
                                model=model.name,
                                prompt=f"{prefix}\n\nCold question: answer with the benchmark topic.",
                                scenario="cache",
                                context_tokens_target=prefix_count.value,
                                cache_phase="cold",
                                qps=1,
                                concurrency=1,
                            )
                        )

                    records.append(await cold())
                    records.extend(
                        await _run_fixed_rate(
                            total_requests=warm_requests,
                            duration_seconds=None,
                            qps=service.baseline_qps,
                            concurrency=service.baseline_concurrency,
                            factory=lambda i, service=service, model=model, prefix=prefix, prefix_count=prefix_count: client.chat(
                                RequestSpec(
                                    service=service,
                                    model=model.name,
                                    prompt=f"{prefix}\n\nWarm question {i}: answer with the benchmark topic.",
                                    scenario="cache",
                                    context_tokens_target=prefix_count.value,
                                    cache_phase="warm",
                                    qps=service.baseline_qps,
                                    concurrency=service.baseline_concurrency,
                                )
                            ),
                        )
                    )
        return records

    async def _run_capacity(self) -> list[RequestRecord]:
        records: list[RequestRecord] = []
        for service in self.config.services:
            if not service.load_steps:
                continue
            prompt, prompt_count = build_prompt_for_target_tokens(256)
            async with _managed_client(service) as client:
                for model in service.models:
                    for step in service.load_steps:
                        if step.warmup_seconds > 0:
                            await _run_fixed_rate(
                                total_requests=None,
                                duration_seconds=step.warmup_seconds,
                                qps=step.qps,
                                concurrency=step.concurrency,
                                stop_after_consecutive_failures=service.max_consecutive_failures,
                                factory=lambda i, service=service, model=model, prompt=prompt: client.chat(
                                    RequestSpec(
                                        service=service,
                                        model=model.name,
                                        prompt=prompt,
                                        scenario="capacity",
                                        phase="warmup",
                                        context_tokens_target=prompt_count.value,
                                        qps=step.qps,
                                        concurrency=step.concurrency,
                                    )
                                ),
                            )
                        step_records = await _run_fixed_rate(
                            total_requests=None,
                            duration_seconds=step.duration_seconds,
                            qps=step.qps,
                            concurrency=step.concurrency,
                            stop_after_consecutive_failures=service.max_consecutive_failures,
                            factory=lambda i, service=service, model=model, prompt=prompt: client.chat(
                                RequestSpec(
                                    service=service,
                                    model=model.name,
                                    prompt=prompt,
                                    scenario="capacity",
                                    phase="measurement",
                                    context_tokens_target=prompt_count.value,
                                    qps=step.qps,
                                    concurrency=step.concurrency,
                                )
                            ),
                        )
                        records.extend(step_records)
                        summary = summarize_records(step_records, service.slo)
                        if summary and not summary[0].slo_pass:
                            break
        return records


async def _run_fixed_rate(
    *,
    total_requests: int | None,
    duration_seconds: int | None,
    qps: float,
    concurrency: int,
    factory: Callable[[int], Awaitable[RequestRecord]],
    stop_after_consecutive_failures: int | None = None,
) -> list[RequestRecord]:
    if total_requests is None and duration_seconds is None:
        raise ValueError("either total_requests or duration_seconds is required")
    if qps <= 0:
        raise ValueError("qps must be > 0")
    if concurrency <= 0:
        raise ValueError("concurrency must be > 0")

    semaphore = asyncio.Semaphore(concurrency)
    records: list[RequestRecord] = []
    tasks: list[asyncio.Task[None]] = []
    stop_event = asyncio.Event()
    consecutive_failures = 0
    interval = 1 / qps
    started = time.perf_counter()
    next_start = started
    index = 0

    async def launch(i: int) -> None:
        nonlocal consecutive_failures
        try:
            record = await factory(i)
            records.append(record)
            if record.success:
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                if stop_after_consecutive_failures and consecutive_failures >= stop_after_consecutive_failures:
                    stop_event.set()
        finally:
            semaphore.release()

    while True:
        if total_requests is not None and index >= total_requests:
            break
        if duration_seconds is not None and time.perf_counter() - started >= duration_seconds:
            break
        if stop_event.is_set():
            break
        await asyncio.sleep(max(0, next_start - time.perf_counter()))
        await semaphore.acquire()
        tasks.append(asyncio.create_task(launch(index)))
        index += 1
        next_start += interval

    if tasks:
        await asyncio.gather(*tasks)
    records.sort(key=lambda item: item.started_at)
    return records


class _managed_client:
    def __init__(self, service: ServiceConfig) -> None:
        self.client = OpenAICompatibleClient(service)

    async def __aenter__(self) -> OpenAICompatibleClient:
        return self.client

    async def __aexit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        await self.client.aclose()
