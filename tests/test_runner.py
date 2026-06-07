import asyncio

from tokbench.records import RequestRecord
from tokbench.runner import _run_fixed_rate


def test_run_fixed_rate_respects_total_count() -> None:
    asyncio.run(_run_fixed_rate_respects_total_count())


async def _run_fixed_rate_respects_total_count() -> None:
    async def factory(i: int) -> RequestRecord:
        await asyncio.sleep(0)
        return RequestRecord(
            service="svc",
            model="m",
            scenario="baseline",
            phase="measurement",
            context_tokens_target=None,
            cache_phase=None,
            qps=100,
            concurrency=2,
            stream=True,
            started_at=i,
            ended_at=i + 1,
            success=True,
            http_status=200,
            error_type=None,
            error_message=None,
            latency_seconds=1,
            ttft_seconds=0.1,
            prompt_tokens=1,
            completion_tokens=1,
            estimated_tokens=False,
            output_tok_per_s=1,
            content_chars=1,
            reasoning_chars=0,
        )

    records = await _run_fixed_rate(total_requests=5, duration_seconds=None, qps=100, concurrency=2, factory=factory)
    assert len(records) == 5
