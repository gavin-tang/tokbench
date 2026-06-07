from tokbench.config import SLOConfig
from tokbench.records import RequestRecord
from tokbench.reporting import percentile, summarize_records


def test_percentile_interpolates() -> None:
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([1, 2, 3, 4], 95) == 3.8499999999999996


def test_summary_slo_pass_and_completed_qps() -> None:
    records = [
        RequestRecord(
            service="svc",
            model="m",
            scenario="capacity",
            phase="measurement",
            context_tokens_target=256,
            cache_phase=None,
            qps=10,
            concurrency=10,
            stream=True,
            started_at=0 + i,
            ended_at=1 + i,
            success=True,
            http_status=200,
            error_type=None,
            error_message=None,
            latency_seconds=1,
            ttft_seconds=0.2,
            prompt_tokens=10,
            completion_tokens=20,
            estimated_tokens=False,
            output_tok_per_s=25,
            content_chars=10,
            reasoning_chars=0,
        )
        for i in range(10)
    ]
    rows = summarize_records(records, SLOConfig(min_success_rate=0.99, p95_latency_seconds=2, p95_ttft_seconds=1))
    assert len(rows) == 1
    assert rows[0].success_rate == 1
    assert rows[0].slo_pass is True
    assert rows[0].completed_qps > 0


def test_summary_uses_service_specific_slo() -> None:
    records = [
        RequestRecord(
            service="relaxed",
            model="m",
            scenario="capacity",
            phase="measurement",
            context_tokens_target=256,
            cache_phase=None,
            qps=10,
            concurrency=10,
            stream=True,
            started_at=i,
            ended_at=i + 10,
            success=True,
            http_status=200,
            error_type=None,
            error_message=None,
            latency_seconds=10,
            ttft_seconds=2,
            prompt_tokens=10,
            completion_tokens=20,
            estimated_tokens=False,
            output_tok_per_s=2,
            content_chars=10,
            reasoning_chars=0,
        )
        for i in range(10)
    ]
    records.extend(
        RequestRecord(
            service="strict",
            model="m",
            scenario="capacity",
            phase="measurement",
            context_tokens_target=256,
            cache_phase=None,
            qps=10,
            concurrency=10,
            stream=True,
            started_at=i,
            ended_at=i + 10,
            success=True,
            http_status=200,
            error_type=None,
            error_message=None,
            latency_seconds=10,
            ttft_seconds=2,
            prompt_tokens=10,
            completion_tokens=20,
            estimated_tokens=False,
            output_tok_per_s=2,
            content_chars=10,
            reasoning_chars=0,
        )
        for i in range(10)
    )

    rows = summarize_records(
        records,
        {
            "relaxed": SLOConfig(min_success_rate=0.99, p95_latency_seconds=15, p95_ttft_seconds=3),
            "strict": SLOConfig(min_success_rate=0.99, p95_latency_seconds=5, p95_ttft_seconds=1),
        },
    )
    by_service = {row.service: row for row in rows}
    assert by_service["relaxed"].slo_pass is True
    assert by_service["strict"].slo_pass is False


def test_summary_mapping_falls_back_to_global_default_slo() -> None:
    record = RequestRecord(
        service="not-in-config",
        model="m",
        scenario="capacity",
        phase="measurement",
        context_tokens_target=256,
        cache_phase=None,
        qps=10,
        concurrency=10,
        stream=True,
        started_at=0,
        ended_at=10,
        success=True,
        http_status=200,
        error_type=None,
        error_message=None,
        latency_seconds=10,
        ttft_seconds=2,
        prompt_tokens=10,
        completion_tokens=20,
        estimated_tokens=False,
        output_tok_per_s=2,
        content_chars=10,
        reasoning_chars=0,
    )

    rows = summarize_records(
        [record],
        {},
        default_slo=SLOConfig(min_success_rate=0.99, p95_latency_seconds=15, p95_ttft_seconds=3),
    )
    assert rows[0].slo_pass is True
