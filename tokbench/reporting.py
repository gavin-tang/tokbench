from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from .config import SLOConfig
from .records import RequestRecord


@dataclass(frozen=True)
class SummaryRow:
    service: str
    model: str
    scenario: str
    phase: str
    context_tokens_target: int | None
    cache_phase: str | None
    qps: float | None
    concurrency: int | None
    total: int
    successes: int
    success_rate: float
    p50_latency_seconds: float | None
    p90_latency_seconds: float | None
    p95_latency_seconds: float | None
    p99_latency_seconds: float | None
    p95_ttft_seconds: float | None
    avg_output_tok_per_s: float | None
    completed_qps: float | None
    total_completion_tokens: int
    estimated_token_records: int
    slo_pass: bool


def write_jsonl(path: str | Path, records: Iterable[RequestRecord]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=True, sort_keys=True) + "\n")


def read_jsonl(path: str | Path) -> list[RequestRecord]:
    records: list[RequestRecord] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            records.append(RequestRecord(**json.loads(line)))
    return records


def summarize_records(
    records: Iterable[RequestRecord],
    slo: SLOConfig | Mapping[str, SLOConfig] | None = None,
    default_slo: SLOConfig | None = None,
) -> list[SummaryRow]:
    default_slo = default_slo or SLOConfig()
    slo = slo or default_slo
    groups: dict[tuple[object, ...], list[RequestRecord]] = {}
    for record in records:
        key = (
            record.service,
            record.model,
            record.scenario,
            record.phase,
            record.context_tokens_target,
            record.cache_phase,
            record.qps,
            record.concurrency,
        )
        groups.setdefault(key, []).append(record)
    rows = [_summarize_group(items, _slo_for_service(items[0].service, slo, default_slo)) for items in groups.values()]
    rows.sort(key=lambda row: (row.service, row.model, row.scenario, row.context_tokens_target or 0, row.qps or 0))
    return rows


def write_summary_csv(path: str | Path, rows: Iterable[SummaryRow]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SummaryRow.__dataclass_fields__.keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def write_markdown_report(path: str | Path, rows: list[SummaryRow]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["# tokbench report", ""]
    lines.extend(_capacity_section(rows))
    lines.extend(_ranking_section(rows, "baseline", "Baseline ranking"))
    lines.extend(_ranking_section(rows, "context", "Context ranking"))
    lines.extend(_cache_section(rows))
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _summarize_group(records: list[RequestRecord], slo: SLOConfig) -> SummaryRow:
    first = records[0]
    successes = [item for item in records if item.success]
    latencies = [item.latency_seconds for item in successes]
    ttfts = [item.ttft_seconds for item in successes if item.ttft_seconds is not None]
    tok_rates = [item.output_tok_per_s for item in successes if item.output_tok_per_s is not None]
    total_completion_tokens = sum(item.completion_tokens or 0 for item in successes)
    elapsed = max((item.ended_at for item in records), default=0) - min((item.started_at for item in records), default=0)
    success_rate = len(successes) / len(records) if records else 0.0
    p95_latency = percentile(latencies, 95)
    p95_ttft = percentile(ttfts, 95)
    slo_pass = success_rate >= slo.min_success_rate
    if slo.p95_latency_seconds is not None and p95_latency is not None:
        slo_pass = slo_pass and p95_latency <= slo.p95_latency_seconds
    if slo.p95_ttft_seconds is not None and p95_ttft is not None:
        slo_pass = slo_pass and p95_ttft <= slo.p95_ttft_seconds

    return SummaryRow(
        service=first.service,
        model=first.model,
        scenario=first.scenario,
        phase=first.phase,
        context_tokens_target=first.context_tokens_target,
        cache_phase=first.cache_phase,
        qps=first.qps,
        concurrency=first.concurrency,
        total=len(records),
        successes=len(successes),
        success_rate=success_rate,
        p50_latency_seconds=percentile(latencies, 50),
        p90_latency_seconds=percentile(latencies, 90),
        p95_latency_seconds=p95_latency,
        p99_latency_seconds=percentile(latencies, 99),
        p95_ttft_seconds=p95_ttft,
        avg_output_tok_per_s=sum(tok_rates) / len(tok_rates) if tok_rates else None,
        completed_qps=len(successes) / elapsed if elapsed > 0 else None,
        total_completion_tokens=total_completion_tokens,
        estimated_token_records=sum(1 for item in records if item.estimated_tokens),
        slo_pass=slo_pass,
    )


def _slo_for_service(service: str, slo: SLOConfig | Mapping[str, SLOConfig], default_slo: SLOConfig) -> SLOConfig:
    if isinstance(slo, SLOConfig):
        return slo
    return slo.get(service, default_slo)


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    values = sorted(values)
    rank = (pct / 100) * (len(values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return values[low]
    weight = rank - low
    return values[low] * (1 - weight) + values[high] * weight


def _capacity_section(rows: list[SummaryRow]) -> list[str]:
    capacity_rows = [row for row in rows if row.scenario == "capacity" and row.phase == "measurement"]
    lines = ["## Capacity", ""]
    if not capacity_rows:
        return lines + ["No capacity rows.", ""]
    best: dict[tuple[str, str], SummaryRow] = {}
    for row in capacity_rows:
        if not row.slo_pass:
            continue
        key = (row.service, row.model)
        current = best.get(key)
        if current is None or (row.qps or 0) > (current.qps or 0):
            best[key] = row
    lines.append("| service | model | stable_qps | concurrency | success_rate | p95_latency | p95_ttft | avg_tok_s |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in sorted(best.values(), key=lambda item: (item.qps or 0, item.avg_output_tok_per_s or 0), reverse=True):
        lines.append(
            "| {service} | {model} | {qps} | {concurrency} | {success_rate:.3f} | {latency} | {ttft} | {tok_s} |".format(
                service=row.service,
                model=row.model,
                qps=_fmt(row.qps),
                concurrency=row.concurrency,
                success_rate=row.success_rate,
                latency=_fmt(row.p95_latency_seconds),
                ttft=_fmt(row.p95_ttft_seconds),
                tok_s=_fmt(row.avg_output_tok_per_s),
            )
        )
    if not best:
        lines.append("| n/a | n/a | 0 | 0 | 0 | n/a | n/a | n/a |")
    return lines + [""]


def _ranking_section(rows: list[SummaryRow], scenario: str, title: str) -> list[str]:
    scenario_rows = [row for row in rows if row.scenario == scenario and row.phase == "measurement"]
    lines = [f"## {title}", ""]
    if not scenario_rows:
        return lines + [f"No {scenario} rows.", ""]
    scenario_rows.sort(key=lambda item: (item.success_rate, item.avg_output_tok_per_s or 0, -(item.p95_latency_seconds or 0)), reverse=True)
    lines.append("| service | model | context | success_rate | p95_latency | p95_ttft | avg_tok_s |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for row in scenario_rows:
        lines.append(
            "| {service} | {model} | {context} | {success_rate:.3f} | {latency} | {ttft} | {tok_s} |".format(
                service=row.service,
                model=row.model,
                context=row.context_tokens_target or "",
                success_rate=row.success_rate,
                latency=_fmt(row.p95_latency_seconds),
                ttft=_fmt(row.p95_ttft_seconds),
                tok_s=_fmt(row.avg_output_tok_per_s),
            )
        )
    return lines + [""]


def _cache_section(rows: list[SummaryRow]) -> list[str]:
    cache_rows = [row for row in rows if row.scenario == "cache" and row.phase == "measurement"]
    lines = ["## Prefix cache", ""]
    if not cache_rows:
        return lines + ["No cache rows.", ""]
    lines.append("| service | model | phase | context | success_rate | p95_latency | p95_ttft | avg_tok_s |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for row in sorted(cache_rows, key=lambda item: (item.service, item.model, item.cache_phase or "")):
        lines.append(
            "| {service} | {model} | {phase} | {context} | {success_rate:.3f} | {latency} | {ttft} | {tok_s} |".format(
                service=row.service,
                model=row.model,
                phase=row.cache_phase or "",
                context=row.context_tokens_target or "",
                success_rate=row.success_rate,
                latency=_fmt(row.p95_latency_seconds),
                ttft=_fmt(row.p95_ttft_seconds),
                tok_s=_fmt(row.avg_output_tok_per_s),
            )
        )
    return lines + [""]


def _fmt(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    return f"{value:.3f}"
