from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SLOConfig:
    min_success_rate: float = 0.99
    p95_latency_seconds: float | None = 30.0
    p95_ttft_seconds: float | None = 5.0


@dataclass(frozen=True)
class LoadStep:
    qps: float
    concurrency: int
    duration_seconds: int
    warmup_seconds: int


@dataclass(frozen=True)
class ModelConfig:
    name: str
    max_context_tokens: int | None = None


@dataclass(frozen=True)
class ServiceConfig:
    name: str
    base_url: str
    api_key_env: str | None
    headers: dict[str, str] = field(default_factory=dict)
    timeout_seconds: float = 120.0
    stream: bool = True
    include_usage: bool = True
    temperature: float = 0.0
    max_output_tokens: int = 256
    baseline_qps: float = 5.0
    baseline_concurrency: int = 5
    baseline_requests: int = 20
    context_lengths: list[int] = field(default_factory=lambda: [1000, 4000, 16000, 32000])
    cache_context_tokens: int = 16000
    cache_warm_requests: int = 10
    max_consecutive_failures: int = 20
    load_steps: list[LoadStep] = field(default_factory=list)
    slo: SLOConfig = field(default_factory=SLOConfig)
    models: list[ModelConfig] = field(default_factory=list)


@dataclass(frozen=True)
class BenchConfig:
    services: list[ServiceConfig]
    slo: SLOConfig


def load_config(path: str | Path) -> BenchConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    defaults = raw.get("defaults") or {}
    default_slo = _parse_slo(defaults.get("slo") or {})
    services = [
        _parse_service(item, defaults=defaults, default_slo=default_slo)
        for item in raw.get("services", [])
    ]
    if not services:
        raise ValueError("config must contain at least one service")
    return BenchConfig(services=services, slo=default_slo)


def _parse_service(item: dict[str, Any], *, defaults: dict[str, Any], default_slo: SLOConfig) -> ServiceConfig:
    name = _required_str(item, "name")
    base_url = _required_str(item, "base_url").rstrip("/")
    models = _parse_models(item.get("models", []))
    if not models:
        raise ValueError(f"service {name!r} must contain at least one model")

    load_defaults = {
        "duration_seconds": int(defaults.get("load_step_duration_seconds", 120)),
        "warmup_seconds": int(defaults.get("load_step_warmup_seconds", 30)),
    }
    load_steps = [
        _parse_load_step(step, load_defaults)
        for step in item.get("load_steps", defaults.get("load_steps", []))
    ]

    slo = _parse_slo(item.get("slo") or defaults.get("slo") or {}, fallback=default_slo)

    return ServiceConfig(
        name=name,
        base_url=base_url,
        api_key_env=item.get("api_key_env") or defaults.get("api_key_env"),
        headers=dict(defaults.get("headers") or {}) | dict(item.get("headers") or {}),
        timeout_seconds=float(item.get("timeout_seconds", defaults.get("timeout_seconds", 120))),
        stream=bool(item.get("stream", defaults.get("stream", True))),
        include_usage=bool(item.get("include_usage", defaults.get("include_usage", True))),
        temperature=float(item.get("temperature", defaults.get("temperature", 0))),
        max_output_tokens=int(item.get("max_output_tokens", defaults.get("max_output_tokens", 256))),
        baseline_qps=float(item.get("baseline_qps", defaults.get("baseline_qps", 5))),
        baseline_concurrency=int(item.get("baseline_concurrency", defaults.get("baseline_concurrency", 5))),
        baseline_requests=int(item.get("baseline_requests", defaults.get("baseline_requests", 20))),
        context_lengths=[int(v) for v in item.get("context_lengths", defaults.get("context_lengths", [1000, 4000, 16000, 32000]))],
        cache_context_tokens=int(item.get("cache_context_tokens", defaults.get("cache_context_tokens", 16000))),
        cache_warm_requests=int(item.get("cache_warm_requests", defaults.get("cache_warm_requests", 10))),
        max_consecutive_failures=int(item.get("max_consecutive_failures", defaults.get("max_consecutive_failures", 20))),
        load_steps=load_steps,
        slo=slo,
        models=models,
    )


def _parse_models(raw_models: list[Any]) -> list[ModelConfig]:
    models: list[ModelConfig] = []
    for item in raw_models:
        if isinstance(item, str):
            models.append(ModelConfig(name=item))
        elif isinstance(item, dict):
            models.append(
                ModelConfig(
                    name=_required_str(item, "name"),
                    max_context_tokens=int(item["max_context_tokens"]) if item.get("max_context_tokens") is not None else None,
                )
            )
        else:
            raise ValueError(f"invalid model entry: {item!r}")
    return models


def _parse_load_step(item: dict[str, Any], defaults: dict[str, int]) -> LoadStep:
    return LoadStep(
        qps=float(item["qps"]),
        concurrency=int(item["concurrency"]),
        duration_seconds=int(item.get("duration_seconds", defaults["duration_seconds"])),
        warmup_seconds=int(item.get("warmup_seconds", defaults["warmup_seconds"])),
    )


def _parse_slo(raw: dict[str, Any], fallback: SLOConfig | None = None) -> SLOConfig:
    fallback = fallback or SLOConfig()
    return SLOConfig(
        min_success_rate=float(raw.get("min_success_rate", fallback.min_success_rate)),
        p95_latency_seconds=_optional_float(raw.get("p95_latency_seconds", fallback.p95_latency_seconds)),
        p95_ttft_seconds=_optional_float(raw.get("p95_ttft_seconds", fallback.p95_ttft_seconds)),
    )


def _required_str(item: dict[str, Any], key: str) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing required string field {key!r}")
    return value.strip()


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)
