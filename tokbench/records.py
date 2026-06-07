from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class RequestRecord:
    service: str
    model: str
    scenario: str
    phase: str
    context_tokens_target: int | None
    cache_phase: str | None
    qps: float | None
    concurrency: int | None
    stream: bool
    started_at: float
    ended_at: float
    success: bool
    http_status: int | None
    error_type: str | None
    error_message: str | None
    latency_seconds: float
    ttft_seconds: float | None
    prompt_tokens: int | None
    completion_tokens: int | None
    estimated_tokens: bool
    output_tok_per_s: float | None
    content_chars: int
    reasoning_chars: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
