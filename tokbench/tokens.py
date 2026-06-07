from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TokenCount:
    value: int
    estimated: bool


def count_text_tokens(text: str, model: str | None = None) -> TokenCount:
    try:
        import tiktoken  # type: ignore

        try:
            encoding = tiktoken.encoding_for_model(model or "")
        except Exception:
            encoding = tiktoken.get_encoding("cl100k_base")
        return TokenCount(value=len(encoding.encode(text)), estimated=False)
    except Exception:
        return TokenCount(value=_estimate_tokens(text), estimated=True)


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    return max(1, round(ascii_chars / 4 + non_ascii_chars))


def build_prompt_for_target_tokens(target_tokens: int, model: str | None = None) -> tuple[str, TokenCount]:
    block = (
        "Benchmark context block. The system should retain the facts, compare "
        "numbers, and answer the final question briefly. "
    )
    parts: list[str] = []
    count = TokenCount(0, True)
    while count.value < target_tokens:
        parts.append(f"{len(parts) + 1}. {block}")
        count = count_text_tokens("".join(parts), model=model)
    prompt = (
        "".join(parts)
        + "\n\nFinal question: summarize the recurring instruction in one short paragraph."
    )
    final_count = count_text_tokens(prompt, model=model)
    return prompt, final_count
