from tokbench.tokens import build_prompt_for_target_tokens, count_text_tokens


def test_count_text_tokens_returns_positive_count() -> None:
    result = count_text_tokens("hello world")
    assert result.value > 0


def test_build_prompt_reaches_target() -> None:
    prompt, count = build_prompt_for_target_tokens(100)
    assert "Final question" in prompt
    assert count.value >= 100
