import pytest

from src.metric_runner import record_latency_only, run_chat

PROMPTS = [
    "Answer with just 'ok'.",
    "What is the capital of Brazil?",
]


@pytest.mark.latency
@pytest.mark.parametrize("prompt", PROMPTS)
def test_response_latency(lmstudio_client, settings, prompt):
    actual_output, latency_ms, tokens_per_second = run_chat(lmstudio_client, prompt)
    record_latency_only(
        input=prompt,
        actual_output=actual_output,
        latency_ms=latency_ms,
        tokens_per_second=tokens_per_second,
    )

    assert latency_ms / 1000 <= settings.max_latency_seconds, (
        f"Response took {latency_ms / 1000:.2f}s, configured limit is "
        f"{settings.max_latency_seconds}s (tokens/s: "
        f"{tokens_per_second if tokens_per_second is not None else 'N/A'})"
    )
