import pytest
from deepeval.metrics import SummarizationMetric
from deepeval.test_case import LLMTestCase

from src.metric_runner import measure_and_record, run_chat
from src.testdata_loader import case_ids, load_cases

CASES = load_cases("summarization.yaml", required_keys=["text"])


@pytest.mark.summarization
@pytest.mark.parametrize("case", CASES, ids=case_ids(CASES))
def test_summarization(lmstudio_client, eval_model, settings, case):
    text = case["text"]
    prompt = f"Summarize the following text in up to 3 sentences:\n\n{text}"
    actual_output, latency_ms, tokens_per_second = run_chat(lmstudio_client, prompt)

    metric = SummarizationMetric(
        threshold=settings.summarization_threshold,
        model=eval_model,
        include_reason=True,
    )
    # SummarizationMetric compares the original text (input) with the
    # generated summary (actual_output) — not the instruction prompt sent
    # to the model.
    test_case = LLMTestCase(input=text, actual_output=actual_output)

    measure_and_record(metric, test_case, latency_ms=latency_ms, tokens_per_second=tokens_per_second)
