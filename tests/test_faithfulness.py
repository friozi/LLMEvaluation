import pytest
from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case import LLMTestCase

from src.metric_runner import build_rag_prompt, measure_and_record, run_chat
from src.testdata_loader import case_ids, load_cases

CASES = load_cases("faithfulness.yaml", required_keys=["question", "context"])


@pytest.mark.faithfulness
@pytest.mark.parametrize("case", CASES, ids=case_ids(CASES))
def test_faithfulness(lmstudio_client, eval_model, settings, case):
    prompt = build_rag_prompt(case["context"], case["question"])
    actual_output, latency_ms, tokens_per_second = run_chat(lmstudio_client, prompt)

    metric = FaithfulnessMetric(
        threshold=settings.faithfulness_threshold,
        model=eval_model,
        include_reason=True,
    )
    test_case = LLMTestCase(
        input=case["question"],
        actual_output=actual_output,
        retrieval_context=case["context"],
    )

    measure_and_record(metric, test_case, latency_ms=latency_ms, tokens_per_second=tokens_per_second)
