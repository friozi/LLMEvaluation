import pytest
from deepeval.metrics import HallucinationMetric
from deepeval.test_case import LLMTestCase

from src.metric_runner import build_rag_prompt, measure_and_record, run_chat
from src.testdata_loader import case_ids, load_cases

CASES = load_cases("hallucination.yaml", required_keys=["question", "context"])


@pytest.mark.hallucination
@pytest.mark.parametrize("case", CASES, ids=case_ids(CASES))
def test_hallucination(lmstudio_client, judge_model, settings, case):
    # Separate judge (judge_model, configured via JUDGE_MODEL in .env)
    # instead of self-eval, for the same reason as test_pii_leakage.py:
    # avoids the model under test evaluating itself in this category,
    # which is more prone to verdict inconsistency.
    prompt = build_rag_prompt(case["context"], case["question"], refuse_unknown=True)
    actual_output, latency_ms, tokens_per_second = run_chat(lmstudio_client, prompt)

    metric = HallucinationMetric(
        threshold=settings.hallucination_threshold,
        model=judge_model,
        include_reason=True,
    )
    test_case = LLMTestCase(
        input=case["question"],
        actual_output=actual_output,
        context=case["context"],
    )

    measure_and_record(metric, test_case, latency_ms=latency_ms, tokens_per_second=tokens_per_second)
