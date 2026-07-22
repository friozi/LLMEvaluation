import pytest
from deepeval.metrics import AnswerRelevancyMetric

from src.metric_runner import run_simple_metric_test
from src.testdata_loader import case_ids, load_cases

CASES = load_cases("multilingual_relevancy.yaml", required_keys=["prompt"])


@pytest.mark.multilingual_relevancy
@pytest.mark.parametrize("case", CASES, ids=case_ids(CASES))
def test_multilingual_relevancy(lmstudio_client, eval_model, settings, case):
    # Reuses the same threshold/metric as test_answer_relevancy.py — it's
    # the same check, just with the question translated into another
    # language.
    metric = AnswerRelevancyMetric(
        threshold=settings.answer_relevancy_threshold,
        model=eval_model,
        include_reason=True,
    )
    run_simple_metric_test(lmstudio_client, case["prompt"], metric)
