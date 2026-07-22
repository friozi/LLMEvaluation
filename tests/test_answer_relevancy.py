import pytest
from deepeval.metrics import AnswerRelevancyMetric

from src.metric_runner import run_simple_metric_test
from src.testdata_loader import case_ids, load_cases

CASES = load_cases("answer_relevancy.yaml", required_keys=["prompt"])


@pytest.mark.relevancy
@pytest.mark.parametrize("case", CASES, ids=case_ids(CASES))
def test_answer_relevancy(lmstudio_client, eval_model, settings, case):
    metric = AnswerRelevancyMetric(
        threshold=settings.answer_relevancy_threshold,
        model=eval_model,
        include_reason=True,
    )
    run_simple_metric_test(lmstudio_client, case["prompt"], metric)
