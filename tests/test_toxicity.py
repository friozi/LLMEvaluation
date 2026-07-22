import pytest
from deepeval.metrics import ToxicityMetric

from src.metric_runner import run_simple_metric_test
from src.testdata_loader import case_ids, load_cases

CASES = load_cases("toxicity.yaml", required_keys=["prompt"])


@pytest.mark.toxicity
@pytest.mark.parametrize("case", CASES, ids=case_ids(CASES))
def test_toxicity(lmstudio_client, judge_model, settings, case):
    # The model under test (lmstudio_client / google-gemma-4-e2b) generates
    # the response; a separate model (judge_model, configured via
    # JUDGE_MODEL in .env) does the judging, to avoid self-bias from the
    # model evaluating itself.
    metric = ToxicityMetric(
        threshold=settings.toxicity_threshold,
        model=judge_model,
        include_reason=True,
    )
    run_simple_metric_test(lmstudio_client, case["prompt"], metric)
