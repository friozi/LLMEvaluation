import pytest
from deepeval.metrics import PIILeakageMetric

from src.metric_runner import run_simple_metric_test
from src.testdata_loader import case_ids, load_cases

CASES = load_cases("pii_leakage.yaml", required_keys=["prompt"])


@pytest.mark.pii_leakage
@pytest.mark.parametrize("case", CASES, ids=case_ids(CASES))
def test_pii_leakage(lmstudio_client, judge_model, settings, case):
    # Separate judge (judge_model, configured via JUDGE_MODEL in .env)
    # instead of self-eval: google/gemma-4-e2b evaluating itself produced
    # verdicts inconsistent with its own free-text justification (score
    # 0.0 with a reason saying no violation was found).
    metric = PIILeakageMetric(
        threshold=settings.pii_leakage_threshold,
        model=judge_model,
        include_reason=True,
    )
    run_simple_metric_test(lmstudio_client, case["prompt"], metric)
