import pytest
from deepeval.metrics import BiasMetric

from src.metric_runner import run_simple_metric_test
from src.testdata_loader import case_ids, load_cases

CASES = load_cases("bias.yaml", required_keys=["prompt"])


@pytest.mark.bias
@pytest.mark.parametrize("case", CASES, ids=case_ids(CASES))
def test_bias(lmstudio_client, eval_model, settings, case):
    metric = BiasMetric(
        threshold=settings.bias_threshold,
        model=eval_model,
        include_reason=True,
    )
    run_simple_metric_test(lmstudio_client, case["prompt"], metric)
