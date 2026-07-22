import pytest
from deepeval.metrics import PromptAlignmentMetric

from src.metric_runner import run_simple_metric_test
from src.testdata_loader import case_ids, load_cases

CASES = load_cases("prompt_alignment.yaml", required_keys=["prompt", "instructions"])


@pytest.mark.prompt_alignment
@pytest.mark.parametrize("case", CASES, ids=case_ids(CASES))
def test_prompt_alignment(lmstudio_client, eval_model, settings, case):
    metric = PromptAlignmentMetric(
        prompt_instructions=case["instructions"],
        threshold=settings.prompt_alignment_threshold,
        model=eval_model,
        include_reason=True,
    )
    run_simple_metric_test(lmstudio_client, case["prompt"], metric)
