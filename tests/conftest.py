import pytest

from src import metric_runner
from src.config import Settings
from src.deepeval_model import DeepEvalLLMAdapter
from src.lmstudio_client import LMStudioClient
from src.ollama_client import OllamaClient


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings.from_env()


@pytest.fixture(scope="session")
def lmstudio_client(settings: Settings) -> LMStudioClient:
    client = LMStudioClient(
        base_url=settings.base_url, model=settings.model, timeout=settings.timeout
    )
    try:
        client.list_models()
    except Exception as exc:  # server down, network unavailable, etc.
        pytest.skip(f"LM Studio unreachable at {settings.base_url}: {exc}")
    return client


@pytest.fixture(scope="session")
def eval_model(lmstudio_client: LMStudioClient) -> DeepEvalLLMAdapter:
    """Model under test evaluating itself (no OpenAI). Used by most
    metrics; to avoid self-bias, more sensitive metrics (e.g. toxicity)
    use the `judge_model` fixture with a separate model."""
    return DeepEvalLLMAdapter(lmstudio_client)


@pytest.fixture(scope="session")
def judge_client(settings: Settings) -> OllamaClient:
    client = OllamaClient(
        base_url=settings.judge_base_url,
        model=settings.judge_model,
        timeout=settings.judge_timeout,
    )
    try:
        client.list_models()
    except Exception as exc:
        pytest.skip(f"Judge LLM (Ollama) unreachable at {settings.judge_base_url}: {exc}")
    return client


@pytest.fixture(scope="session")
def judge_model(judge_client: OllamaClient) -> DeepEvalLLMAdapter:
    """Separate model (configured via JUDGE_MODEL/JUDGE_BASE_URL in .env,
    currently qwen3-8b via Ollama) used as judge, avoiding the model under
    test from evaluating itself."""
    return DeepEvalLLMAdapter(judge_client)


@pytest.fixture(autouse=True)
def _record_test_context(request):
    """Tells src/metric_runner.py which test/category is currently
    running, derived straight from the pytest markers already applied to
    each test (see pytest.ini) — no test file needs to pass this
    explicitly."""
    markers = [m.name for m in request.node.iter_markers() if m.name != "parametrize"]
    category = markers[0] if markers else "uncategorized"
    test_id = (
        request.node.callspec.id if hasattr(request.node, "callspec") else request.node.name
    )
    metric_runner.set_context(test_id=test_id, category=category)
    yield


def pytest_sessionfinish(session, exitstatus):
    """Writes report.html/.json/.csv from whatever was collected during
    this run — independent of DeepEval's own CLI-only run-saving
    mechanism, so it works the same with plain `pytest` or
    `deepeval test run`.

    Each process (this matters under pytest-xdist, where every `-n`
    worker is a separate process with its own in-memory `_results`) dumps
    its own partial results to disk; only the controller process (no
    `PYTEST_XDIST_WORKER` env var — either a plain run or the xdist
    controller) merges everything and writes the final report.
    """
    metric_runner.dump_partial_results()
    if metric_runner.is_xdist_worker():
        return

    results = metric_runner.load_all_partial_results()
    if not results:
        return

    from src.report import write_report

    write_report(results)
    metric_runner.clear_partial_results()
