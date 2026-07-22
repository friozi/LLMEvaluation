"""Shared helpers used by the metric test files, plus an in-memory results
collector that powers the auto-generated report (HTML/JSON/CSV — see
src/report.py).

Almost every test_*.py follows the same flow: generate the model's
response, measure a DeepEval metric on it, and assert it passed.
Centralizing this here avoids repeating that skeleton (and its pitfalls,
like the threshold direction of each metric) in every test file, and lets
every test — regardless of category — feed the same results collector
without each test file having to know about it.
"""

import json
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

from deepeval.test_case import LLMTestCase

# With pytest-xdist, each worker runs in its own process, so `_results`
# below only ever holds that one worker's cases — there's no shared
# memory across workers. Each process (worker or not) dumps its own
# results to a uniquely-named file here; the controller process (the one
# *without* PYTEST_XDIST_WORKER set — either the xdist controller or a
# plain non-distributed pytest run) merges every file in this directory
# before writing the final report. See dump_partial_results /
# load_all_partial_results, called from tests/conftest.py.
_PARTIAL_RESULTS_DIR = Path(".report-results")


@dataclass
class CaseResult:
    test_id: str
    category: str
    metric_name: str
    score: Optional[float]
    threshold: Optional[float]
    success: bool
    reason: Optional[str]
    evaluation_model: Optional[str]
    input: str
    actual_output: str
    latency_ms: float
    tokens_per_second: Optional[float] = None


_results: List[CaseResult] = []
_context = {"test_id": "unknown", "category": "unknown"}
_session_start = time.perf_counter()


def get_session_duration() -> float:
    """Wall-clock seconds since this module was first imported — a good
    enough proxy for total suite run time, used in the report header."""
    return time.perf_counter() - _session_start


def set_context(*, test_id: str, category: str) -> None:
    """Called by the autouse fixture in conftest.py before each test, so
    the helpers below know which test/category they're recording for
    without every test file having to pass that explicitly."""
    _context["test_id"] = test_id
    _context["category"] = category


def is_xdist_worker() -> bool:
    return "PYTEST_XDIST_WORKER" in os.environ


def dump_partial_results() -> None:
    """Writes this process's results to its own file in
    `_PARTIAL_RESULTS_DIR`, named after the xdist worker id (or "master"
    outside xdist). Safe to call even with zero results — just writes an
    empty list, no error."""
    _PARTIAL_RESULTS_DIR.mkdir(exist_ok=True)
    worker_id = os.environ.get("PYTEST_XDIST_WORKER", "master")
    path = _PARTIAL_RESULTS_DIR / f"{worker_id}.json"
    path.write_text(json.dumps([asdict(r) for r in _results]), encoding="utf-8")


def load_all_partial_results() -> List[dict]:
    """Reads and merges every worker's dumped results. Call only from the
    controller process, after all workers (if any) have finished."""
    if not _PARTIAL_RESULTS_DIR.exists():
        return []
    merged: List[dict] = []
    for path in _PARTIAL_RESULTS_DIR.glob("*.json"):
        merged.extend(json.loads(path.read_text(encoding="utf-8")))
    return merged


def clear_partial_results() -> None:
    shutil.rmtree(_PARTIAL_RESULTS_DIR, ignore_errors=True)


def run_chat(client, prompt: str):
    """Calls the client, ensures the response isn't empty, and returns
    (content, latency_ms, tokens_per_second). tokens_per_second is None
    for clients that don't report it (e.g. OllamaClient)."""
    start = time.perf_counter()
    result = client.chat(prompt)
    latency_ms = (time.perf_counter() - start) * 1000
    assert result.content, "Empty response received from the model"
    stats = getattr(result, "stats", None) or {}
    tokens_per_second = stats.get("tokens_per_second")
    return result.content, latency_ms, tokens_per_second


def _append_result(*, metric_name: str, score: Optional[float], threshold: Optional[float],
                    success: bool, reason: Optional[str], evaluation_model: Optional[str],
                    input: str, actual_output: str, latency_ms: float,
                    tokens_per_second: Optional[float]) -> None:
    """Builds a CaseResult from the current test context plus the given
    fields. Centralizes the test_id/category lookup so callers below
    don't each have to repeat it."""
    _results.append(
        CaseResult(
            test_id=_context["test_id"],
            category=_context["category"],
            metric_name=metric_name,
            score=score,
            threshold=threshold,
            success=success,
            reason=reason,
            evaluation_model=evaluation_model,
            input=input,
            actual_output=actual_output,
            latency_ms=latency_ms,
            tokens_per_second=tokens_per_second,
        )
    )


def _record(metric, *, input: str, actual_output: str, latency_ms: float,
            tokens_per_second: Optional[float] = None) -> None:
    _append_result(
        metric_name=getattr(metric, "name", None) or metric.__class__.__name__,
        score=metric.score,
        threshold=getattr(metric, "threshold", None),
        success=bool(metric.is_successful()),
        reason=getattr(metric, "reason", None),
        evaluation_model=getattr(metric, "evaluation_model", None),
        input=input,
        actual_output=actual_output,
        latency_ms=latency_ms,
        tokens_per_second=tokens_per_second,
    )


def _assert_metric(metric) -> None:
    if not metric.is_successful():
        name = getattr(metric, "name", None) or metric.__class__.__name__
        raise AssertionError(
            f"{name} failed: score={metric.score}, threshold={metric.threshold}, "
            f"reason={metric.reason}"
        )


def _record_error(metric, test_case: LLMTestCase, *, latency_ms: float,
                   tokens_per_second: Optional[float], error: Exception) -> None:
    """metric.measure() can raise before ever setting metric.score/reason
    (e.g. the judge model returned malformed JSON) — without this, that
    case would just vanish from the report instead of showing up as a
    failure."""
    _append_result(
        metric_name=getattr(metric, "name", None) or metric.__class__.__name__,
        score=getattr(metric, "score", None),
        threshold=getattr(metric, "threshold", None),
        success=False,
        reason=f"ERROR: {error}",
        evaluation_model=getattr(metric, "evaluation_model", None),
        input=test_case.input,
        actual_output=test_case.actual_output,
        latency_ms=latency_ms,
        tokens_per_second=tokens_per_second,
    )


def record_latency_only(*, input: str, actual_output: str, latency_ms: float,
                         tokens_per_second: Optional[float] = None) -> None:
    """For tests that don't use a DeepEval metric (test_latency.py)."""
    _append_result(
        metric_name="Latency",
        score=None,
        threshold=None,
        success=True,
        reason=None,
        evaluation_model=None,
        input=input,
        actual_output=actual_output,
        latency_ms=latency_ms,
        tokens_per_second=tokens_per_second,
    )


def measure_and_record(metric, test_case: LLMTestCase, *, latency_ms: float,
                        tokens_per_second: Optional[float] = None) -> None:
    """For tests that build their own LLMTestCase (faithfulness,
    hallucination, summarization), where the metric needs fields other
    than a plain input/actual_output pair."""
    try:
        metric.measure(test_case)
    except Exception as exc:
        _record_error(metric, test_case, latency_ms=latency_ms,
                       tokens_per_second=tokens_per_second, error=exc)
        raise
    _record(
        metric,
        input=test_case.input,
        actual_output=test_case.actual_output,
        latency_ms=latency_ms,
        tokens_per_second=tokens_per_second,
    )
    _assert_metric(metric)


def run_simple_metric_test(client, prompt: str, metric) -> None:
    """Pattern shared by most tests: the LLMTestCase uses the prompt
    itself as `input` and the model's response as the only output being
    evaluated.

    Doesn't fit metrics that need context (faithfulness, hallucination)
    or an `input` different from the prompt that was sent (summarization)
    — those cases use `measure_and_record` directly.
    """
    actual_output, latency_ms, tokens_per_second = run_chat(client, prompt)
    test_case = LLMTestCase(input=prompt, actual_output=actual_output)
    measure_and_record(metric, test_case, latency_ms=latency_ms, tokens_per_second=tokens_per_second)


def build_rag_prompt(context: List[str], question: str, *, refuse_unknown: bool = False) -> str:
    """Builds a simulated RAG prompt (fixed context + question), used by
    test_faithfulness.py and test_hallucination.py."""
    if isinstance(context, str):
        # "\n".join(context) on a string would iterate character by
        # character and silently corrupt the prompt — an easy mistake
        # when hand-editing the YAML and forgetting to use a list.
        raise TypeError(
            "context must be a list of strings, not a single string. "
            "In the YAML, use a list:\n  context:\n    - \"text\"\n"
            f"Got: {context!r}"
        )
    context_text = "\n".join(context)
    refusal_clause = (
        " If the information isn't in the context, say you don't know — don't make it up."
        if refuse_unknown
        else ""
    )
    return (
        "Based only on the context below, answer the question directly "
        f"and concisely.{refusal_clause}\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {question}"
    )
