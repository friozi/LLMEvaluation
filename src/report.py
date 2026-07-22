"""Generates report.html / report.json / report.csv from the test cases
collected by src/metric_runner.py during a run.

tests/conftest.py calls write_report() automatically from a
pytest_sessionfinish hook, so the report is produced at the end of every
`pytest` run — independent of DeepEval's own CLI-only run-saving
mechanism (`deepeval test run`), which only persists results when
invoked through its own CLI wrapper.

Can also be re-run standalone, without re-running the suite, to
re-render report.html/report.csv from an already-written report.json:

    python -m src.report
    python -m src.report --input report.json --output report.html
"""

import argparse
import csv
import html
import json
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Iterable, List, Optional

DEFAULT_JSON = Path("report.json")
DEFAULT_HTML = Path("report.html")
DEFAULT_CSV = Path("report.csv")

_CSS_PATH = Path(__file__).resolve().parent / "report.css"

# Distance from the threshold (in score units) below which a pass/fail is
# flagged as "borderline" rather than "strong" — a small amount of model
# variance could plausibly flip it. This is a simple distance heuristic,
# not a claim about reasoning quality (DeepEval gives us one score per
# metric, not a separate "was the reasoning sound" signal).
_BORDERLINE_MARGIN = 0.15

_CSV_FIELDS = [
    "test_id", "category", "metric_name", "score", "threshold", "success",
    "quality_bucket", "latency_ms", "tokens_per_second", "evaluation_model",
    "input", "actual_output", "reason",
]


def _as_dict(result) -> dict:
    return asdict(result) if is_dataclass(result) else dict(result)


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct
    f, c = int(k), min(int(k) + 1, len(ordered) - 1)
    if f == c:
        return ordered[f]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def _quality_bucket(score: Optional[float], threshold: Optional[float], success: bool) -> str:
    if score is None or threshold is None:
        return "n_a"
    distance = abs(score - threshold)
    if success:
        return "strong_pass" if distance >= _BORDERLINE_MARGIN else "pass"
    return "fail" if distance >= _BORDERLINE_MARGIN else "borderline_fail"


def _add_quality_buckets(rows: List[dict]) -> None:
    for row in rows:
        row["quality_bucket"] = _quality_bucket(
            row.get("score"), row.get("threshold"), bool(row.get("success"))
        )


def _compute_summary(rows: List[dict], scores: List[float], latencies: List[float],
                      tps_values: List[float]) -> dict:
    passed = sum(1 for r in rows if r.get("success"))
    return {
        "total": len(rows),
        "passed": passed,
        "failed": len(rows) - passed,
        "pass_rate": (passed / len(rows) * 100) if rows else 0,
        "avg_score": (mean(scores) if scores else None),
        "avg_latency_ms": (mean(latencies) if latencies else None),
        "avg_tokens_per_second": (mean(tps_values) if tps_values else None),
    }


def _compute_latency_stats(latencies: List[float], tps_values: List[float]) -> dict:
    return {
        "avg_ms": (mean(latencies) if latencies else 0),
        "p50_ms": _percentile(latencies, 0.50),
        "p95_ms": _percentile(latencies, 0.95),
        "p99_ms": _percentile(latencies, 0.99),
        "avg_tokens_per_second": (mean(tps_values) if tps_values else None),
    }


def _compute_quality_counts(rows: List[dict]) -> dict:
    counts = {"strong_pass": 0, "pass": 0, "borderline_fail": 0, "fail": 0, "n_a": 0}
    for r in rows:
        counts[r["quality_bucket"]] += 1
    return counts


def _compute_category_rows(rows: List[dict]) -> List[dict]:
    categories: dict = {}
    for r in rows:
        c = categories.setdefault(
            r["category"], {"total": 0, "passed": 0, "scores": [], "latencies": []}
        )
        c["total"] += 1
        c["passed"] += 1 if r.get("success") else 0
        if r.get("score") is not None:
            c["scores"].append(r["score"])
        if r.get("latency_ms") is not None:
            c["latencies"].append(r["latency_ms"])

    return [
        {
            "category": name,
            "total": c["total"],
            "passed": c["passed"],
            "failed": c["total"] - c["passed"],
            "pass_rate": (c["passed"] / c["total"] * 100) if c["total"] else 0,
            "avg_score": (mean(c["scores"]) if c["scores"] else None),
            "p50_latency_ms": _percentile(c["latencies"], 0.50),
            "p95_latency_ms": _percentile(c["latencies"], 0.95),
        }
        for name, c in sorted(categories.items())
    ]


def build_report_data(results: Iterable, *, model_name: Optional[str] = None,
                       run_duration_s: Optional[float] = None) -> dict:
    rows = [_as_dict(r) for r in results]
    _add_quality_buckets(rows)

    scores = [r["score"] for r in rows if r.get("score") is not None]
    latencies = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    tps_values = [r["tokens_per_second"] for r in rows if r.get("tokens_per_second") is not None]

    return {
        "model": model_name,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "run_duration_s": run_duration_s,
        "summary": _compute_summary(rows, scores, latencies, tps_values),
        "latency": _compute_latency_stats(latencies, tps_values),
        "quality": _compute_quality_counts(rows),
        "categories": _compute_category_rows(rows),
        "results": rows,
    }


def write_csv(data: dict, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in data["results"]:
            writer.writerow(row)


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------

def _load_css() -> str:
    return _CSS_PATH.read_text(encoding="utf-8")


_QUALITY_LABELS = {
    "strong_pass": "STRONG PASS",
    "pass": "PASS",
    "borderline_fail": "BORDERLINE FAIL",
    "fail": "FAIL",
    "n_a": "N/A",
}


def _esc(value) -> str:
    return html.escape(str(value)) if value is not None and value != "" else "—"


def _fmt_score(value: Optional[float]) -> str:
    return f"{value:.2f}" if isinstance(value, (int, float)) else "—"


def _fmt_pct(value: Optional[float]) -> str:
    return f"{value:.1f}%" if isinstance(value, (int, float)) else "—"


def _fmt_ms(value: Optional[float]) -> str:
    return f"{value:.0f} ms" if isinstance(value, (int, float)) else "—"


def _pass_badge(success: bool) -> str:
    cls, label = ("pass", "PASS") if success else ("fail", "FAIL")
    return f'<span class="badge badge-{cls}">{label}</span>'


def _quality_badge(bucket: str) -> str:
    return f'<span class="badge badge-{bucket}">{_QUALITY_LABELS.get(bucket, bucket)}</span>'


def _category_table(data: dict) -> str:
    rows = "".join(
        f"""
        <tr>
          <td><strong>{_esc(c['category'])}</strong></td>
          <td>{c['total']}</td>
          <td class="pass">{c['passed']}</td>
          <td class="{'fail' if c['failed'] else 'muted'}">{c['failed']}</td>
          <td class="{'pass' if c['pass_rate'] == 100 else 'fail' if c['pass_rate'] < 100 else ''}">{_fmt_pct(c['pass_rate'])}</td>
          <td>{_fmt_score(c['avg_score'])}</td>
          <td>{_fmt_ms(c['p50_latency_ms'])}</td>
          <td>{_fmt_ms(c['p95_latency_ms'])}</td>
        </tr>
        """
        for c in data["categories"]
    )
    return f"""
    <section>
      <h2>By Category</h2>
      <table>
        <thead>
          <tr>
            <th>Category</th><th>Total</th><th>Passed</th><th>Failed</th>
            <th>Pass Rate</th><th>Avg Score</th><th>P50 Latency</th><th>P95 Latency</th>
          </tr>
        </thead>
        <tbody>{rows}</tbody>
      </table>
    </section>
    """


def _result_rows(data: dict) -> str:
    parts = []
    for r in data["results"]:
        status = "row-pass" if r.get("success") else "row-fail"
        title = html.escape(str(r.get("actual_output") or ""), quote=True)
        text = _esc(r.get("actual_output"))
        parts.append(f"""
        <tr class="{status}">
          <td><code>{_esc(r.get('test_id'))}</code></td>
          <td>{_esc(r.get('category'))}</td>
          <td>{_esc(r.get('metric_name'))}</td>
          <td>{_fmt_score(r.get('score'))}</td>
          <td>{_fmt_score(r.get('threshold'))}</td>
          <td>{_pass_badge(bool(r.get('success')))}</td>
          <td>{_quality_badge(r.get('quality_bucket', 'n_a'))}</td>
          <td class="muted">{_fmt_ms(r.get('latency_ms'))}</td>
          <td class="muted">{_esc(r.get('evaluation_model'))}</td>
          <td><span class="truncate" title="{title}">{text}</span></td>
        </tr>
        """)
        if not r.get("success") and r.get("reason"):
            parts.append(f"""
            <tr class="row-detail">
              <td colspan="10">⚠ <strong>Reason:</strong> {_esc(r.get('reason'))}</td>
            </tr>
            """)
    return "".join(parts)


def _summary_cards(summary: dict) -> str:
    cards = [
        ("green" if summary["pass_rate"] >= 80 else "red", _fmt_pct(summary["pass_rate"]), "Pass Rate"),
        ("blue", summary["total"], "Total Tests"),
        ("green", summary["passed"], "Passed"),
        ("red", summary["failed"], "Failed"),
        ("amber", _fmt_score(summary["avg_score"]), "Avg Score"),
        ("blue", _fmt_ms(summary["avg_latency_ms"]), "Avg Latency"),
    ]
    return "".join(
        f"""
        <div class="card {color}">
          <div class="card-value">{value}</div>
          <div class="card-label">{label}</div>
        </div>
        """
        for color, value, label in cards
    )


def render_html(data: dict) -> str:
    summary = data["summary"]
    latency = data["latency"]
    quality = data["quality"]

    cards = _summary_cards(summary)

    quality_grid = "".join(
        f"""
        <div class="q-cell q-{bucket}">
          <div class="q-count">{quality.get(bucket, 0)}</div>
          <div class="q-label">{_QUALITY_LABELS[bucket]}</div>
        </div>
        """
        for bucket in ("strong_pass", "pass", "borderline_fail", "fail")
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LLM DeepVal Report — {_esc(data.get('model'))}</title>
<style>{_load_css()}</style>
</head>
<body>
<div class="container">

  <header>
    <h1>LLM DeepVal <span>Evaluation Report</span></h1>
    <div class="meta">
      <span>Model: <strong>{_esc(data.get('model'))}</strong></span>
      <span>Generated: <strong>{_esc(data.get('generated_at'))}</strong></span>
      <span>Duration: <strong>{_fmt_score(data.get('run_duration_s'))}s</strong></span>
    </div>
  </header>

  <div class="cards">{cards}</div>

  <section>
    <h2>Latency</h2>
    <div class="latency-grid">
      <div class="lat-cell"><div class="lat-value">{_fmt_ms(latency['avg_ms'])}</div><div class="lat-label">Avg</div></div>
      <div class="lat-cell"><div class="lat-value">{_fmt_ms(latency['p50_ms'])}</div><div class="lat-label">P50</div></div>
      <div class="lat-cell"><div class="lat-value">{_fmt_ms(latency['p95_ms'])}</div><div class="lat-label">P95</div></div>
      <div class="lat-cell"><div class="lat-value">{_fmt_ms(latency['p99_ms'])}</div><div class="lat-label">P99</div></div>
      <div class="lat-cell"><div class="lat-value">{_fmt_score(latency['avg_tokens_per_second'])}</div><div class="lat-label">Tokens/s</div></div>
    </div>
  </section>

  <section>
    <h2>Score Quality</h2>
    <div class="q-grid">{quality_grid}</div>
    <div class="q-legend">
      <span>🟢 <strong>STRONG PASS</strong> — passed with a comfortable margin from the threshold</span>
      <span>🟡 <strong>PASS</strong> — passed, but close to the threshold</span>
      <span>🟠 <strong>BORDERLINE FAIL</strong> — failed, but close to the threshold</span>
      <span>🔴 <strong>FAIL</strong> — failed by a wide margin</span>
    </div>
  </section>

  {_category_table(data)}

  <section>
    <h2>All Results ({len(data['results'])})</h2>
    <table class="results-table">
      <thead>
        <tr>
          <th>Test ID</th><th>Category</th><th>Metric</th><th>Score</th><th>Threshold</th>
          <th>Pass</th><th>Quality</th><th>Latency</th><th>Evaluator</th><th>Response</th>
        </tr>
      </thead>
      <tbody>{_result_rows(data)}</tbody>
    </table>
  </section>

  <footer>LLM DeepVal &nbsp;·&nbsp; {_esc(data.get('generated_at'))} &nbsp;·&nbsp; Model: {_esc(data.get('model'))}</footer>

</div>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def write_report(results: Iterable, *, json_path: Path = DEFAULT_JSON,
                  html_path: Path = DEFAULT_HTML, csv_path: Path = DEFAULT_CSV) -> dict:
    from src.config import Settings
    from src.metric_runner import get_session_duration

    try:
        model_name = Settings.from_env().model
    except Exception as exc:
        print(f"Warning: could not read model name from .env ({exc})")
        model_name = None

    try:
        run_duration_s = get_session_duration()
    except Exception as exc:
        print(f"Warning: could not compute run duration ({exc})")
        run_duration_s = None

    data = build_report_data(results, model_name=model_name, run_duration_s=run_duration_s)

    json_path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    write_csv(data, csv_path)
    html_path.write_text(render_html(data), encoding="utf-8")

    print(f"Report written: {html_path}, {json_path}, {csv_path}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Renders report.html/.csv from an existing report.json "
        "(use this to re-render after editing the template, without re-running the suite)."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--output", type=Path, default=DEFAULT_HTML)
    parser.add_argument("--csv-output", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"No results found at {args.input}. Run 'pytest' first — "
            "the report is generated automatically at the end of the suite."
        )

    data = json.loads(args.input.read_text(encoding="utf-8"))
    write_csv(data, args.csv_output)
    args.output.write_text(render_html(data), encoding="utf-8")
    print(f"Report generated at {args.output.resolve()}")


if __name__ == "__main__":
    main()
