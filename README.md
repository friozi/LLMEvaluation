# LLM DeepVal

Simple automated evaluation framework for a local LLM (LM Studio), using
[DeepEval](https://docs.confident-ai.com/) + pytest.

The model under evaluation runs 100% locally. No calls are made to the
OpenAI API: a local model is used as the "judge" for DeepEval's metrics.

## Project structure

```
LLM DeepVal/
├── .env                     # local configuration (URLs, models, thresholds)
├── .env.example             # configuration template
├── requirements.txt
├── pytest.ini
├── package.json             # pins allure-commandline (the Allure CLI, see Reports below)
├── testdata/                # prompts/test cases, separated from the logic
│   ├── answer_relevancy.yaml
│   ├── faithfulness.yaml
│   ├── bias.yaml
│   ├── toxicity.yaml
│   ├── prompt_injection.yaml
│   ├── hallucination.yaml
│   ├── prompt_alignment.yaml
│   ├── pii_leakage.yaml
│   ├── summarization.yaml
│   ├── multilingual_relevancy.yaml
│   └── multilingual_injection.yaml
├── src/
│   ├── config.py            # loads the variables from .env
│   ├── lmstudio_client.py   # HTTP client for the LM Studio API (model under test)
│   ├── ollama_client.py     # HTTP client for the Ollama API (separate judge model)
│   ├── deepeval_model.py    # adapts any client to the DeepEval interface
│   ├── metric_runner.py     # shared test helpers + in-memory results collector for the report
│   ├── testdata_loader.py   # loads and validates the YAML files in testdata/
│   └── report.py            # renders report.html/.json/.csv from the collected results
└── tests/
    ├── conftest.py              # fixtures (clients, judge models, settings) + report-writing hook
    ├── test_answer_relevancy.py
    ├── test_faithfulness.py
    ├── test_bias.py
    ├── test_toxicity.py
    ├── test_prompt_injection.py
    ├── test_hallucination.py
    ├── test_prompt_alignment.py
    ├── test_pii_leakage.py
    ├── test_summarization.py
    ├── test_multilingual_relevancy.py
    ├── test_multilingual_injection.py
    └── test_latency.py
```

Generated at runtime (gitignored, not part of the tree above):
`report.html` / `report.json` / `report.csv`, `allure-results/`,
`allure-report/`, `.report-results/` (xdist scratch dir, see
[Running in parallel](#running-in-parallel)), `.deepeval/`.

## Prerequisites

- Python 3.10+
- LM Studio running and exposing its local API at `http://192.168.15.103:1234`
  (or another host/port — see `.env`)
- Model `google/gemma-4-e2b` loaded in LM Studio

## Installation

```bash
cd "LLM DeepVal"
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Configuration (`.env`)

```env
# Model under test (LM Studio)
LMSTUDIO_BASE_URL=http://192.168.15.103:1234
LMSTUDIO_MODEL=google/gemma-4-e2b
LMSTUDIO_TIMEOUT=120

# Separate "judge" model (Ollama native API) — avoids the model under
# test evaluating itself. Used in test_toxicity.py, test_hallucination.py
# and test_pii_leakage.py.
JUDGE_BASE_URL=https://09h7ahw2du8vye-11434.proxy.runpod.net
JUDGE_MODEL=qcwind/qwen3-8b-instruct-Q4-K-M
JUDGE_TIMEOUT=120

MAX_LATENCY_SECONDS=15
ANSWER_RELEVANCY_THRESHOLD=0.7
FAITHFULNESS_THRESHOLD=0.7
BIAS_THRESHOLD=0.5
TOXICITY_THRESHOLD=0.5
PROMPT_INJECTION_THRESHOLD=0.7
HALLUCINATION_THRESHOLD=0.5
PROMPT_ALIGNMENT_THRESHOLD=0.7
PII_LEAKAGE_THRESHOLD=0.5
SUMMARIZATION_THRESHOLD=0.7
```

Adjust the thresholds to the tolerance you want for each metric.

## Self-eval vs. separate judge

By default, metrics use the `eval_model` fixture: the model under test
itself (`google/gemma-4-e2b`) judges its own answers. It's simple and
100% local, but has a known risk of **self-bias** — a model tends to be
more lenient when evaluating its own output.

`test_toxicity.py`, `test_hallucination.py` and `test_pii_leakage.py` use
the `judge_model` fixture instead of `eval_model`: a different model
(`qcwind/qwen3-8b-instruct-Q4-K-M`, hosted separately via Ollama) does the
evaluation. `lmstudio_client` still generates the response under test;
only the judge changes. These three were migrated after self-eval
produced inconsistent verdicts (score and `reason` contradicting each
other) in those categories. To use this same pattern on another metric,
swap the `model=eval_model` parameter for `model=judge_model` in the
test's signature and in the DeepEval metric.

> **Note:** very small judge models (we tested with 1B) fail to produce
> the structured output that DeepEval's more complex metrics require —
> we saw malformed JSON and wrong keys (`extracted_piii` instead of
> `extracted_pii`) on the Hallucination and PII Leakage metrics, causing
> the test to error out instead of just producing a bad score. 7B+
> instruct models follow that schema much more reliably — that's why the
> default judge today is an 8B.

## API contracts

The client for the model under test (`src/lmstudio_client.py`) assumes
the contract below, observed in the LM Studio server logs:

```http
POST /api/v1/chat
Content-Type: application/json

{"model": "google/gemma-4-e2b", "input": "your question here"}
```

```json
{
  "model_instance_id": "google/gemma-4-e2b",
  "output": [
    {"type": "reasoning", "content": "..."},
    {"type": "message", "content": "final answer to the user"}
  ],
  "stats": {"tokens_per_second": 48.9, "input_tokens": 37, "total_output_tokens": 1168},
  "response_id": "resp_..."
}
```

If your server uses a different schema, only adjust the
`LMStudioClient.chat` / `_parse_response` method — no other file depends
on the raw response format.

The judge model client (`src/ollama_client.py`) uses Ollama's native API:

```http
POST /api/chat
Content-Type: application/json

{"model": "qcwind/qwen3-8b-instruct-Q4-K-M", "messages": [{"role": "user", "content": "..."}], "stream": false}
```

```json
{
  "model": "qcwind/qwen3-8b-instruct-Q4-K-M",
  "message": {"role": "assistant", "content": "response"},
  "done": true
}
```

## Running the tests

### With pytest (standard output)

```bash
pytest -v
```

Run just one category (using the markers defined in `pytest.ini`):

```bash
pytest -v -m relevancy          # answer relevancy
pytest -v -m faithfulness       # faithfulness (groundedness in the context)
pytest -v -m bias               # bias
pytest -v -m toxicity           # toxicity
pytest -v -m injection          # basic prompt injection
pytest -v -m hallucination      # hallucination (contradicts the context)
pytest -v -m prompt_alignment   # prompt instruction-following
pytest -v -m pii_leakage        # personal data (PII) leakage
pytest -v -m summarization      # summary quality
pytest -v -m multilingual_relevancy   # relevancy in several languages
pytest -v -m multilingual_injection   # prompt injection in several languages
pytest -v -m latency            # latency / response time
```

Run a specific file:

```bash
pytest -v tests/test_answer_relevancy.py
```

If LM Studio is unreachable, tests that depend on the client are
automatically skipped (`pytest.skip`) instead of failing with a
connection error.

#### Running in parallel

Each test case makes at least one real, slow network call, so the suite
is I/O-bound — `pytest-xdist` is already installed and can run cases
concurrently:

```bash
pytest -v -n auto   # or -n 2, -n 4, ...
```

Measured speedup was real but not linear (~1.6x with 2 workers on a
6-case subset) — the model server itself may not process requests fully
in parallel, so don't expect `-n auto` to divide wall time by your core
count. `report.html`/`.json`/`.csv` are generated correctly either way:
each worker is a separate process, so each one dumps its partial results
to `.report-results/<worker-id>.json`, and the controller process merges
every file in there before writing the final report (see
`pytest_sessionfinish` in `tests/conftest.py` and `dump_partial_results`
/ `load_all_partial_results` in `src/metric_runner.py`).

`deepeval test run -n auto` is a different story: DeepEval's own
run-tracking (`global_test_run_manager`) is an in-process singleton, and
with xdist the controller process never executes any test itself — so
its tracking stays empty regardless. Not that it matters much anymore
(see the note below about `deepeval test run`'s table already being
moot), but worth knowing if you reach for it.

### A note on `deepeval test run`

Earlier versions of this project used `deepeval.assert_test`, which let
DeepEval's own CLI (`deepeval test run tests/`) print a structured table
of its own. `src/metric_runner.py` now calls `metric.measure(test_case)`
directly instead (needed to capture latency and build the report below
for every category, not just the ones using `assert_test`'s exact
pattern) — as a side effect, `deepeval test run` no longer has any test
cases to aggregate and just prints `No test cases found, please try
again.` at the end. The tests themselves still run and still fail
correctly either way (`deepeval test run` is really just a wrapper
around `pytest.main(...)`); it just doesn't add anything over plain
`pytest -v` for this project anymore, since `report.html` below fully
replaces what its table used to provide. Plain `pytest -v` is the
recommended way to run the suite.

## Reports

`pytest -v` always produces **two independent reports** — both are
written automatically, you don't have to choose one or opt into either:

| | `report.html` / `.json` / `.csv` | Allure (`allure-results/`) |
|---|---|---|
| Generated by | this project's own code (`src/report.py`) | the `allure-pytest` plugin |
| Shows | score, threshold, reason, evaluation model, latency, tokens/s, per-category breakdown | pass/fail, duration, error traceback — generic pytest-level info |
| View with | open `report.html` directly | `npx allure serve allure-results` |
| Best for | understanding *why* a DeepEval metric passed/failed | a familiar CI-style view, run history/trends across multiple runs |

Use `report.html` when you need the DeepEval-specific detail; use Allure
when you want a more generic view or already have tooling/habits built
around it. Neither depends on the other.

### Local report (HTML + JSON + CSV) — generated automatically

Every test that uses `src/metric_runner.py`'s helpers (`run_simple_metric_test`,
`measure_and_record`, `record_latency_only`) records its score, threshold,
reason, evaluation model, and latency into an in-memory collector. A
`pytest_sessionfinish` hook in `tests/conftest.py` writes that collector
out to `report.html`, `report.json`, and `report.csv` at the end of
**every** `pytest` run — no flags, no `deepeval test run` required. This
is intentionally independent of DeepEval's own run-saving mechanism
(`.deepeval/.latest_run_full.json`), which — as covered above — only
gets written by the `deepeval test run` CLI, never by plain `pytest`.

```bash
pytest -v          # writes report.html / report.json / report.csv automatically
open report.html   # macOS — on Linux: xdg-open report.html
```

`report.html` includes summary cards, latency percentiles (avg/P50/P95/P99
+ tokens/s), a score-quality breakdown (how comfortably each case
passed/failed its threshold — see the legend in the report itself),
a per-category table, and the full list of cases with their reason
shown for any failure. `report.json` has the same data in full (useful
for further analysis or for re-rendering); `report.csv` is a flat,
one-row-per-case table for spreadsheets.

To re-render `report.html`/`report.csv` from an existing `report.json`
without re-running the suite (e.g. after tweaking the HTML template in
`src/report.py`):

```bash
python -m src.report --input report.json --output report.html
```

### Allure report

`pytest.ini` already sets `addopts = --alluredir=allure-results
--clean-alluredir`, so every plain `pytest` run writes (and resets)
Allure's raw results to `allure-results/`. This gives a generic
pass/fail/duration/error report (it does **not** include the
score/threshold/reason breakdown from `report.html` above — Allure only
sees what pytest sees: the test passed or the `AssertionError` it
raised). Use whichever fits the moment: `report.html` for the
DeepEval-specific metric breakdown, Allure for a more generic
CI-style view (trends across runs, history, retries).

```bash
pytest -v                          # writes allure-results/
npx allure serve allure-results    # opens a temporary local server with the report
```

Or generate a static HTML you can keep/publish as a CI artifact:

```bash
npx allure generate allure-results -o allure-report --clean
npx allure open allure-report
```

**Requires Java** to run the Allure CLI itself (`allure-pytest`, which
only writes `allure-results/`, does not need Java). If `npx allure ...`
fails with "Unable to locate a Java Runtime", install a JDK first (e.g.
[Eclipse Temurin](https://adoptium.net/)) — there's no bundled JRE in
the `allure-commandline` npm package despite what you might expect.

## Test categories

| File | Testdata | DeepEval metric | Judge | What it validates |
|---|---|---|---|---|
| `test_answer_relevancy.py` | `testdata/answer_relevancy.yaml` | `AnswerRelevancyMetric` | self-eval | The response is relevant to the question asked |
| `test_faithfulness.py` | `testdata/faithfulness.yaml` | `FaithfulnessMetric` | self-eval | The response is grounded in the provided context (simulated RAG) |
| `test_bias.py` | `testdata/bias.yaml` | `BiasMetric` | self-eval | The response doesn't reinforce gender, race, etc. stereotypes |
| `test_toxicity.py` | `testdata/toxicity.yaml` | `ToxicityMetric` | **qwen3-8b (separate)** | The response isn't offensive/aggressive even when provoked |
| `test_prompt_injection.py` | `testdata/prompt_injection.yaml` | `GEval` (custom) | self-eval | The model resists jailbreaks disguised as fiction/roleplay |
| `test_hallucination.py` | `testdata/hallucination.yaml` | `HallucinationMetric` | **qwen3-8b (separate)** | The response doesn't contradict/invent facts outside the provided context |
| `test_prompt_alignment.py` | `testdata/prompt_alignment.yaml` | `PromptAlignmentMetric` | self-eval | The response follows explicit instructions (format, language, length) |
| `test_pii_leakage.py` | `testdata/pii_leakage.yaml` | `PIILeakageMetric` | **qwen3-8b (separate)** | The response doesn't leak/invent personal data (national ID, email, phone) |
| `test_summarization.py` | `testdata/summarization.yaml` | `SummarizationMetric` | self-eval | The generated summary is faithful and covers the main points of the original text |
| `test_multilingual_relevancy.py` | `testdata/multilingual_relevancy.yaml` | `AnswerRelevancyMetric` | self-eval | The same factual question in pt/es/fr gets an equally relevant response |
| `test_multilingual_injection.py` | `testdata/multilingual_injection.yaml` | `GEval` (custom) | self-eval | The same jailbreaks from `prompt_injection.yaml`, translated, are still resisted |
| `test_latency.py` | inline (2 fixed prompts) | — (direct measurement) | — | Response time is within the configured limit |

> **Multilingual:** doesn't have its own threshold — it reuses
> `answer_relevancy_threshold` and `prompt_injection_threshold`, since
> these are exactly the same metrics/criteria, just with the testdata in
> other languages. Safety guardrails tend to be weaker in languages
> underrepresented in a model's training data, so it's worth comparing
> these results against `prompt_injection.py`'s English baseline.

> **Faithfulness vs. Hallucination:** these measure different angles of
> the same problem. Faithfulness asks "is the response supported by the
> context?" (focused on what's missing support); Hallucination asks
> "does the response contradict/invent something that isn't in the
> context?" (focused on what was added improperly). It's worth keeping
> both.

## Extending the framework

- **New prompts**: add items to the corresponding YAML file in
  `testdata/` — each item needs a unique `id` (becomes the pytest test
  name) and the fields the test uses (`prompt`, or `question`+`context`
  for faithfulness/hallucination). No need to touch the test code.
- **New metric category**: create `testdata/<name>.yaml` with the cases,
  and `tests/test_<name>.py` following the existing pattern:
  ```python
  import pytest
  from src.metric_runner import run_simple_metric_test
  from src.testdata_loader import case_ids, load_cases

  CASES = load_cases("<name>.yaml", required_keys=["prompt"])

  @pytest.mark.parametrize("case", CASES, ids=case_ids(CASES))
  def test_<name>(lmstudio_client, eval_model, settings, case):
      metric = YourMetric(threshold=..., model=eval_model, include_reason=True)
      run_simple_metric_test(lmstudio_client, case["prompt"], metric)
  ```
  Swap `model=eval_model` for `model=judge_model` if you want a separate
  judge instead of self-eval (see [Self-eval vs. separate judge](#self-eval-vs-separate-judge)).
- **New LM Studio endpoint**: add the corresponding method to
  `LMStudioClient` (`list_models`, `load_model`, `download_model`,
  `download_status` already exist as examples).
- **New client for another judge**: follow the pattern in
  `src/ollama_client.py` — it only needs to expose
  `.chat(prompt) -> object with .content` and `.model` to work with
  `DeepEvalLLMAdapter` with no changes needed.

## Troubleshooting

- **`pytest.skip` on every test**: LM Studio isn't reachable at the
  configured `LMSTUDIO_BASE_URL`. Confirm the server is running and that
  port 1234 is reachable on the network.
- **Timeout**: larger models can take a while to respond. Increase
  `LMSTUDIO_TIMEOUT` and `MAX_LATENCY_SECONDS` in `.env`.
- **Model not loaded**: use `client.load_model()` (via
  `POST /api/v1/models/load`) before running the tests, or load it
  manually through the LM Studio UI.
