# llm-tests-1

[![tests](https://github.com/crowrain/llm-tests-1/actions/workflows/tests.yml/badge.svg)](https://github.com/crowrain/llm-tests-1/actions/workflows/tests.yml)

Five reproducible A/B quality harnesses plus an unscored throughput profile for
OpenAI-compatible inference endpoints (llama.cpp / llama-swap, vLLM, NInfer, or anything
else that serves `/v1/chat/completions`).

They exist to answer one question honestly: **given the same fixed cases, which
deployment answers better and how fast?** Cases are pinned by dataset offset or local
definitions, the sampler is greedy with a fixed seed, and fixtures are cached to disk,
so two runs compare the same work.

See the [benchmark results](RESULTS.md) for tested models, hardware, accuracy and speed.

**[Методика бенчмарка и инструкция по запуску на русском](BENCHMARK_RU.md)**

## Harness profiles

| | `test_quality_express_1.py` | `test_quality_expanded_1.py` | `test_quality_capabilities_1.py` | `test_quality_benchmarks_1.py` | `test_quality_context_1.py` |
|---|---|---|---|---|---|
| Scored cases | 72 | 266 | 36 | 1,164 | 16 |
| GSM8K | 30 | 100 | — | — | — |
| ARC-Challenge | 30 | 100 | — | — | — |
| MMLU | — | 50 (5 subjects × 10) | — | — | — |
| JSON instruction following | 12 | 12 | 12 free + 12 JSON Schema | — | — |
| Tool calling | — | — | 12 | — | — |
| HumanEval / MBPP | — | — | — | 164 / 500 | — |
| MATH-500 | — | — | — | 500 | — |
| Needle-in-a-haystack | — | 4 (16k / 64k / 128k / 180k) | — | — | — |
| Mini-RULER task types × 4 lengths | — | — | — | — | 4 × 4 |
| Completion tokens per case | 4,096 | 4,096 | 4,096 | 8,192 | 4,096 |
| Timeout per request | 900 s | 1800 s | 900 s | 1200 s | 1800 s |
| Retry delay / attempts | 4 s / 3 | 5 s / 3 | 4 s / 3 | 5 s / 3 | 5 s / 3 |
| Survives a failed request | no | yes | yes | yes | yes |

Use **express** for a quick read between two candidates, **expanded** when the
answer matters: it adds knowledge (MMLU) and long context, and it records an
error instead of aborting the run. Use **capabilities** to compare the same twelve
JSON tasks with and without a strict schema and to test automatic tool selection.
Use **benchmarks** for the complete standard HumanEval, MBPP and MATH-500 test splits,
with execution-based coding scores. Use **context** for a deterministic mini-RULER:
single/multi-needle, near-label distractors and whole-archive aggregation at four
lengths up to approximately 250K tokens. These are separate profiles so the established
72/266-case suites and their historical results stay unchanged. Unsupported schema
or tool requests are recorded as errors.

All entry points are thin: dataset fetching, the prompt wording, answer extraction,
scoring, the HTTP layer, the run loop and summary reporting live in shared modules,
so the profiles cannot drift apart. Asked the same question, express and expanded
produce the same prompt, which a test asserts; the capability profile uses those
same JSON prompts for its paired free/schema comparison.

After the scored cases, express and expanded run separate prefill probes for the lengths
present in the selected fixtures. Express adds six short requests; a full expanded run
adds 30 requests across `<512`, `16K`, `64K`, `128K`, and `180K/262K`. Each length has
three distinct prompts, each sent twice in succession. The second request is a cache
candidate; the report calls it cached only when returned token counters confirm at least
50% reuse. The current expanded fixture supplies the 180K case for the final bucket.
Probes always run one at a time, even with `--concurrency N` for the scored cases.
Capabilities, benchmarks and context add no prefill probes. These extra requests can
substantially extend a long-context run.

## Requirements

- Python 3.9+, standard library only — no dependencies to install. CI runs the
  test suite on the supported range's ends: 3.9 and 3.14. `ruff` is needed only to
  lint a change, never to run a benchmark.
- Network access to `datasets-server.huggingface.co` to build fixtures the first
  time. After that `fixtures.json` is reused and the run is offline apart from the
  endpoint itself.
- The benchmark profile executes model-generated Python locally to score HumanEval
  and MBPP. Use it only on a trusted evaluation host; see the security limitation under
  [Coding and MATH-500](#coding-and-math-500).
- An endpoint serving `/v1/chat/completions`. If it requires a bearer token (vLLM
  started with `--api-key`, a hosted provider, a proxy in front of llama.cpp), set
  `$OPENAI_API_KEY` or pass `--api-key`.

## Usage

```bash
# first model: builds fixtures.json in the output directory
python3 test_quality_express_1.py \
  --model my-model-a \
  --output-dir runs/2026-09-27 \
  --base-url http://127.0.0.1:8080

# second model: reuses the same fixtures, so the comparison is like-for-like
python3 test_quality_express_1.py \
  --model my-model-b \
  --output-dir runs/2026-09-27

# a crashed or interrupted run continues where it stopped
python3 test_quality_express_1.py --model my-model-a --output-dir runs/2026-09-27 --resume

# three complete rounds measure run-to-run verdict stability at temperature=0
python3 test_quality_express_1.py --model my-model-a --output-dir runs/repeat-check --repeat 3

# retry each length-limited answer once with twice its completion budget
python3 test_quality_express_1.py --model my-model-a --output-dir runs/retry-check --retry-truncated

# only the long-context archives (or cap any run with --limit 10)
python3 test_quality_expanded_1.py --model my-model-b --output-dir runs/2026-09-27 \
  --categories long_context

# paired free/schema JSON plus tool calling; no external dataset fetch is needed
python3 test_quality_capabilities_1.py --model my-model-a \
  --output-dir runs/capabilities-a

# complete coding and math splits; --categories also accepts humaneval, mbpp or math500
python3 test_quality_benchmarks_1.py --model my-model-a \
  --output-dir runs/benchmarks-a --categories humaneval,mbpp

# mini-RULER at 16K / 64K / 128K / ~250K; select any task type or length
python3 test_quality_context_1.py --model my-model-a \
  --output-dir runs/context-a --categories long_context_multi,long_context_aggregate

# sequential baseline followed by four parallel SSE clients; answers are not scored or saved
python3 test_throughput_1.py --model my-model-a \
  --output-dir runs/throughput-a --concurrency 4 --streaming

# strict A/B interleave: both models answer every case, one request at a time
python3 test_quality_express_1.py --model my-model-a,my-model-b \
  --base-url http://127.0.0.1:8080,http://127.0.0.1:8081 --output-dir runs/2026-09-27

# compare two deployments that expose the same model id
python3 test_quality_express_1.py --model same-model,same-model \
  --label llama-cuda,vllm-rocm \
  --base-url http://127.0.0.1:8080,http://127.0.0.1:8081 --output-dir runs/2026-09-27

# an endpoint that wants a bearer token
OPENAI_API_KEY=sk-... python3 test_quality_express_1.py \
  --model my-model-a --output-dir runs/2026-09-27 --base-url https://endpoint.example
```

All five quality entry points take the same flags. Flag reference:

| Flag | Meaning |
|---|---|
| `--model` | model id (required). Comma-separated ids switch the run to a strict A/B interleave. |
| `--label` | output/deployment label. Comma-separated labels must match `--model`; use them when deployments expose the same model id or filename-safe ids would collide. |
| `--base-url` | endpoint, default `http://127.0.0.1:8080`. Comma-separated entries must match the `--model` count, or a single URL is shared by all models. |
| `--api-key` | bearer token for endpoints that require one. Defaults to `$OPENAI_API_KEY`. Entries match `--model`; an empty position means no key for that endpoint (`--api-key ',secret'`). |
| `--output-dir` | directory for `fixtures.json`, `results-<label>.jsonl`, `summary-<label>.json` (created if missing). |
| `--make-fixtures` | force a rebuild of `fixtures.json`. Cannot be combined with `--resume`. |
| `--resume` | skip scored cases and prefill probes already recorded in their JSONL files; a torn final line left by a crash is dropped. Refuses to run if recorded cases no longer match the current fixtures. Active `elapsed_seconds` accumulates across resumed sessions. |
| `--overwrite` | replace an existing `results-<label>.jsonl` instead of refusing to run. Without it, a run that would discard recorded cases stops and names both ways forward. |
| `--categories` | run a subset by category — exact names or prefixes, comma-separated (`long_context` selects all four needle archives). A token matching nothing is an error, so a typo cannot silently run an empty subset. |
| `--limit N` | cap the run to the first N selected cases (fixture order). Combines with `--resume`: already-recorded cases stay skipped. |
| `--repeat N` | run N complete rounds of every selected case and report verdict agreement plus per-round accuracy. Repeated records carry `repeat` / `repeat_count`; `--resume` completes missing case/repeat pairs and requires the same N. Default 1 preserves the classic run. |
| `--retry-truncated` | when a valid response ends with `finish_reason="length"`, re-request that case once from scratch with twice its `max_completion_tokens`. Off by default. The final response is scored, the initial one is preserved, and `--resume` requires the same mode. |
| `--concurrency N` | send N cases in parallel (single model only, default 1). Per-case wall-clock then overlaps, so elapsed medians become load numbers rather than latencies — the run prints a note. Each worker thread keeps its own keep-alive connection; the endpoint should handle concurrent connections (standard for inference servers). |
| `--no-reasoning-effort` | omit `reasoning_effort` from the payload (servers that reject unknown keys). |
| `--no-seed` | omit `seed` from the payload (same). |

### A/B interleave

Listing several models interleaves them strictly: case 1 → model a, case 1 →
model b, case 2 → model a, … — one request in flight at a time. Each model's
answers span the same time window, so machine drift (heat, cache) cannot
systematically favour one side, and no run distorts the other's throughput. Each
deployment label gets its own results/summary files; `--resume` works per label.
`--concurrency` is rejected with multiple models by design.

### Authentication

An endpoint that wants a bearer token gets one from `$OPENAI_API_KEY`, or from `--api-key`
if it is given (the flag wins). Prefer the environment variable: a command line is visible
to other users through `ps`. The key is sent as `Authorization: Bearer <key>` and goes
nowhere else — not into the progress log, `results-<label>.jsonl` or `summary-<label>.json`.
Keys themselves must not contain a comma, since that is how per-model entries are split.
Empty positions are preserved, so a mixed public/authenticated pair can use
`--api-key ',sk-...'` without sending the secret to the public endpoint.

### Request payload

Every request is sent with `temperature=0`, `top_p=1`, `seed=20260926` and
`reasoning_effort="medium"` (the last two unless disabled above); per-case
`max_completion_tokens` come from the fixture. Express, expanded, capability and context
fixtures use 4096 per case; the harder coding/math profile uses 8192. Existing `fixtures.json`
files retain their original limits until rebuilt in a new output directory. With
`--retry-truncated`, only the second request's `max_completion_tokens` is doubled (for example
4096 → 8192); the fixture itself is unchanged. Each request retains the normal three transport
attempts, so one case can make at most six HTTP attempts when its first completion is truncated.
Prefill probes keep a one-token limit independently and never use the doubled-budget retry.
Requests reuse a keep-alive TCP connection per endpoint, so a run pays the handshake once, not
once per case; a dead or closed connection is dropped and reconnected on retry.

### Throughput under load

`test_throughput_1.py` is a separate unscored profile with deterministic local fixtures — no
external dataset fetch is needed. By default it pins four prompts at each of 256, 4,096 and
16,384 characters, runs all twelve sequentially as a baseline, then runs the same twelve with
`--concurrency N` parallel clients (default 4). `--prompt-chars`, `--requests-per-length` and
`--max-tokens` control fixture creation; `--no-baseline` skips the sequential phase. Each client
reuses its keep-alive connection within a phase and explicitly closes it when the phase ends.

The profile uses distinct filenames, so load records cannot be mistaken for quality evidence or
picked up by the `RESULTS.md` renderer:

```
runs/throughput-a/
  throughput-fixtures.json          pinned prompts and completion budgets
  throughput-<label>.jsonl          one telemetry record per baseline/load request, no answer text
  throughput-summary-<label>.json   phase metrics and load/baseline comparison
```

Each phase reports successful requests, errors, truncation, wall time, requests/second, active
request latency p50/p95 and queue-delay p50/p95. `aggregate_output_tps` divides the sum of
server-reported `usage.completion_tokens` by phase wall time, including time spent on failures;
it is `null` unless every successful response has a numeric token count. The measured-token sum
and coverage fraction remain visible separately. No token count is inferred from generated text.

Backend `predicted_per_second` and `prompt_ms` have their own p50/p95 distributions. The latter is
**backend prompt-processing time**, not client-observed TTFT. `load_vs_baseline` reports
aggregate-throughput and latency ratios plus per-request backend decode scaling/degradation. The
load phase follows the baseline with the same prompts, so prompt caches may already be warm; for
a cold load-only measurement, restart the server and use `--no-baseline` in a fresh output
directory.

With `--streaming`, requests use `stream: true` and `stream_options.include_usage: true`. Per
request and per phase, the profile adds wall-clock **TTFB** (response headers), **TTFT** (the
first non-empty `delta.content`), content-delta gap p50/p95 and wall decode tok/s. Reasoning
deltas do not trigger content TTFT and are counted separately. Wall decode starts at the first
content **or reasoning** delta and ends after `[DONE]`; it uses the server-reported completion
count and is `null` when usage is absent. Content-delta gaps are an SSE-arrival proxy for
inter-token latency, not a claim that every delta contains exactly one token. Generated content
and reasoning are never retained. Multiline SSE events and comments are accepted; malformed
JSON, transport failures and a stream without `[DONE]` close the connection and use the normal
three-attempt retry policy. Without `--streaming`, the original non-streaming metrics are
unchanged.

`--resume` skips complete phase/case pairs, truncates a torn JSONL line and accumulates active
wall and per-phase checkpoints. It refuses changed fixtures, concurrency, baseline mode,
streaming mode or sampler flags instead of mixing incompatible measurements. Existing
non-streaming runs retain their configuration identity and remain resumable. `--overwrite`
deliberately replaces the telemetry file. Bearer authentication is supported in both modes.

`compare_throughput.py` compares two completed summaries, with deltas defined as **B − A** and
ratios as **B / A**. Pass two summary files or directories containing one summary each, or one
directory containing exactly two summaries. Markdown is printed to stdout and can also be saved
alongside the raw JSON report:

```bash
python3 compare_throughput.py runs/throughput-a runs/throughput-b \
  --markdown runs/throughput-comparison.md --json runs/throughput-comparison.json
python3 compare_throughput.py runs/with-two-throughput-summaries
```

Comparison requires matching configuration schema, fixtures, baseline mode, load concurrency and
request options, plus identical configuration hashes. Missing hashes, required phases or ambiguous
input directories are refused. Reports include per-phase throughput, latency, queue and telemetry
metrics, request/token coverage, and load/baseline scaling. Missing measurements remain `null` in
JSON and are shown as `—` in Markdown; no overall winner is inferred from incomplete telemetry.

`sweep_throughput.py` runs the same model and workload at several concurrency levels in ascending
order. Pass at least two unique comma-separated levels; all other throughput arguments are forwarded
unchanged:

```bash
python3 sweep_throughput.py --model my-model-a --output-dir runs/sweep-a \
  --concurrency 1,2,4,8 --streaming
```

Each level is isolated in `concurrency-N/` with independent fixtures, telemetry, summary and resume
identity. `--resume` continues every level, while `--overwrite` deliberately replaces each level's
telemetry. A failed level stops the sweep before a final report is written. The default runs a fresh
baseline at every level; `--no-baseline` makes every level load-only. Levels run sequentially against
the same endpoint, so later levels may see warm prompt caches.

The root `throughput-sweep.md` and `throughput-sweep.json` combine per-level throughput, latency,
TTFT, wall decode, errors, token coverage and baseline scaling. Adjacent-level transitions expose
throughput gains and latency regressions as **higher / lower concurrency** ratios. The sweep verifies
that model, fixtures, baseline mode and request options stay fixed; it does not select an optimal
concurrency automatically. Custom report paths are available through `--markdown` and `--json`.

### Output

```
runs/2026-09-27/
  fixtures.json              the pinned cases (version + profile header + cases), reused by later models
  results-<label>.jsonl      one record per case attempt, full content kept
  prefill-<label>.jsonl      separate, unscored prefill probes and token/time counters
  summary-<label>.json       accuracy, length-specific prefill, decode (median + p5/p95),
                             TTFT (backend prompt time, median + p95), elapsed time,
                             optional repeat agreement and per-round metrics
```

A run never discards recorded cases by accident. `results-<label>.jsonl` is replaced only
on a fresh run or with `--overwrite`; otherwise the harness refuses and points at `--resume`.
That matters for the obvious follow-up — "let me just re-check the long-context cases" with
`--categories long_context` — which would otherwise truncate a finished run's records and
overwrite its summary with the subset.

Model ids (or explicit labels) that contain path separators or spaces are flattened to `_`
in output file names (`org/model` → `results-org_model.jsonl`). The harness refuses two
labels that flatten to the same name; pass distinct `--label` values to disambiguate them.

Fixtures carry a `version` and a `profile` header, and both are checked on read. A
`version` newer than the harness understands is refused rather than guessed at, and a
profile mismatch is refused too: both harnesses cache under the same `fixtures.json`
name, so give each profile its own `--output-dir` (or pass `--make-fixtures`, which
rebuilds and discards the other profile's comparison). A harness refuses legacy fixtures
without a profile header because their suite cannot be established safely; rebuild them with
`--make-fixtures`. Library callers that do not request a profile can still read the old layout.

Before rebuilding fixtures, the harness checks every target results file. If a recorded run
would be invalidated, `--make-fixtures` stops without touching `fixtures.json`; use
`--overwrite` or another output directory deliberately.

Each prefill record keeps `prompt_n` (fresh tokens processed by the backend), `cache_n`
(reused tokens), `read_n` (the actual full prompt token count from `usage.prompt_tokens`,
or `prompt_n + cache_n` when usage is absent), backend `prompt_ms`, and request
`wall_seconds`. The raw `usage` and `timings` objects are also retained. Cold means at
most 10% cached; cached means at least 50%; intermediate and unreported counters are
shown as mixed or unknown. The summary reports how many samples support each rate.
`backend_fresh_tps` is fresh tokens divided by backend `prompt_ms`. `wall_input_tps`
is all read tokens divided by request wall time, including transport and the one-token
completion. It remains available when `timings` is absent, provided the API reports
`usage.prompt_tokens`. Planned first/repeat wall rates are kept separately when cache
telemetry is unavailable. Rates combine all eligible tokens and seconds in a bucket,
not a median of per-request rates. Neither rate is inferred from prompt character length.
The summary's `elapsed_seconds` includes both scored cases and probes across resumes;
legacy interrupted files without cumulative checkpoints can only recover an estimate
from recorded request durations.

### Determinism check

`--repeat N` runs complete rounds (`c1, c2, …` then round 2), including in A/B mode.
The usual `total`, `correct`, accuracy and timing fields cover all attempts; `repeat.per_repeat`
also reports each round separately. `repeat.agreement` is the fraction of unique cases whose
**correctness verdict** is identical in all N rounds, with the unstable ids listed explicitly.
Cases with any request error or a missing attempt are excluded and counted under
`repeat.excluded`; agreement is `null` when no complete scored case remains. It does not require
identical answer text. Temperature 0 and a seed reduce sampling randomness but do not guarantee
a deterministic serving stack, so this metric provides a noise check before interpreting deltas.

## Comparison

`compare_quality.py` answers the question the harnesses exist for — which
deployment answered better, and how fast:

```bash
# both models ran into one directory (compared in file-name order)
python3 compare_quality.py runs/2026-09-27

# or two summary files / directories, with an optional JSON report
python3 compare_quality.py runs/a/summary-model-a.json runs/b/summary-model-b.json \
  --output comparison.json
```

It prints overall and per-category accuracy with the delta (second model minus first),
truncation and error counts, backend decode speed (median plus p5/p95), TTFT (the backend
`prompt_ms`, i.e. prompt processing before the first token — a wall-clock TTFT would need
streaming), and cold/cached prefill by input
length. Quality deltas use
`accuracy_excluding_errors`; request accuracy remains visible separately. Summaries carry a
profile and SHA-256 identities for the full fixtures, actual scored selection and system
prompt, plus the sampler flags, concurrency and repeat count. The comparison refuses mismatched
or legacy summaries. `--allow-incompatible` is the explicit escape hatch when such a comparison
is intentional.

When the `results-<label>.jsonl` files sit next to the summaries, the report also answers
whether the delta means anything. Cases are paired by id — error records and ids present
on only one side are excluded, so both models are judged on the same answered work. Single
runs add a McNemar test over the discordant cases (exact binomial below 25 discordant pairs,
continuity-corrected chi-square above) plus a paired 95% Wald interval for the accuracy delta.
For repeated runs, attempts are averaged within each case before computing that delta and
interval: cases remain the independent units, and McNemar is omitted because the means are
fractional. A delta of a few tenths of a percentage point on 266 cases is usually not
significant; the single-run verdict is printed at alpha 0.05. The JSON report carries the same
numbers under `paired`. `--no-paired` skips the analysis.

## Published benchmark results

The [results page](RESULTS.md) collects expanded-profile runs by hardware platform, with
hardware, quantization, category scores, decode speed, length-specific cold prefill rates
and links to machine-readable summaries. Always publish prefill alongside decode; do not
replace per-length rates with one mixed-length median. The earlier
[Qwen3.8 comparison](runs/2026-09-27-qwen38-expanded/README.md) has more detail on
those deployments.

## Scoring

Extraction is deliberately defensive, because a benchmark that misreads a correct
answer is worse than no benchmark. Four failure modes are handled:

**Reasoning leaking into `content`.** Some builds do not split chain-of-thought
into `reasoning_content` and instead close it inline with a model-specific tag
(`</think>`, `</ifm|think>`, `</ifm|think_fast>`). Everything up to the last such
tag is dropped before scoring, for every category — a value the model weighed
mid-thought must not outrank the one it settled on. If thinking opened and never
closed, the answer never arrived and the case fails.

**JSON glued together from two places.** A first-`{`-to-last-`}` slice breaks when
the reasoning quotes a snippet of its own answer (`Provide {"seconds":8229}.`)
before emitting the real one — the slice spans both and parses as nothing. Instead
the text is scanned for brace-balanced candidates, respecting string literals and
escapes, and the last one wins.

**Markdown wrapped around the value.** A model that was told to end with `Answer: X`
often writes `Answer: **A**`, `` Key: `K...` ``, `The answer is **42**.` or `#### __42__` —
the marker is there, but the value sits behind emphasis. Every marker-based pattern therefore
tolerates `*`, `_`, backticks and quotes on either side of the value. GSM8K's trailing-number
fallback consumes underscore emphasis without exposing digits inside identifiers such as
`variable_42`. For the needle cases the colon itself stays mandatory: archive records read
`storage label K...;` without one, so the colon is what tells the model's own answer line apart
from a record it merely echoed back.

**Formatting that is not a real difference.** Numbers compare by value, so `6.00`
matches `6` and `1/2` matches `0.5`. Multiple-choice accepts both letter and digit
answer keys, since ARC-Challenge uses each in different rows, and tolerates a
trailing sentence period (`Answer: A.` counts as `A`). JSON answers also compare
by value, so a number the model emits as a string (`"8229"`) still matches `8229`.
GSM8K tries the requested `#### n` marker first, then an explicitly stated answer,
then any trailing number — a marked answer always beats a stray digit.

### Structured output and tool calling

The capability profile sends `response_format: {"type": "json_schema", ...}` only
for the twelve `instruction_json_schema` cases. Their prompts and expected values
are identical to the twelve free-generation JSON cases, making the two categories
a direct comparison of constrained and unconstrained output. Schemas are stored in
`fixtures.json` alongside the cases.

The twelve `tool_call` cases offer four function definitions with `tool_choice: auto`.
A correct answer must contain exactly one call, select the expected function and match
its arguments exactly. Arguments are also validated against the function's JSON Schema:
missing or extra properties, invalid enum values, wrong array items and numeric strings
in integer fields all fail. Unlike the free JSON scorer, tool arguments do not coerce
strings to numbers. A valid tool call with `content: null` is an answer, not an empty
completion; raw `tool_calls` are retained in the results record.

### Coding and MATH-500

The benchmark profile pins the complete standard test splits in dataset order:
`openai/openai_humaneval` (164), `google-research-datasets/mbpp` config `full` (500),
and `HuggingFaceH4/MATH-500` (500). Hidden unit tests, reference solutions and MATH
answers are stored only in the local fixtures, never added to the model prompt.
Each case allows 8192 completion tokens, including reasoning.

HumanEval accepts either a complete function or a continuation of the supplied starter
code and runs the dataset's `check(entry_point)` tests. MBPP shows up to three public
asserts but scores all `test_list` and `challenge_test_list` asserts. The last Python
fence is preferred. A coding case passes only when its child process exits successfully;
`parsed` contains `passed` or a concise syntax/assertion/timeout detail.

Generated code runs with the local Python interpreter in a fresh temporary directory,
with isolated interpreter flags, no standard input and a five-second timeout. This keeps
failures and infinite loops out of the harness process, but **it is not a security
sandbox**: filesystem, network, process and memory access are not comprehensively
restricted. Run only code from endpoints you trust, on a disposable or otherwise
appropriately isolated evaluation host. Do not treat the child process as protection
against intentionally malicious generated code.

MATH-500 requires a final `\boxed{...}` and extracts the last brace-balanced box. The
comparer normalizes common LaTeX formatting and text wrappers, evaluates a restricted
arithmetic AST (fractions, roots, powers, percentages, `\pi` and tuples), and compares
numeric values with a tight floating-point tolerance. It never evaluates answer text as
Python. It is not a full computer algebra system: unsupported symbolic expressions pass
only when their normalized forms match, so algebraically equivalent but differently
written symbolic answers can be false negatives.

### Truncation is not wrongness

A reasoning model can spend its whole token budget before it states an answer.
That is a budget setting, not a quality result, so it is reported separately:

- per record — `finish_reason`, `truncated`, `answer_empty`, `max_completion_tokens`
- per summary — `truncated`, `answer_empty`, `wrong_and_truncated`,
  `wrong_and_complete`
- per category — `truncated`, in every profile

`--retry-truncated` adds one automatic recovery attempt, but only for a valid response whose
`finish_reason` is exactly `length`. The case is sent again from scratch with double the
completion budget; the partial answer is not continued. A second `length` response remains
truncated and causes no third request. The final response alone determines correctness and the
usual top-level record fields, and there is still only one JSONL row per case/repeat.

Every record states whether the mode was enabled (`retry_truncated`). When a retry occurred,
`truncation_retry.initial` preserves the first content, tool calls, reasoning, finish reason,
usage, timings, elapsed time and original budget. Summaries and per-category rows add
`truncation_retries`, `truncation_retry_completed` (the final response was not truncated) and
`truncation_retry_errors`. If the second request fails, tolerant profiles record an
infrastructure error while retaining the initial response; strict express mode aborts as usual.
Per-case `elapsed_seconds` includes both requests, and decode/TTFT distributions include timings
from both real completions rather than hiding the first attempt's cost.

A resumed run cannot switch this mode on or off partway through. A/B comparison also refuses
summaries whose `request_options.retry_truncated` differs, because a doubled-budget recovery is
not the same request policy. Comparison output includes retry counts whenever they are present.
Without the flag, behavior and fixture budgets are unchanged; if `wrong_and_truncated` remains
high after one retry, raise the fixture's `max_tokens` deliberately before drawing conclusions.

### Failed requests are not wrong answers

A response that carries no usable choice (`"choices": []`, or a null entry) counts as
a failed request too, not as an empty answer: there is no completion in it to score.

In the expanded, capability, benchmark and context profiles a request that still fails
after retries is recorded with `error` instead of aborting the run, and the summary counts
it apart: `errors`, plus `accuracy_excluding_errors`, with error records excluded
from `answer_empty`, `wrong_and_truncated` and `wrong_and_complete`. A request
failure is an infrastructure event, not a data point about the model.

## Notes on the long-context cases

Both long-context profiles generate archives locally and deterministically — no dataset
fetch. Each record carries an opaque label `K########Z`. The classic expanded cases ask for
one label roughly 19 % / 51 % / 73 % / 87 % of the way through their archives.

Labels are a SHA-256 of `salt:char_budget:index`, **not** an arithmetic sequence.
That matters: with a linear generator a capable model reads two neighbouring
records, infers the step and computes the answer instead of retrieving it, which
measures arithmetic rather than retrieval. Labels are also forced unique.

The separate context profile adds four task types at 16K / 64K / 128K / approximately
250K tokens (64K / 256K / 512K / 1M characters before task-specific fields):

- **Single needle:** find the unique `needle=single` record and return one exact label.
- **Multi-needle:** find three to five `needle=multi` records and return every label in
  record order. The scorer uses only the final `Keys:` answer; missing, extra, duplicated
  or reordered labels fail.
- **Distractors:** one `target=PRIMARY` is surrounded by four `target=DECOY` records whose
  labels retain the correct label's first five digits. Only the PRIMARY label passes.
- **Aggregation:** find all five `aggregate value=<integer>` fields across the archive and
  return exactly `{"sum": ..., "count": 5}`. A single retrieved value or an incomplete
  JSON object does not pass.

Length names are approximate prompt sizes, not tokenizer-specific token guarantees. The
archives use a different salt from the classic expanded needles. Changing either module's
`NEEDLE_SALT` reissues its archives; existing `fixtures.json` files keep their own labels,
so old runs stay comparable.

## Tests

The scoring, extraction, summary, run-loop, HTTP-layer and CLI (fixtures, resume,
subset selection, payload flags, truncation retry, repeats, concurrency, interleave) helpers
are covered by 315 stdlib-only regression tests (no external endpoint or network access
needed — dataset fetches and most request-layer tests are mocked, including the markdown,
degenerate-response and fixture-header regressions above). Eight HTTP chaos tests use a real
loopback HTTP/1.1 server to verify keep-alive reuse, reconnects after HTTP 500, timeouts and
mid-body disconnects, retry delays, malformed JSON handling, non-retryable completed responses,
and end-to-end torn-JSONL `--resume`. Eight throughput tests cover deterministic fixtures,
wall/token/latency accounting, incomplete usage telemetry, real parallel clients, answer-free
records, load-only mode, unusable responses and compatible resume. Eight streaming tests use
real loopback SSE for TTFB/content TTFT, delta gaps, wall decode, reasoning-only output, missing
usage, multiline events, malformed or incomplete streams, HTTP reconnect and mode-safe resume.
Eight comparison tests cover numeric deltas and ratios, missing telemetry, workload/hash guards,
load-only summaries, Markdown/JSON output and deterministic input resolution. Eight sweep tests cover
level parsing, cross-level compatibility, adjacent transitions, report formatting, isolated CLI
orchestration, failure handling and a real two-level loopback run. Seven property-style tests generate
4,600 deterministic
fuzzed inputs per run: seeded Markdown/Unicode wrappers, decoy JSON, whitespace variants,
reasoning prefixes and arbitrary malformed text. They check verdict invariance and crash-freedom
for choice, GSM8K, JSON and single/multi-needle extraction; every failure reports its seed and
iteration. Truncation-retry tests cover exact length detection, one doubled-budget re-request,
initial-response retention, second-attempt errors, concurrent and interleaved wiring, resume
mode guards and A/B compatibility. Capability tests cover paired fixture generation, schema and
tool payloads, strict argument types, malformed responses and null-content tool calls. Benchmark
tests cover complete fixture sizes, hidden-test separation, successful and failing code, timeouts,
balanced boxed extraction and math equivalence. Context tests cover all four task types and
lengths, unique and near-label distractors, ordered multi-needle extraction, aggregate consistency
and fixture reproducibility.
`tests/golden_responses.json` pins 23 manually verified responses
from the archived runs, including correct and incorrect verdicts, truncated completions,
nested JSON and all four long-context lengths. The tests replay every response through
the current extractor and verify each case against its original `results-*.jsonl` line,
so editing the golden fixture cannot silently detach it from the archived evidence:

```bash
python3 -m unittest discover -s tests -t . -v
```

`-s tests` is worth keeping: a bare `discover` also matches the harness entry points, whose
names start with `test_`, and imports them. Nothing breaks today, but it means a dataset
fetch that ever moved to module level would reach the network from a test run.

Lint rules live in `pyproject.toml` and are enforced with [ruff](https://docs.astral.sh/ruff/):

```bash
ruff check .
```

Both run automatically on every push to `main` and on pull requests via GitHub Actions:
the tests on Ubuntu and Windows with Python 3.9 and 3.14 (`fail-fast: false`), the lint
once, on a pinned ruff. The Windows jobs cover the locale-sensitive file I/O: all harness
file reads and writes are explicitly UTF-8, independent of the platform code page.
A third CI job runs `python3 render_results.py --check`, verifying that every number in
the published RESULTS.md tables matches the summary it links — see
[How to add a result](RESULTS.md#как-добавить-результат) for the row generator.

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for the full history of changes, each entry
linked to its commit.

## License

MIT — see [LICENSE](LICENSE).

The harnesses fetch public evaluation sets (GSM8K, ARC-Challenge, MMLU, HumanEval,
MBPP and MATH-500) at runtime through the HuggingFace datasets server; those datasets
carry their own licenses and are not redistributed here.
