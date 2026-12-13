# Changelog

All notable changes since the upstream baseline [`6518f0a`] (harness rename,
2026-09-27). Each entry names the commit that introduced it, so every change
can be checked out and diffed.

[`6518f0a`]: https://github.com/crowrain/llm-tests-1/commit/6518f0a

## Unreleased

### Russian benchmark methodology and launch guide

- Added `BENCHMARK_RU.md`, a standalone Russian guide covering all quality and throughput profiles,
  scoring, metric semantics, A/B statistics, security limitations, launch commands, resume behavior
  and result publication. Linked it prominently from the main README (`3cc3360`).

### Throughput concurrency sweep

- Added `sweep_throughput.py` to run one model and workload at multiple isolated concurrency levels.
  It forwards the existing streaming/resume options, validates cross-level compatibility, and writes
  Markdown and JSON reports with per-level metrics and adjacent throughput/latency transitions without
  selecting an artificial optimum (`a182764`).
- Eight regressions cover level parsing, compatibility guards, missing telemetry, report formatting,
  CLI forwarding, failure handling, load-only mode and a real two-level loopback run; the complete
  suite is now 315 tests (`a182764`).

### Throughput summary comparison

- Added `compare_throughput.py` for like-for-like A/B reports from two throughput summaries. It
  verifies configuration identity and required phases, reports B−A deltas and B/A ratios for
  baseline/load metrics and scaling, preserves missing telemetry, and writes Markdown and JSON
  without inventing an overall winner (`2485682`).
- Eight offline regressions cover numeric comparisons, workload and hash guards, load-only mode,
  report formatting, CLI output and deterministic input resolution; the complete suite is now
  307 tests (`2485682`).

### Streaming TTFT and decode telemetry

- `test_throughput_1.py --streaming` now sends SSE requests with usage reporting and measures
  client-observed TTFB, first-content TTFT, content-delta gap percentiles and wall decode tok/s.
  Reasoning deltas are counted separately; wall decode starts at the first content or reasoning
  delta and requires server-reported usage. Delta gaps are documented as an SSE-arrival proxy,
  not exact per-token timings, and generated text is never retained (`41d9d9a`).
- The SSE parser accepts comments and multiline data, requires `[DONE]`, and closes/reconnects
  failed streams under the normal three-attempt policy. Streaming mode is pinned into resume
  identity while old non-streaming configurations remain compatible. Eight loopback regressions
  cover timing, missing usage, reasoning-only output, malformed/incomplete streams, multiline
  events, HTTP 500 and mode-safe resume; the complete suite is now 298 tests (`41d9d9a`).

### Baseline and parallel throughput profile

- Added `test_throughput_1.py`, a separate unscored profile that runs deterministic local
  fixtures sequentially and then with N parallel clients. Distinct answer-free JSONL/JSON files
  report wall-clock request and aggregate token throughput, latency and queue percentiles,
  backend prompt/decode distributions, load/baseline scaling and decode degradation. Aggregate
  token rates require complete usage coverage, and backend `prompt_ms` is not mislabeled as
  streaming TTFT. Per-client keep-alive pools are closed explicitly at phase end (`eeb820f`).
- Throughput `--resume` truncates torn JSONL, skips complete phase/case pairs, accumulates active
  and per-phase wall checkpoints, and refuses changed workload or request options. Eight offline
  regressions cover deterministic fixtures, metric accounting, real parallel loopback clients,
  missing usage, errors, load-only mode and resume; the complete suite is now 290 tests
  (`eeb820f`).

### End-to-end HTTP chaos tests

- Eight stdlib-only regressions now exercise a real loopback HTTP/1.1 server: keep-alive reuse,
  reconnects after HTTP 500, retry delays, timeouts, mid-body disconnects, malformed JSON,
  completed-but-unusable responses, and torn-JSONL `--resume`. The complete offline suite is now
  282 tests and requires no external network or inference endpoint (`0bb2581`).
- Failed HTTP exchanges now explicitly close their discarded connections instead of leaking
  sockets after transport errors or HTTP error statuses (`0bb2581`).

### Deterministic extraction fuzzing

- Seven stdlib-only property-style tests now generate 4,600 seeded Markdown/Unicode wrappers,
  decoy objects, reasoning prefixes and arbitrary malformed strings per run. They assert verdict
  invariance and crash-freedom across choice, GSM8K, JSON and single/multi-needle extraction, and
  report the seed and iteration for every failure (`d2abdd4`).
- The new fuzzer found and pinned a GSM8K extraction bug: `#### __42__` was rejected because the
  numeric fallback treated underscore emphasis as an identifier. Underscore wrappers are now
  consumed outside the parsed number, while values such as `variable_42` remain excluded. The
  complete offline suite is now 274 tests (`d2abdd4`).

### Automatic truncation retry

- `--retry-truncated` re-requests a valid `finish_reason="length"` completion once from scratch
  with twice its token budget. The final response is scored in one logical case record, while
  the initial response and both budgets remain available for audit. The mode works in single,
  concurrent and interleaved runs, is off by default, and cannot be changed partway through a
  resumed run (`5a3e9ad`).
- Summaries and A/B reports expose retry, completed-recovery and retry-error counts; timing
  distributions include both real completions. Compatibility metadata rejects comparisons
  between different retry policies. Twelve offline regressions cover retry limits, failures,
  record retention, concurrency, interleaving, CLI, resume and comparison behavior (`5a3e9ad`).

### Mini-RULER long-context profile

- Added a separate deterministic 16-case context profile spanning 16K, 64K, 128K and
  approximately 250K tokens. Four task types cover single-needle retrieval, ordered
  multi-needle retrieval, four near-label decoys around a primary target, and whole-archive
  aggregation with exact `sum`/`count` JSON. The historical 266-case expanded profile and
  its needle fixtures remain unchanged (`6c9f90f`).
- Multi-needle scoring uses only the final `Keys:` marker and rejects missing, extra,
  duplicated or reordered labels. Seventeen offline regressions cover all types and lengths,
  archive-label uniqueness, decoy similarity, aggregate consistency, reproducibility and a
  full 7.37 MB fixture roundtrip (`6c9f90f`).

### Coding and MATH-500 benchmarks

- Added a separate 1,164-case benchmark profile with the complete HumanEval (164),
  full MBPP (500) and MATH-500 (500) test splits. HumanEval and MBPP execute generated
  Python with hidden unit tests in a child process under a five-second timeout; MATH-500
  extracts the last balanced boxed answer and compares normalized LaTeX and restricted
  arithmetic by value. The child process is explicitly not a security sandbox, and the
  math comparer is not a full computer algebra system (`9f9c011`).
- Added 26 offline regressions for fixture integrity, hidden-test separation, complete
  and body-only HumanEval answers, MBPP challenge tests, execution failures, timeouts,
  code preambles and math equivalence. A live reference-answer smoke check passed all
  HumanEval and MATH-500 cases and 498/500 MBPP cases; upstream task ids 180 and 493,
  whose reference solutions disagree with their own asserts, remain verbatim (`9f9c011`).

### JSON Schema and tool calling

- Added a separate 36-case capability profile: twelve classic free-generation JSON
  tasks, the same twelve tasks with strict `response_format: json_schema`, and twelve
  automatic tool-selection cases. The established express and expanded fixtures remain
  unchanged. Tool scoring requires exactly one call and checks the function name, exact
  arguments and JSON Schema types; raw calls are preserved even when content is null.
  Twenty-three new offline tests cover fixtures, request payloads and malformed responses
  (`d641868`).

### Golden extraction regressions

- Added a versioned corpus of 23 manually verified real responses from archived runs,
  covering correct and incorrect verdicts, truncation, nested JSON and every scored
  category including all four long-context lengths. Regression tests replay the responses
  through the current extractor and verify every fixture against its original results
  line, preventing silent drift between the corpus and its archived evidence (`25df8fc`).

### Repeated determinism checks

- `--repeat N` runs complete case rounds in single, concurrent and interleaved modes;
  results identify each attempt and `--resume` completes missing case/repeat pairs.
  Summaries add unanimous correctness-verdict agreement, per-round accuracy, unstable
  case ids and explicit error/incomplete exclusions. Paired A/B comparisons average
  attempts within each independent case instead of inflating the sample; single-run
  McNemar analysis is unchanged (`23445bb`).

### Windows CI and UTF-8 file I/O

- The test matrix now runs on `windows-latest` as well as `ubuntu-24.04`, on both
  documented Python versions. All fixture/summary/results reads and writes are
  explicitly UTF-8: the cp1251 `fixtures.json` crash from RESULTS.md footnote 20
  can no longer depend on the platform code page, and a regression test round-trips
  non-ASCII fixture text (`a4acac8`).

### Results table integrity

- `render_results.py` generates RESULTS.md rows from `summary-<label>.json`
  (`row <run-dir>`, only the model/backend prose is left as a TODO) and verifies
  every published row against its summary (`--check`): scores, percent, error and
  truncation counts, decode, cold prefill per length. Composite multi-run rows are
  reported and skipped; a missing summary link is an error. A new CI job runs the
  check on every push and pull request (`78d25e1`).

### Latency percentiles and TTFT

- Summaries and comparisons now report decode p5/p95 alongside the median and a
  TTFT figure (`median_ttft_ms`, `ttft_ms_p95`) built from the backend `prompt_ms`.
  TTFT here is prompt processing before the first token; a wall-clock TTFT would
  need streaming. Percentiles use linear interpolation and skip degenerate timing
  records, so old results files resume and compare unchanged (`9561a66`).

### Paired comparison

- `compare_quality.py` now answers whether an accuracy delta is statistically
  meaningful: when both runs' `results-<label>.jsonl` files are available, records
  are paired by case id and the report adds a McNemar p-value over the discordant
  pairs (exact binomial below 25, continuity-corrected chi-square above), a paired
  95% Wald interval for the delta, and the paired table itself. Error records and
  unmatched ids are excluded; `--no-paired` skips the analysis (`2b26fe3`).

### Quality completion budget

- New express and expanded fixtures give every scored case 4096 completion tokens,
  including reasoning. Existing pinned fixtures and results remain unchanged; prefill
  probes still generate at most one token.

### Prefill measurement

- Added three distinct cold candidates and three immediate repeat candidates per selected
  input length. Probes are stored separately from the 72/266 scored quality cases, so
  existing accuracy denominators and fixture identities stay intact.
- Probe records retain actual prompt tokens, fresh and cached token counts, backend
  prompt time, and request wall time. Summaries separate observed cold/cached rates by
  length and keep planned-pair rates when cache telemetry is absent.
- The aggregate prefill median is no longer a headline speed in summaries, comparisons
  or the published results tables. Comparison reports wall-clock input throughput and
  backend fresh-token prefill separately for each length and cache state.
- Resumed runs now accumulate active `elapsed_seconds` using per-record checkpoints;
  older result files fall back to their previous summary or recorded request durations.

### Integrity and safety fixes

- Fixture replacement now runs only after the existing-results preflight, so a rejected
  `--make-fixtures` invocation cannot leave old answers paired with new questions (`ed1e3fc`).
- Real harness profiles refuse legacy fixture files without a profile identity instead of
  guessing whether they contain express or expanded cases (`ed1e3fc`).
- `--label` separates deployment identity from model id. It permits A/B tests of two servers
  exposing the same model and rejects filename collisions before any output is opened (`ed1e3fc`).
- Empty per-endpoint API-key positions are preserved (`--api-key ',secret'`), preventing a
  key intended for one endpoint from being replicated to another (`ed1e3fc`).
- Summaries now carry identities for the full fixtures, actual recorded selection, system
  prompt, sampler flags and concurrency. `compare_quality.py` refuses incompatible
  comparisons unless `--allow-incompatible` is explicit, and quality deltas exclude
  transport failures while request accuracy remains visible separately (`ed1e3fc`).
- Completion response validation now covers the response object, message and content types;
  malformed successful HTTP responses are recorded as infrastructure errors in tolerant mode
  (`ed1e3fc`).
- `run_cases_interleaved` rejects `base_urls` or `api_keys` shorter than `models`, as it
  already did for labels. `zip()` stopped at the shortest list, so one URL for two models
  silently dropped the second from the run and left its results file empty (`deab719`).
- A single-model run with `--label` names the deployment in its progress lines, as the
  interleave already did; it used to print the model id, so two deployments of one model
  id produced indistinguishable logs (`deab719`).

## 2026-09-27

### Bug fixes

- Multiple-choice scoring no longer rejects a trailing sentence period:
  `Answer: A.` counts as `A` (`2fcd776`).
- JSON answers are compared by value: numeric strings match numbers
  (`"8229"` == `8229`) (`2fcd776`).
- Failed requests are no longer silently scored as wrong: summaries report
  `errors` and `accuracy_excluding_errors`, and error records are excluded
  from the `answer_empty` / `wrong_and_*` counters (`2fcd776`).
- Model ids containing `/` (e.g. `org/model`) no longer break output
  filenames; non-safe characters become `_` (`2fcd776`).
- HTTP status >= 400 is raised with the response body instead of being
  returned and parsed as a completion (`902bb32`).

- Markdown around the value no longer reads as a missing answer:
  `Answer: **A**`, `` Key: `K...` `` and `The answer is **42**.` scored as
  *no answer at all*, because each marker-based pattern required the value
  immediately after the separator. All three now tolerate emphasis,
  backticks and quotes; the GSM8K fallback additionally requires a digit in
  the match, since its character class also matched the lone `.` closing
  `**42**.` — which, being the last match, won and discarded the real
  number. The needle pattern keeps its mandatory colon, which is what tells
  the model's answer line apart from an echoed archive record (`a630873`).
- A response with no usable choice (`"choices": []`, or a null entry) is
  recorded as a failed request instead of raising `IndexError` from outside
  the try block, which aborted even a `tolerate_errors` run (`a630873`).
- `"message"` or `"timings"` sent as an explicit null no longer crash the
  record builder or `summarize()`: a `get()` default only covers a missing
  key, not a key present and null (`a630873`).
- `fixtures.json` gained a `profile` header and both headers are now
  enforced on read. Running the expanded harness in a directory an express
  run had created silently re-ran the 72 express cases and wrote them out
  as an expanded result; a `version` newer than the harness understands was
  likewise accepted and read as if it were known. `--make-fixtures` remains
  the way to rebuild deliberately (`a630873`).

- A run no longer discards a recorded one by accident (`155bcb3`). Without
  `--resume` the results file is opened `"w"`, so the obvious follow-up to a
  finished run — re-checking one category with `--categories` — truncated that
  run's records and overwrote its summary with the subset, silently. A run that
  would discard recorded cases now stops and names both ways forward;
  `--overwrite` is how to say "yes, replace it".

### Added

- **`--api-key`** (`b36f4a7`): bearer-token auth, from the flag or
  `$OPENAI_API_KEY`, for endpoints that require it (vLLM started with
  `--api-key`, a hosted provider, a proxy in front of llama.cpp) — previously
  untestable, though the README promised otherwise. Follows the same per-model
  rule as `--base-url`, so each side of an interleave can authenticate
  separately. The key is never written to the log, the records or the summary.
- **`--overwrite`** (`155bcb3`): replace an existing results file deliberately,
  the counterpart to the guard above.
- **Lint configuration** (`8459d6e`): `pyproject.toml` pins the ruff rules
  (E/W/F, I, UP, bugbear; `target-version = "py39"`), and CI runs them in a
  separate job on a pinned ruff version. Clearing the 52 over-long lines it
  found also removed a real test weakness bugbear caught: an
  `assertRaises(Exception)` where the code raises `RuntimeError`.
- **A/B interleave** (`902bb32`): `--model a,b --base-url u1,u2` runs both
  models over the same cases in strict alternation (case 1 → a, case 1 → b,
  case 2 → …), one request in flight at a time, so machine drift cannot
  favour one side and no run distorts the other's throughput. Per-model
  `results-*.jsonl` / `summary-*.json` files; `--resume` works per model.
- **`--concurrency N`** (`902bb32`): parallel requests for single-model
  runs. Default 1 keeps sequential semantics; records stream in completion
  order; per-case wall-clock then measures load, not latency (warned in
  the log). Not combined with multi-model mode.
- **HTTP keep-alive** (`902bb32`): connections are reused per endpoint and
  per worker thread, so a 266-case run pays the TCP handshake once; stale
  connections are dropped and reconnected on retry. Per-request timeout is
  applied to the live socket.
- **`--resume`** (`5c1b1e8`): continue an interrupted run — already-recorded
  cases are skipped, a torn final line is dropped, the summary is rebuilt
  over all records; refuses to run if the fixtures changed or with
  `--make-fixtures`.
- **`fixtures.json` version header** (`5c1b1e8`); pre-versioning bare-array
  files still load.
- **`compare_quality.py`** (`5c1b1e8`): A/B delta report from one run
  directory holding two summaries, or from two summary files/dirs; optional
  `--output` JSON.
- **`--categories` / `--limit`** (`f6d7682`): run a subset by category
  (exact name or prefix, comma-separated) and/or cap the count; a token
  matching no category is an error, so a typo cannot silently run an empty
  subset.
- **`--no-reasoning-effort` / `--no-seed`** (`b7a295c`): omit optional
  payload fields for servers that reject unknown keys (some llama.cpp /
  vLLM builds); the default payload is unchanged.
- **GitHub Actions CI** (`08c4518`): `python -m unittest discover` on every
  push to `main` and on pull requests, matrix of Python 3.9 and 3.14 (the
  documented supported range), fail-fast off.

### Changed

- **Prompt wording is now shared** (`dcd0978`): the GSM8K and
  multiple-choice instruction suffixes, and GSM8K's `#### n` answer parse, were
  copy-pasted into both entry points, so editing one copy would have moved that
  profile's cases and left the other's alone — the two harnesses would stop
  being comparable while every test still passed. `gsm8k_prompt`,
  `gsm8k_expected`, `choice_prompt` and `letter_labels` now live beside the
  scorers that consume their output, and a test builds both profiles from one
  mocked row and asserts the prompts come out identical. With dataset rows
  mocked, both profiles produce byte-identical case lists to before.
- **Test discovery is scoped to `tests/`** (`06e56ac`): the entry points match
  unittest's default `test*.py` pattern, so a bare `discover` imported both on
  every run. Harmless today, but a dataset fetch that ever moved to module level
  would reach HuggingFace from CI. CI and the README now use
  `discover -s tests -t .`, and the one test that does import them does so
  inside its mock on `get_rows`.
- Five initializations in `_process_case` that the lines below overwrite
  unconditionally were dropped (`8459d6e`); `render()` in `compare_quality.py`
  binds each pair of values once instead of calling `.get` twice per cell, with
  output verified unchanged on full, empty and partial summaries.
- **`quality_common.py`** (`30a5a09`): all shared logic — dataset fetching,
  answer extraction, scoring, HTTP layer, summarization, the per-case run
  loop, and the CLI — moved out of the two entry points, which are now thin
  wrappers (`make_cases` + profile parameters). Express records gained
  `elapsed_seconds`, `subject`, `error` and `approx_chars`; both profiles
  report the same per-category summary fields.
- CLI handling (flags, fixtures, resume, results + summary) unified in
  `quality_common.main` (`5c1b1e8`).
- The run loop, the concurrent path and the interleaved path share one
  worker (`_process_case`) and one output helper (`_emit`) (`902bb32`).
- README documents the new flags, the interleave mode, resume behaviour and
  the CI workflow.

### Tests

- 132 offline, stdlib-only `unittest` cases (grown from 20 in `2fcd776`):
  scoring, extraction, summarization, filenames, the run loop and CLI
  integration with a mocked request layer, resume, subset selection,
  payload flags, keep-alive connection reuse and error handling,
  concurrency, and strict interleave. The last 16 cover the four bugs above
  (`a630873`): markdown-wrapped answers per category, the forms that must still
  score wrong so the looser patterns cannot mask a bad answer, degenerate
  and null-bearing responses, and the fixture version/profile headers. Thirty
  more (`155bcb3`, `b36f4a7`, `dcd0978`) cover the overwrite guard, bearer-token
  auth end to end including that the key never reaches a record, and the shared
  prompt builders including that both profiles ask the same question. Sixteen
  (`ed1e3fc`) cover run identity and compatibility checks, labels, empty key positions,
  preflight ordering and response validation; five (`deab719`) cover interleave list
  lengths and label-named progress lines. Thirteen more (`2b26fe3`) cover the paired
  McNemar test, the Wald interval and the results-file pairing rules.
