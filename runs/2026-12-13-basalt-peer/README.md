# Basalt Qwen4 35B A3B NVFP4 — 2× RTX 5070 Ti, peer, ctx 262144

Run date: 2026-12-13  
Endpoint model id: `Qwen4-35B-A3B-NVFP4-Basalt-Peer`  
Harness revision: [`0cd16dc`](https://github.com/crowrain/llm-tests-1/commit/0cd16dc76c421cfaa496b14300bc38e356e815ad)

This page records one run of each new quality profile and the unscored streaming throughput profile. The quality suites use their pinned fixtures and deterministic request settings. No results from other runs are included.

## Results

| Profile | Result | Accuracy | Median decode speed | Median TTFT |
|---|---:|---:|---:|---:|
| Capabilities | 36 / 36 | 100% | 497.4 tok/s | 83.9 ms |
| Mini-RULER context | 16 / 16 | 100% | 473.3 tok/s | 6.01 s |
| HumanEval + MBPP + MATH-500 | 1,062 / 1,164 | 91.24% | 558.95 tok/s | 103 ms |

All 1,164 coding/math cases returned a scorable response: there were no request errors, empty answers, or truncated completions. The 102 incorrect answers are scored failures, not endpoint failures.

### Capabilities

| Capability | Correct |
|---|---:|
| JSON instruction following | 12 / 12 |
| JSON Schema constrained output | 12 / 12 |
| Tool calling | 12 / 12 |

### Coding and math

| Dataset | Correct |
|---|---:|
| HumanEval | 153 / 164 (93.29%) |
| MBPP | 473 / 500 (94.60%) |
| MATH-500 | 436 / 500 (87.20%) |

### Mini-RULER

All 16 cases passed: single needle, multiple needles, distractor, and archive aggregation at approximately 16K, 64K, 128K, and 250K tokens. The median TTFT across these long-context cases was 6.01 s (p95 13.93 s).

### Streaming throughput

This is an unscored workload using 12 requests in each phase, 256/4,096/16,384-character prompts, 256 completion tokens, and streaming. It includes a sequential phase and a four-client load phase. These measurements describe this run only.

| Phase | Requests/s | Aggregate output | p50 latency | Backend decode p50 | Wall-clock decode p50 |
|---|---:|---:|---:|---:|---:|
| Sequential | 1.177 | 284.7 tok/s | 0.834 s | 348.7 tok/s | 375.9 tok/s |
| 4-client load | 0.896 | 219.4 tok/s | 4.00 s | 377.7 tok/s | 103.5 tok/s |

The throughput fixture intentionally uses a short completion budget; 8/12 sequential and 9/12 load responses reached that limit. Throughput output is not an accuracy score.

## Test configuration

- Model: `Basalt Qwen4 35B A3B NVFP4 (2x RTX 5070 Ti, GPU1 primary, peer, ctx 262144)`
- Served model id: `Qwen4-35B-A3B-NVFP4-Basalt-Peer`
- Hardware: 2 × NVIDIA GeForce RTX 5070 Ti, 16,303 MiB each; driver 615.71.09
- Server OS: Ubuntu 26.04.1 LTS; Basalt runtime source tree: v0.7.3
- Endpoint: OpenAI-compatible API on the server; credentials are not included in this report
- Quality request settings: temperature 0, top_p 1, seed 20260926, reasoning effort `medium`, concurrency 1, repeat 1
- Throughput request settings: same sampling settings, streaming enabled, load concurrency 4
- Benchmark code: `test_quality_benchmarks_1.py` executes generated Python in a child process as described in the repository's [coding and MATH-500 notes](https://github.com/crowrain/llm-tests-1#coding-and-math-500). The evaluator is not a security sandbox.

The coding/math results come from a clean full run. The JSONL contains 1,164 valid records with 1,164 unique case IDs, matching the summary.

## Published artifacts

The repository includes one summary JSON per profile and `run_metadata.json`. The summaries report aggregate and per-category scores, timing distributions, run IDs, and fixture identity. Raw per-case responses and fixture copies are not included on this page; the test harness and pinned test definitions are in the repository root.

- [`summary-capabilities.json`](summary-capabilities.json)
- [`summary-context.json`](summary-context.json)
- [`summary-benchmarks.json`](summary-benchmarks.json)
- [`summary-throughput.json`](summary-throughput.json)
- [`run_metadata.json`](run_metadata.json)

## Reproduction

From the repository root, set `OPENAI_API_KEY` in the environment to the endpoint key, then run each profile into its own output directory. Replace the endpoint URL if needed:

```bash
python3 test_quality_capabilities_1.py --model Qwen4-35B-A3B-NVFP4-Basalt-Peer \
  --base-url http://<server>:8080 --output-dir runs/capabilities
python3 test_quality_context_1.py --model Qwen4-35B-A3B-NVFP4-Basalt-Peer \
  --base-url http://<server>:8080 --output-dir runs/context
python3 test_quality_benchmarks_1.py --model Qwen4-35B-A3B-NVFP4-Basalt-Peer \
  --base-url http://<server>:8080 --output-dir runs/benchmarks
python3 test_throughput_1.py --model Qwen4-35B-A3B-NVFP4-Basalt-Peer \
  --base-url http://<server>:8080 --output-dir runs/throughput \
  --concurrency 4 --streaming
```
