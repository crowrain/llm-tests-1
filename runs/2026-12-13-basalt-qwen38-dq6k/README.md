# Basalt Qwen3.8 FN NVFP4 DQ6_K — 2× RTX 5070 Ti, peer, ctx 262144

Run date: 2026-12-13  
Endpoint model id: `Qwen3.8-FN-NVFP4-DQ6K-Basalt`  
Harness revision: [`0cd16dc`](https://github.com/crowrain/llm-tests-1/commit/0cd16dc76c421cfaa496b14300bc38e356e815ad)

This report records one run of each quality profile and the streaming throughput profile. The profiles use pinned fixtures and deterministic request settings. No results from other runs are included.

## Results

| Profile | Result | Accuracy | Median decode speed | Median TTFT | Duration |
|---|---:|---:|---:|---:|---:|
| Capabilities | 36 / 36 | 100% | 114.2 tok/s | 440.6 ms | 2:08 |
| Mini-RULER context | 16 / 16 | 100% | 142.9 tok/s | 19.35 s | 7:20 |
| HumanEval + MBPP + MATH-500 | 1,087 / 1,164 | 93.38% | 115.6 tok/s | 648 ms | 2:30:31 |

All 1,164 coding/math cases returned a scorable response, with no request errors. Three answers were truncated; 77 answers were incorrect, including those three truncated answers.

### Capabilities

| Capability | Correct |
|---|---:|
| JSON instruction following | 12 / 12 |
| JSON Schema constrained output | 12 / 12 |
| Tool calling | 12 / 12 |

### Coding and math

| Dataset | Correct |
|---|---:|
| HumanEval | 159 / 164 (96.95%) |
| MBPP | 471 / 500 (94.20%) |
| MATH-500 | 457 / 500 (91.40%) |

### Mini-RULER

All 16 cases passed: single needle, multiple needles, distractor, and archive aggregation at approximately 16K, 64K, 128K, and 250K tokens. The median TTFT across these long-context cases was 19.35 s.

### Streaming throughput

This unscored workload used 12 requests in each phase, 256/4,096/16,384-character prompts, a 256-token completion limit, and streaming. It includes a sequential phase and a four-client load phase. These measurements describe this run only.

| Phase | Requests/s | Aggregate output | p50 latency | Backend decode p50 | Wall-clock decode p50 | Reached output limit |
|---|---:|---:|---:|---:|---:|---:|
| Sequential | 0.349 | 82.23 tok/s | 2.78 s | 126.8 tok/s | 130.8 tok/s | 5 / 12 |
| 4-client load | 0.278 | 66.36 tok/s | 12.94 s | 151.1 tok/s | 31.9 tok/s | 7 / 12 |

All throughput requests completed without API errors. Hitting the short completion limit is expected and is not an accuracy score.

## Test configuration

- Model: `Basalt Qwen3.8 FN NVFP4 DQ6_K (2x RTX 5070 Ti, GPU1 primary, peer, ctx 262144)`
- Served model id: `Qwen3.8-FN-NVFP4-DQ6K-Basalt`
- Hardware: 2 × NVIDIA GeForce RTX 5070 Ti, 16,303 MiB each; GPU order `1,0`, peer mode
- Driver: NVIDIA 615.71.09; server OS: Ubuntu 26.04.1 LTS
- Basalt source: v0.7.3, the latest official release checked before the run
- Maximum context: 262,144 tokens; KV cache: int8
- Quality request settings: temperature 0, top_p 1, seed 20260926, reasoning effort `medium`, concurrency 1, repeat 1
- Throughput request settings: same sampling settings, streaming enabled, load concurrency 4
- Benchmark code: `test_quality_benchmarks_1.py` executes generated Python in a child process as described in the repository's [coding and MATH-500 notes](https://github.com/crowrain/llm-tests-1#coding-and-math-500). The evaluator is not a security sandbox.

The coding/math JSONL contains 1,164 records matching the summary. Endpoint credentials and the server's private address are not included.

## Published artifacts

One summary JSON per profile and `run_metadata.json` are included. The summaries contain aggregate and per-category scores, timings, run IDs, and fixture identity. Raw per-case responses and fixture copies are not included; the pinned tests are in the repository root.

- [`summary-capabilities.json`](summary-capabilities.json)
- [`summary-context.json`](summary-context.json)
- [`summary-benchmarks.json`](summary-benchmarks.json)
- [`summary-throughput.json`](summary-throughput.json)
- [`run_metadata.json`](run_metadata.json)

## Reproduction

Set `OPENAI_API_KEY` in the environment to the endpoint key and replace the endpoint URL if needed:

```bash
python3 test_quality_capabilities_1.py --model Qwen3.8-FN-NVFP4-DQ6K-Basalt \
  --base-url http://<server>:8080 --output-dir runs/capabilities
python3 test_quality_context_1.py --model Qwen3.8-FN-NVFP4-DQ6K-Basalt \
  --base-url http://<server>:8080 --output-dir runs/context
python3 test_quality_benchmarks_1.py --model Qwen3.8-FN-NVFP4-DQ6K-Basalt \
  --base-url http://<server>:8080 --output-dir runs/benchmarks
python3 test_throughput_1.py --model Qwen3.8-FN-NVFP4-DQ6K-Basalt \
  --base-url http://<server>:8080 --output-dir runs/throughput \
  --concurrency 4 --streaming
```
