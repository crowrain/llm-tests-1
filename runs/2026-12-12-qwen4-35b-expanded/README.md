# Qwen4-35B-A3B NVFP4 and MXFP8 — expanded, Capy Flash and Basalt

Expanded quality runs on 12 December 2026 on server .42: Ubuntu 26.04.1 LTS, AMD Ryzen 9 5900X (12 cores / 24 threads), 125 GiB RAM, 2 × NVIDIA GeForce RTX 5070 Ti (16 GiB each), driver 615.71.09. Both Basalt profiles used GPU1 only; Capy Flash used tensor parallelism across devices 1,0. Each profile was tested sequentially with maximum context 262144. See [run metadata](run_metadata.json).

The harness is [crowrain/llm-tests-1](https://github.com/crowrain/llm-tests-1), revision 446a74a4da588c2e300f98f4a0d668cf1c7c79a4. The expanded profile scored 266 cases: 100 GSM8K, 100 ARC-Challenge, 50 MMLU, 12 JSON instruction cases, and one needle each at 16K, 64K, 128K, and 180K. It also ran 30 prefill probes (three unique cold prompts and their repeats at each input length). All runs used the same fixtures (fixtures_sha256: 264f93d457e08fd4522d2944813f11cf66805f2c6469ca34070566f8d5f48337), temperature=0, top_p=1, seed=20260926, reasoning_effort=medium, concurrency 1, and one repeat.

## Quality

| Category | Capy Flash NVFP4 | Basalt NVFP4 | Basalt MXFP8 |
|---|---:|---:|---:|
| GSM8K | 96 / 100 | 97 / 100 | 97 / 100 |
| ARC-Challenge | 98 / 100 | 98 / 100 | 98 / 100 |
| MMLU | 49 / 50 | 47 / 50 | 48 / 50 |
| JSON instructions | 12 / 12 | 12 / 12 | 12 / 12 |
| Needle 16K / 64K / 128K / 180K | 4 / 4 | 4 / 4 | 4 / 4 |
| **Total** | **259 / 266 (97.37%)** | **258 / 266 (96.99%)** | **259 / 266 (97.37%)** |

There were no request errors or truncated answers. Pairwise case-level comparisons found no statistically significant quality difference: McNemar p = 1.0 in all three pairs, and each 95% confidence interval for the accuracy delta includes zero. This is a single run per profile; the four needle cases are a limited long-context retrieval check, not a broad long-context quality evaluation.

## Decode and cold prefill

Decode is the median backend-reported rate across scored requests. Needle decode is shown separately because each length has one scored request. Cold prefill is the backend-reported fresh-token rate; each length has three cold samples. The last bucket uses the ~182K-token fixture in the configured 262144 context.

| Profile | Median decode, all cases (tok/s) | Needle decode 16K / 64K / 128K / 180K (tok/s) |
|---|---:|---:|
| Capy Flash NVFP4, TP2 | 403.2 | 470.3 / 412.7 / 462.6 / 474.5 |
| Basalt NVFP4, GPU1 | 386.9 | 235.4 / 171.0 / 168.4 / 173.9 |
| Basalt MXFP8, GPU1 | 200.5 | 110.8 / 106.1 / 103.3 / 110.7 |

| Input length | Capy Flash NVFP4 (tok/s) | Basalt NVFP4 (tok/s) | Basalt MXFP8 (tok/s) |
|---|---:|---:|---:|
| 16K | 5,476.6 | 16,183.9 | 7,654.4 |
| 64K | 5,413.6 | 16,015.2 | 9,632.3 |
| 128K | 5,322.0 | 15,507.0 | 10,450.8 |
| 180K / 262K | 5,252.0 | 15,372.6 | 10,390.2 |

The Capy Flash run had no measured cold sample in the under-512-token bucket because all six requests were classified as cached; this does not affect the long-input cold prefill results above.

## Profiles and artifacts

Capy Flash was v0.17.5, profile 35b-a3b, NVFP4 weights, TP2 on devices 1,0, max context 262144. Basalt was v0.7.3; its NVFP4 and MXFP8 weight profiles both used GPU1, int8 KV, expert-cache=auto, prefill=auto, and max context 262144.

Harness elapsed time was 7:37 for Capy Flash, 4:39 for Basalt NVFP4, and 8:59 for Basalt MXFP8. These are individual runs and should not be read as a repeatability estimate.

[Fixtures](fixtures.json) · [Capy answers](results-capy-flash-qwen4-nvfp4.jsonl) · [Capy prefill](prefill-capy-flash-qwen4-nvfp4.jsonl) · [Capy summary](summary-capy-flash-qwen4-nvfp4.json) · [Basalt NVFP4 answers](results-basalt-qwen4-nvfp4.jsonl) · [Basalt NVFP4 prefill](prefill-basalt-qwen4-nvfp4.jsonl) · [Basalt NVFP4 summary](summary-basalt-qwen4-nvfp4.json) · [Basalt MXFP8 answers](results-basalt-qwen4-mxfp8.jsonl) · [Basalt MXFP8 prefill](prefill-basalt-qwen4-mxfp8.jsonl) · [Basalt MXFP8 summary](summary-basalt-qwen4-mxfp8.json)

[Compare Capy vs Basalt NVFP4](compare-capy-vs-nvfp4.json) · [Compare Capy vs Basalt MXFP8](compare-capy-vs-mxfp8.json) · [Compare Basalt NVFP4 vs MXFP8](compare-nvfp4-vs-mxfp8.json)
