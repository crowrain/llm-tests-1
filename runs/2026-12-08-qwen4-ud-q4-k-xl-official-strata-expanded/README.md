# Qwen4-35B-A3B UD-Q4_K_XL — expanded, official Strata

Полный expanded-прогон 8 декабря 2026 года на сервере .63: Ryzen 7 5700X, 121 GiB RAM, RTX 4080 SUPER 16 GiB. Официальный Strata 0.2.28 (Control 0.1.75.0, Engine 0.1.75.1 CUDA 13), максимальный контекст 262144. [Метаданные запуска](run_metadata.json).

Методика: 266 scored-заданий и 30 prefill-проб; `temperature=0`, `top_p=1`, `seed=20260926`, `reasoning_effort=medium`, concurrency 1. Harness `crowrain/llm-tests-1` revision `31b6fbe`; fixtures SHA-256: `264f93d457e08fd4522d2944813f11cf66805f2c6469ca34070566f8d5f48337`. Это один прогон, не оценка статистической устойчивости.

| Категория | Верно / всего |
|---|---:|
| GSM8K | 98 / 100 |
| ARC-Challenge | 98 / 100 |
| MMLU | 47 / 50 |
| JSON-инструкции | 11 / 12 |
| Needle 16K | 1 / 1 |
| Needle 64K | 1 / 1 |
| Needle 128K | 1 / 1 |
| Needle 180K | 1 / 1 |
| **Итого** | **258 / 266 (96.99%)** |

Ошибок API нет; ответов с усечением нет. Полностью завершённых неверных ответов: 8. Медианный decode по scored-заданиям — 148.35 ток/с. Время harness — 11:26.

| Длина | Median входных токенов | Cold prefill backend, ток/с | Повтор использовал KV-кэш |
|---|---:|---:|:---:|
| 16K | 16311 | 6016.3 | 99.98% |
| 64K | 64867 | 6278.2 | 99.99% |
| 128K | 129605 | 5915.0 | 100.00% |
| 180K/262K | 182256 | 5612.4 | 100.00% |

На каждой длине выполнены три уникальные cold-пробы и по одному повтору каждой. В итоговую скорость вошли только cold-пробы; повторы подтверждают повторное использование KV, их wall-rate не следует интерпретировать как скорость полного холодного prefill. Needle — по одному примеру на длину; набор не проверяет vision или tool calling.

Запуск: `--expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8 --spec 2 --max-context 262144 --kv-resident 32768`; vision sidecar был включён профилем, но тестовые задания текстовые.

[Фикстуры](fixtures.json) · [Ответы](results-qwen4-35b-a3b-ud-q4_k_xl-official-strata.jsonl) · [Замеры prefill](prefill-qwen4-35b-a3b-ud-q4_k_xl-official-strata.jsonl) · [Сводка](summary-qwen4-35b-a3b-ud-q4_k_xl-official-strata.json) · [Метаданные](run_metadata.json)
