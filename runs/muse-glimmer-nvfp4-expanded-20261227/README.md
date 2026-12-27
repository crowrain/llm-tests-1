# Muse Glimmer 1.5 30B NVFP4 — Basalt

Expanded, 2026-12-27. Ryzen 9 5900X, 128 ГБ RAM, 2× RTX 5070 Ti 16 ГБ, GPU1 primary, split, Basalt 0.11.0, INT8 KV, DFlash 16, контекст 524288.

| Верно | GSM8K | ARC | MMLU | JSON | Контекст | Ошибки / усечения | Decode, ток/с |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 259/266 (97,37%) | 97/100 | 97/100 | 49/50 | 12/12 | 4/4 | 0 / 0 | 229,65 |

Cold prefill backend, ток/с, для 16K / 64K / 128K / 180K по категориям методики — 6591,5 / 4904,3 / 3667,2 / 3034,8. Последняя фикстура фактически около 146 тыс. токенов по токенизатору Muse. По три повтора каждой пробы, отдельно cold и cached.

Параметры запросов temperature=0, top_p=1, seed=20260926, reasoning_effort=medium, concurrency=1. Время 13:01 с учётом проб. Новых Xid за время прогона не обнаружено.

[JSON](summary-muse-glimmer-nvfp4.json) · [Prefill](prefill-muse-glimmer-nvfp4.jsonl)
