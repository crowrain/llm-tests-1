# Qwen4-35B-A3B Ciru MASTERCLASS v6.1 — expanded, Loom

Полный expanded-прогон 13 декабря 2026 года (Europe/Moscow) на Strix Halo / Minisforum MS-S1 MAX: Ubuntu 26.04.1 LTS, Ryzen AI MAX+ 395, 128 ГБ общей памяти, Radeon 8060S (`gfx1151`). Использован CIRU MASTERCLASS v6.1 через Loom 0.3.0, профиль DFlash2, заявленный предел контекста 1 048 576. RX 9070 XT не участвовала. [Метаданные](run_metadata.json).

Методика: 266 заданий, `temperature=0`, `top_p=1`, `seed=20260926`, `reasoning_effort=medium`, concurrency 1; фикстуры те же, что в прогоне Gufo от 2026-12-06. Один прогон, не статистическая оценка устойчивости. Запросы отправлялись напрямую в локальный Loom endpoint CIRU; в ходе этого замера маршрут llama-swap не проходил корректно.

| Категория | Верно / всего |
|---|---:|
| GSM8K | 97 / 100 |
| ARC-Challenge | 98 / 100 |
| MMLU | 48 / 50 |
| JSON-инструкции | 12 / 12 |
| Needle 16K / 64K / 128K / 180K | 4 / 4 |
| **Итого** | **259 / 266 (97,37%)** |

Ошибок API и усечённых ответов нет; семь ответов неверны. Needle-набор содержит по одному примеру на длину: все четыре пройдены, но это не доказывает общую надёжность поиска на длинном контексте. Набор текстовый: он не оценивает vision и tool calling. Harness не получил от Loom backend token-per-second timings, поэтому `median_decode_tps` в summary не указан.

| Длина | Токенов во входе, медиана | Cold prefill end-to-end, ток/с |
|---|---:|---:|
| 16K | 16311 | 3718,9 |
| 64K | 64867 | 3634,1 |
| 128K | 129605 | 3569,3 |
| 180K | 182256 | 3541,7 |

Для каждой длины выполнено три cold-запроса и три повтора; скорость cold рассчитана harness как входные токены / wall time. Повторы на 16K–180K подтвердили переиспользование более 99,9% токенов KV-кэша; их wall time не следует трактовать как скорость полного префилла.


## Потоковый decode throughput (отдельный замер)

После expanded-прогона выполнено по три потоковых запроса на каждом размере контекста через профиль llama-swap `Ciru-MASTERCLASS-Qwen4-35B-A3B-DFlash2-1M`, проксирующий тот же Loom 0.3.0 + DFlash2 на Radeon 8060S. Каждый запрос сгенерировал 256 токенов до лимита (`finish_reason=length`). Скорость рассчитана как число completion-токенов, делённое на интервал от первого streaming output (reasoning или content) до последнего delta. Это end-to-end клиентский decode, не backend timing Loom; в него входит задержка HTTP/streaming маршрута.

| Контекст | Фактический input, токенов | Decode E2E, медиана ток/с (3 повтора) | Диапазон, ток/с |
|---|---:|---:|---:|
| 16K | 16280 | 131,1 | 107,2–131,6 |
| 64K | 64300 | 136,3 | 132,2–150,6 |
| 128K | 128322 | 125,1 | 118,9–157,2 |
| 180K | 180392 | 120,7 | 114,7–139,5 |

Сырые данные: [decode-stream-ciru-masterclass-v61.jsonl](decode-stream-ciru-masterclass-v61.jsonl). Отдельно измеренный cold prefill end-to-end приведён выше; backend prefill/decode timings Loom не предоставил.

[Фикстуры](fixtures.json) · [Ответы](results-ciru-masterclass-v61.jsonl) · [Замеры prefill](prefill-ciru-masterclass-v61.jsonl) · [Сводка](summary-ciru-masterclass-v61.json)
