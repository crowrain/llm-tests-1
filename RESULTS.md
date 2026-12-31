# Результаты тестов

Здесь собраны прогоны профиля **expanded**: 266 одинаковых заданий (100 GSM8K,
100 ARC-Challenge, 50 MMLU, 12 заданий на JSON и 4 поиска в длинном контексте).
Все запуски используют один набор заданий, `temperature=0`, `seed=20260926`,
`reasoning_effort=medium` и concurrency 1. Процент верных ответов считается от
всех 266 заданий, включая ошибки сервера и усечённые ответы. Для старых прогонов
без трёх повторений prefill на каждой длине общая медиана prefill не используется
как показатель sustained throughput; в новых прогонах cold prefill приводится
отдельно по длинам, cached-замеры сохранены в JSONL.

[Результаты новых профилей](RESULTS-BASALT-QWEN4-2026-12-13.md): Capabilities, Mini-RULER, HumanEval/MBPP/MATH-500 и потоковая производительность.

## Ryzen 9 5900X + дискретные NVIDIA GPU

Тестовый хост `a5900x-rtx4080`: **AMD Ryzen 9 5900X**, 12 ядер / 24 потока,
максимальная частота по данным ОС — 4,95 ГГц. Установлено 128 ГБ системной памяти
(Linux сообщает 125 ГиБ) и 8 ГБ swap. В опубликованных прогонах использовались
отдельные PCIe-карты с собственной VRAM: **GeForce RTX 4080 SUPER 16 ГБ**
(16 376 МиБ), **2× GeForce RTX 5060 Ti 16 ГБ** (по 16 311 МиБ) и **2× GeForce RTX 5070 Ti 16 ГБ** (по 16 303 МиБ в прогонах 2026-12-12); драйвер NVIDIA
595.91.07 в прежних прогонах и 615.71.09 в прогонах Basalt 2026-11-02 и Qwen4 2026-12-12. На 2026-10-14 на хосте установлены только две RTX 5060 Ti. В каждом
запуске использовалось указанное в колонке GPU сочетание; общий объём VRAM нельзя
считать единым пулом без поддержки со стороны backend.

| Дата | Модель и квант | Использование GPU / backend | Верно | GSM8K | ARC | MMLU | JSON | Контекст | Ошибки / усечения | Decode backend, ток/с | Cold prefill backend, ток/с (16K / 64K / 128K / 180K) | Время | Сводка |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 2026-12-27 | Muse Glimmer 1.5 30B **NVFP4** | 2× RTX 5070 Ti; Basalt 0.11.0, split, GPU1 primary, DFlash 16, KV int8, контекст 524k | 🟩 259/266 (97,37%) | 🟩 97/100 | 🟩 97/100 | 🟩 49/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟩 0 | 229,65 | 6591,5 / 4904,3 / 3667,2 / 3034,8 | 13:01 | [отчёт](runs/muse-glimmer-nvfp4-expanded-20261227/README.md) · [JSON](runs/muse-glimmer-nvfp4-expanded-20261227/summary-muse-glimmer-nvfp4.json) · [prefill](runs/muse-glimmer-nvfp4-expanded-20261227/prefill-muse-glimmer-nvfp4.jsonl) |
| 2026-12-26 | Mistral 5 Nano **MXFP4** | 2× RTX 5070 Ti; Basalt 0.11.0, tensor, GPU1 primary, P2P, MTP spec 4, KV int8, контекст 524k | 🟩 256/266 (96,24%) | 🟩 96/100 | 🟩 96/100 | 🟩 48/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟩 0 | 342,75 | 3712,0 / 8123,4 / 8408,4 / 8098,2 | 7:32 | [JSON](runs/mistral5-tensor-expanded-20261226/summary-Mistral-5-Nano-Basalt-Tensor.json) · [prefill](runs/mistral5-tensor-expanded-20261226/prefill-Mistral-5-Nano-Basalt-Tensor.jsonl) · [ответы](runs/mistral5-tensor-expanded-20261226/results-Mistral-5-Nano-Basalt-Tensor.jsonl) |
| 2026-12-12 | Qwen4-35B-A3B **NVFP4** | 2× RTX 5070 Ti; Capy Flash 0.17.5, TP2, MTP, KV int8, контекст 262k | 🟩 259/266 (97,37%) | 🟩 96/100 | 🟩 98/100 | 🟩 49/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟩 0 | 403,2 | 5476,6 / 5413,6 / 5322,0 / 5252,0 | 7:37 | [отчёт](runs/2026-12-12-qwen4-35b-expanded/README.md) · [JSON](runs/2026-12-12-qwen4-35b-expanded/summary-capy-flash-qwen4-nvfp4.json) · [prefill](runs/2026-12-12-qwen4-35b-expanded/prefill-capy-flash-qwen4-nvfp4.jsonl) |
| 2026-12-12 | Qwen4-35B-A3B **NVFP4** | RTX 5070 Ti GPU1; Basalt 0.7.3, KV int8, контекст 262k | 🟩 258/266 (96,99%) | 🟩 97/100 | 🟩 98/100 | 🟩 47/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟩 0 | 386,9 | 16183,9 / 16015,2 / 15507,0 / 15372,6 | 4:39 | [отчёт](runs/2026-12-12-qwen4-35b-expanded/README.md) · [JSON](runs/2026-12-12-qwen4-35b-expanded/summary-basalt-qwen4-nvfp4.json) · [prefill](runs/2026-12-12-qwen4-35b-expanded/prefill-basalt-qwen4-nvfp4.jsonl) |
| 2026-12-12 | Qwen4-35B-A3B **MXFP8** | RTX 5070 Ti GPU1; Basalt 0.7.3, KV int8, контекст 262k | 🟩 259/266 (97,37%) | 🟩 97/100 | 🟩 98/100 | 🟩 48/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟩 0 | 200,5 | 7654,4 / 9632,3 / 10450,8 / 10390,2 | 8:59 | [отчёт](runs/2026-12-12-qwen4-35b-expanded/README.md) · [JSON](runs/2026-12-12-qwen4-35b-expanded/summary-basalt-qwen4-mxfp8.json) · [prefill](runs/2026-12-12-qwen4-35b-expanded/prefill-basalt-qwen4-mxfp8.jsonl) |
| 2026-11-02 | Qwen3.8 Flash-Next **GSQ-RCO IQ3_S** | 2× RTX 5060 Ti; Basalt с локальным патчем prompt split, GPU 1 основная, KV int8, контекст 262k | 🟩 260/266 (97,74%) | 🟩 98/100 | 🟩 97/100 | 🟩 49/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟩 0 | 150,2 | 2337,8 / 3160,3 / 3334,8 / 3237,5 | 20:00 | [отчёт](runs/2026-11-02-basalt-split-expanded/README.md) · [JSON](runs/2026-11-02-basalt-split-expanded/summary-basalt-split.json) · [prefill](runs/2026-11-02-basalt-split-expanded/prefill-basalt-split.jsonl) |
| 2026-10-14 | Qwen3.8 Flash-Next **NVFP4 GPTQ** | 2× RTX 5060 Ti; Strata NVFP4, GPU 1 основная + GPU 0 кэш экспертов, KV int8 с 32K в VRAM, контекст 262k | 🟩 259/266 (97,37%)²¹ | 🟩 97/100 | 🟩 97/100 | 🟩 49/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟩 0 | 70,2 | 1595,0 / 1997,8 / 1913,6 / 1855,7 | 40:44 | [отчёт](runs/2026-10-14-strata-nvfp4-256k-kv32k-expanded/README.md) · [JSON](runs/2026-10-14-strata-nvfp4-256k-kv32k-expanded/summary-strata-nvfp4-5060ti2-256k-kv32k.json) · [prefill](runs/2026-10-14-strata-nvfp4-256k-kv32k-expanded/prefill-strata-nvfp4-5060ti2-256k-kv32k.jsonl) |
| 2026-09-27 / 2026-09-30 | Qwen3.8 27B **NVFP4** | 2× RTX 5060 Ti; NInfer TP2, MTP | 🟩 258/266 (96,99%)¹² | 🟩 96/100 | 🟩 97/100 | 🟩 49/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟩 2¹² | 95,1 | 2512,3 / 1897,5 / 1424,0 / 1183,4¹⁰ | 37:30¹⁰ | [полный тест](runs/2026-09-27-qwen38-ninfer-expanded/summary-qwen38-ninfer-nvfp4-tp2-2x5060ti.json) · [повтор MMLU](runs/2026-09-30-qwen38-ninfer-nvfp4-mmlu-4096/summary-qwen38-ninfer-nvfp4-mmlu-4096.json) · [prefill](runs/2026-09-27-qwen38-ninfer-expanded/prefill-qwen38-ninfer-nvfp4-tp2-2x5060ti.jsonl) |
| 2026-09-27 | Qwen3.8 27B **Q8_0 GGUF** | RTX 4080 SUPER + 2× RTX 5060 Ti; llama.cpp, MTP, tensor split | 🟩 243/266 (91,35%) | 🟩 96/100 | 🟩 97/100 | 🟨 34/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟥 18 | 81,2 | нет данных | 31:59 | [JSON](runs/2026-09-27-qwen38-q8-expanded/summary-qwen38-27b-q8-vision-mtp-tensor.json) |
| 2026-09-30 | Qwen3.6 35B-A3B UD **Q4_K_M** | RTX 4080 SUPER + 2× RTX 5060 Ti; llama.cpp, MoE, MTP | 🟩 244/266 (91,73%)¹ | 🟩 94/100 | 🟩 95/100 | 🟨 40/50 | 🟩 11/12 | 🟩 4/4 | 🟩 0 / 🟥 15 | 184,1 | 4482,5 / 3880,8 / 3220,8 / 2814,3 | 40:09 | [JSON](runs/2026-09-30-qwen36-q4km-expanded-4096/summary-qwen36-35b-a3b-q4km-moe-mtp-4096.json) · [prefill](runs/2026-09-30-qwen36-q4km-expanded-4096/prefill-qwen36-35b-a3b-q4km-moe-mtp-4096.jsonl) |
| 2026-09-27 | Qwen3.8 27B **GSQ-RCO IQ3_S** | RTX 4080 SUPER; llama.cpp, MTP | 🟨 239/266 (89,85%)² | 🟩 96/100 | 🟩 97/100 | 🟨 33/50 | 🟩 12/12 | 🟥 1/4 | 🟨 3 / 🟥 19 | 93,3 | нет данных | 20:19 | [JSON](runs/2026-09-27-qwen38-gsq-rco-expanded/summary-qwen38-27b-gsq-rco-iq3s-mtp-4080super.json) |
| 2026-09-27 | Qwen3.8 Flash-Next 125B-A6B **Q4_K_XL** | RTX 4080 SUPER + 2× RTX 5060 Ti; llama.cpp, MoE, MTP, CPU offload | 🟩 246/266 (92,48%)³ | 🟩 97/100 | 🟩 96/100 | 🟨 38/50 | 🟩 11/12 | 🟩 4/4 | 🟨 2 / 🟥 11 | 30,6 | нет данных | 1:36:49 | [JSON](runs/2026-09-27-qwen38-flashnext-expanded/summary-qwen38-flashnext-125b-q4kxl-moe-mtp-cpuoffload.json) |
| 2026-09-30 | Qwen3.8-Flash-Next **IQ3_XXS** | RTX 4080 SUPER only; Strata, MoE, MTP, контекст 262k | 🟩 260/266 (97,74%) | 🟩 98/100 | 🟩 98/100 | 🟩 48/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟩 0 | 92,1 | 1111,2 / 1125,0 / 1109,7 / 1073,9 | 51:20⁹ | [JSON](runs/2026-09-30-qwen38-flashnext-iq3xxs-strata-4096/summary-qwen38-flashnext-iq3xxs-strata-4096.json) · [prefill](runs/2026-09-30-qwen38-flashnext-iq3xxs-strata-4096/prefill-qwen38-flashnext-iq3xxs-strata-4096.jsonl) |
| 2026-10-01 | Qwen3.8-Flash-Next **IQ3_XXS** | 2× RTX 5060 Ti; Strata, MoE, MTP, контекст 262k | 🟩 259/266 (97,37%)¹⁶ | 🟩 97/100 | 🟩 98/100 | 🟩 48/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟩 0 | 88,7 | 2007,2 / 2759,4 / 2862,0 / 2778,0 | 30:03 | [JSON](runs/2026-10-01-qwen38-flashnext-iq3xxs-strata-2x5060ti-4096/summary-qwen38-flashnext-iq3xxs-strata-2x5060ti-4096.json) · [prefill](runs/2026-10-01-qwen38-flashnext-iq3xxs-strata-2x5060ti-4096/prefill-qwen38-flashnext-iq3xxs-strata-2x5060ti-4096.jsonl) |
| 2026-09-30 | Qwen3.6 35B-A3B Uncensored **Q4_K_M** | RTX 4080 SUPER + 2× RTX 5060 Ti; llama.cpp, MoE, MTP | 🟩 249/266 (93,61%) | 🟩 96/100 | 🟩 95/100 | 🟨 43/50 | 🟨 11/12 | 🟩 4/4 | 🟥 0 / 🟥 9 | 140,4 | 6021,6 / 5537,0 / 4688,1 / 4155,4 | 43:55¹³ | [JSON](runs/2026-09-30-qwen36-uncensored-q4km-4096/summary-qwen36-35b-uncensored-q4km-4080-2x5060ti-4096.json) · [prefill](runs/2026-09-30-qwen36-uncensored-q4km-4096/prefill-qwen36-35b-uncensored-q4km-4080-2x5060ti-4096.jsonl) |
| 2026-10-01 | Qwen3.8 27B **GSQ-RCO IQ3_S** | RTX 4080 SUPER only; llama.cpp, MTP, контекст 49 152 | 🟩 257/266 (96,62%)¹⁴ | 🟩 98/100 | 🟩 97/100 | 🟩 49/50 | 🟩 12/12 | 🟥 1/4 | 🟨 3 / 🟩 0 | 93,1 | 1589,3 / — / — / — | 27:24 | [JSON](runs/2026-10-01-qwen38-gsq-rco-iq3s-4096/summary-qwen38-27b-gsq-rco-iq3s-mtp-4080super-4096.json) · [prefill](runs/2026-10-01-qwen38-gsq-rco-iq3s-4096/prefill-qwen38-27b-gsq-rco-iq3s-mtp-4080super-4096.jsonl) |
| 2026-10-01 | Qwen3.8 27B OneDev **Q5_K_XL** | RTX 4080 SUPER + 2× RTX 5060 Ti; llama.cpp | 🟩 257/266 (96,62%) | 🟩 98/100 | 🟩 97/100 | 🟨 48/50 | 🟨 10/12 | 🟩 4/4 | 🟩 0 / 🟨 1 | 52,6 | 1494,2 / 1302,1 / 1080,6 / 944,6 | 1:00:11 | [JSON](runs/2026-10-01-qwen38-onedev-q5kxl-4096/summary-qwen38-27b-onedev-q5kxl-4096.json) · [prefill](runs/2026-10-01-qwen38-onedev-q5kxl-4096/prefill-qwen38-27b-onedev-q5kxl-4096.jsonl) |
| 2026-10-01 | Qwen3.8 27B **Q8_0** (vision, MTP, tensor) | RTX 4080 SUPER + 2× RTX 5060 Ti; llama.cpp | 🟩 260/266 (97,74%) | 🟩 97/100 | 🟩 98/100 | 🟩 49/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟨 1 | 80,1 | 1210,2 / 1065,7 / 897,1 / 793,4 | 57:35 | [JSON](runs/2026-10-01-qwen38-q8-expanded-4096/summary-qwen38-27b-q8-vision-mtp-tensor-4096.json) · [prefill](runs/2026-10-01-qwen38-q8-expanded-4096/prefill-qwen38-27b-q8-vision-mtp-tensor-4096.jsonl) |
| 2026-10-01 | Qwen3.8 27B **Q5_K_XL** (vision, MTP) | RTX 4080 SUPER + 2× RTX 5060 Ti; llama.cpp | 🟩 261/266 (98,12%) | 🟩 98/100 | 🟩 98/100 | 🟩 49/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟩 0 | 94,1 | 1134,0 / 1013,3 / 858,9 / 763,9 | 54:25 | [JSON](runs/2026-10-01-qwen38-q5kxl-vision-4096/summary-qwen38-27b-q5kxl-vision-mtp-4096.json) · [prefill](runs/2026-10-01-qwen38-q5kxl-vision-4096/prefill-qwen38-27b-q5kxl-vision-mtp-4096.jsonl) |
| 2026-10-01 | Qwen3.8 27B Uncensored **Q6_K** (vision, MTP) | RTX 4080 SUPER + 2× RTX 5060 Ti; llama.cpp | 🟩 259/266 (97,37%) | 🟩 96/100 | 🟩 98/100 | 🟩 49/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟨 2 | 92,5 | 1088,7 / 969,7 / 828,2 / 738,7 | 57:33 | [JSON](runs/2026-10-01-qwen38-q6k-uncensored-4096/summary-qwen38-27b-uncensored-q6k-vision-mtp-4096.json) · [prefill](runs/2026-10-01-qwen38-q6k-uncensored-4096/prefill-qwen38-27b-uncensored-q6k-vision-mtp-4096.jsonl) |
| 2026-10-01 | Qwen3.8 Flash-Next 125B-A6B **Q4_K_XL** (MoE, MTP, CPU offload) | RTX 4080 SUPER + 2× RTX 5060 Ti; llama.cpp | 🟩 256/266 (96,24%)¹⁵ | 🟩 97/100 | 🟩 97/100 | 🟨 46/50 | 🟩 12/12 | 🟩 4/4 | 🟨 2 / 🟩 0 | 30,8 | 238,0 / 220,4 / 204,7 / 194,0 | 3:16:19 | [JSON](runs/2026-10-01-qwen38-flashnext-q4kxl-4096/summary-qwen38-flashnext-125b-q4kxl-cpuoffload-4096.json) · [prefill](runs/2026-10-01-qwen38-flashnext-q4kxl-4096/prefill-qwen38-flashnext-125b-q4kxl-cpuoffload-4096.jsonl) |
| 2026-10-03 | Qwen3.8 27B **EXL3 3.00 bpw** (MTP) | RTX 4080 SUPER only; ExLlamaV3 / TabbyAPI, MTP, контекст 98 304 | 🟩 257/266 (96,62%)¹⁷ | 🟩 96/100 | 🟩 98/100 | 🟩 49/50 | 🟩 12/12 | 🟥 2/4 | 🟨 2 / 🟨 1 | 99,3 | 1746,3 / 1419,7 / — / —¹⁷ | 26:15 | [JSON](runs/2026-10-03-qwen38-exl3-3bpw-expanded-4096/summary-qwen38-exl3-3bpw.json) · [prefill](runs/2026-10-03-qwen38-exl3-3bpw-expanded-4096/prefill-qwen38-exl3-3bpw.jsonl) |
### Повторная оценка MMLU: Qwen3.8 27B NVFP4

Оценка MMLU в строке выше заменена результатом отдельного прогона 50 вопросов с
`max_tokens=4096`. Его медиана decode — 88,7 ток/с; короткий prefill-пробник
(62 токена) показал 458,6 ток/с cold и 7102,0 ток/с cached. Cached-скорость
отражает повтор из кэша и не сопоставима с обработкой нового текста.

| Категория | Результат | Усечено / пусто | Сводка | Prefill |
|---|---:|---:|---|---|
| MMLU, 2026-09-30 | 🟩 49/50 (98%) | 🟩 0 / 0 | [JSON](runs/2026-09-30-qwen38-ninfer-nvfp4-mmlu-4096/summary-qwen38-ninfer-nvfp4-mmlu-4096.json) | [62 токена](runs/2026-09-30-qwen38-ninfer-nvfp4-mmlu-4096/prefill-qwen38-ninfer-nvfp4-mmlu-4096.jsonl) |

## Ryzen 7 5700X + RTX 4080 SUPER (Windows)

Тестовый хост `5700X-ARC380`: **AMD Ryzen 7 5700X**, 8 ядер / 16 потоков. Установлено
64 ГБ системной памяти (Windows сообщает 63,9 ГиБ); ОС — Windows 11 Pro. Графический
ускоритель — **GeForce RTX 4080 SUPER 16 ГБ** (16 376 МиБ), PCIe 4.0 x16; драйвер
NVIDIA 610.88.

| Дата | Модель и квант | Использование GPU / backend | Верно | GSM8K | ARC | MMLU | JSON | Контекст | Ошибки / усечения | Decode backend, ток/с | Cold prefill backend, ток/с (16K / 64K / 128K / 180K) | Время | Сводка |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 2026-10-11 | Qwen3.8-Flash-Next **IQ3_XXS** | RTX 4080 SUPER; Strata 0.1.43, MoE, MTP, KV int8, контекст 262k | 🟩 260/266 (97,74%)²⁰ | 🟩 97/100 | 🟩 98/100 | 🟩 49/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟩 0 | 88,5 | 3464,6 / 3472,6 / 3354,4 / 3241,2 | 27:52 | [JSON](runs/2026-10-11-strata-iq3xxs-expanded/summary-strata-iq3xxs-4080s.json) · [prefill](runs/2026-10-11-strata-iq3xxs-expanded/prefill-strata-iq3xxs-4080s.jsonl) |

## Ryzen 7 5700X + RTX 4080 SUPER (Ubuntu Linux)

Хост `x5700-rtx4080s`: **AMD Ryzen 7 5700X**, 8 ядер / 16 потоков, 121 ГиБ RAM. Ускоритель — **GeForce RTX 4080 SUPER 16 ГБ** (16 376 МиБ), драйвер NVIDIA 595.99.02 в ноябрьских прогонах и 620.70.10 в прогоне Qwen4; ОС Ubuntu 26.04.1 LTS.

| Дата | Модель и квант | Использование GPU / backend | Верно | GSM8K | ARC | MMLU | JSON | Контекст | Ошибки / усечения | Decode backend, ток/с | Cold prefill backend, ток/с (16K / 64K / 128K / 180K) | Время | Сводка |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 2026-12-08 | Qwen4-35B-A3B **UD-Q4_K_XL (official Strata)** | RTX 4080 SUPER; Strata 0.2.28, CUDA 13, MTP, KV int8 (32K resident), prefill 4096, контекст 262k | 🟩 258/266 (96,99%)²⁵ | 🟩 98/100 | 🟩 98/100 | 🟩 47/50 | 🟨 11/12 | 🟩 4/4 | 🟩 0 / 🟩 0 | 148,4 | 6016,3 / 6278,2 / 5915,0 / 5612,4 | 11:26 | [отчёт](runs/2026-12-08-qwen4-ud-q4-k-xl-official-strata-expanded/README.md) · [JSON](runs/2026-12-08-qwen4-ud-q4-k-xl-official-strata-expanded/summary-qwen4-35b-a3b-ud-q4_k_xl-official-strata.json) · [prefill](runs/2026-12-08-qwen4-ud-q4-k-xl-official-strata-expanded/prefill-qwen4-35b-a3b-ud-q4_k_xl-official-strata.jsonl) |
| 2026-12-07 | Qwen3.8 Flash-Next **UD-IQ4_XS (Unsloth)** | RTX 4080 SUPER; Strata Terminal 0.1.56 / Engine 0.1.73 CUDA 13, MTP, KV int8 (32K resident), контекст 262k | 🟩 259/266 (97,37%) | 🟩 98/100 | 🟩 97/100 | 🟩 48/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟩 0 | 62.5 | 3285.2 / 4508.9 / 4381.9 / 4323.0 | 35:39 | [отчёт](runs/2026-12-07-qwen38-flashnext-ud-iq4-xs-strata-expanded/README.md) · [JSON](runs/2026-12-07-qwen38-flashnext-ud-iq4-xs-strata-expanded/summary-qwen3.8-flash-next-ud-iq4_xs.json) · [prefill](runs/2026-12-07-qwen38-flashnext-ud-iq4-xs-strata-expanded/prefill-qwen3.8-flash-next-ud-iq4_xs.jsonl) |
| 2026-12-05 | Qwen4-35B-A3B **UD-Q4_K_XL** | RTX 4080 SUPER; PolyStrata 0.1.66, CUDA 13, MTP, контекст 262k | 🟩 258/266 (96,99%) | 🟩 97/100 | 🟩 98/100 | 🟩 47/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟩 0 | 181.5 | 2674.0 / 2745.9 / 2598.1 / 2474.3 | 16:41 | [отчёт](runs/2026-12-05-qwen4-polystrata-expanded/README.md) · [JSON](runs/2026-12-05-qwen4-polystrata-expanded/summary-qwen4-35b-a3b-ud-q4_k_xl.json) · [prefill](runs/2026-12-05-qwen4-polystrata-expanded/prefill-qwen4-35b-a3b-ud-q4_k_xl.jsonl) |
| 2026-11-04 | Qwen3.8 Flash-Next **GSQ-RCO IQ3_S** | RTX 4080 SUPER; Strata 0.2.10, CUDA, MTP, KV int8 (32K resident), контекст 262k | 🟩 261/266 (98,12%)²² | 🟩 98/100 | 🟩 98/100 | 🟩 49/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟩 0 | 103.5 | 3348.3 / 3258.0 / 3162.9 / 3055.5 | 28:09 | [отчёт](runs/2026-11-04-strata-iq3s-linux-expanded/README.md) · [JSON](runs/2026-11-04-strata-iq3s-linux-expanded/summary-strata-iq3s-linux.json) · [prefill](runs/2026-11-04-strata-iq3s-linux-expanded/prefill-strata-iq3s-linux.jsonl) |
| 2026-11-04 | Qwen3.8 Flash-Next **GSQ-RCO IQ3_S** | RTX 4080 SUPER; Strata 0.2.10, CUDA, MTP, gpu-unlock 2.0.0, KV int8 (32K resident), контекст 262k | 🟩 260/266 (97,74%) | 🟩 98/100 | 🟨 97/100 | 🟩 49/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟩 0 | 102.4 | 3579.3 / 3484.5 / 3350.3 / 3230.4 | 26:07 | [отчёт](runs/2026-11-04-strata-iq3s-linux-gpu-unlock-expanded/README.md) · [JSON](runs/2026-11-04-strata-iq3s-linux-gpu-unlock-expanded/summary-strata-iq3s-linux-gpu-unlock.json) · [prefill](runs/2026-11-04-strata-iq3s-linux-gpu-unlock-expanded/prefill-strata-iq3s-linux-gpu-unlock.jsonl) |

## MS-S1 MAX — Ryzen AI MAX+ 395 / Radeon 8060S

Хост `MS-S1 MAX` на базе **AMD Ryzen AI MAX+ 395**: 16 ядер / 32 потока,
встроенная в SoC графика **Radeon 8060S** (Strix Halo). ОС видит 124 ГиБ
системной памяти (номинально 128 ГБ) и 8 ГБ swap. Дискретной видеокарты в этой
платформе нет: CPU и встроенная GPU используют общий пул памяти, поэтому указанная
ёмкость RAM не является отдельной VRAM и распределяется между системой и ускорителем.
В таблице приведены использованные движки и специальные режимы каждого запуска.

| Дата | Модель и квант | Backend / режим | Верно | GSM8K | ARC | MMLU | JSON | Контекст | Ошибки / усечения | Decode backend, ток/с | Cold prefill backend, ток/с (16K / 64K / 128K / 180K) | Время | Сводка |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 2026-12-31 | NemoChonk Nano 95B-A7B **UD-Q4_K_XL** | Gufo 0.45.0 ROCm; Radeon 8060S, MTP, контекст 131 072 | 🟩 254/266 (95,49%) | 🟩 97/100 | 🟩 96/100 | 🟩 47/50 | 🟩 11/12 | 🟨 3/4 | 🟨 1 / 🟨 1 | 94,8 | 2232,4 / 2257,4 / 2156,7 / — | 19:31 | [отчёт](runs/2026-12-31-nemochonk-nano-gufo-expanded/README.md) · [JSON](runs/2026-12-31-nemochonk-nano-gufo-expanded/summary-Gufo-NemoChonk-Nano-95B-A7B-UD-Q4_K_XL-128k.json) · [prefill](runs/2026-12-31-nemochonk-nano-gufo-expanded/prefill-Gufo-NemoChonk-Nano-95B-A7B-UD-Q4_K_XL-128k.jsonl) |
| 2026-12-14 | Qwen4-35B-A3B **HT4** | Halogen 0.23.4 ROCm; Radeon 8060S, MTP, vision tower, контекст 262k | 🟩 257/266 (96,62%) | 🟩 97/100 | 🟩 98/100 | 🟩 46/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟩 0 | 129,9 | 3610,8 / 3469,6 / 3150,9 / 3061,0 | 16:31 | [отчёт](runs/2026-12-14-halogen-qwen4-35b-a3b-expanded/README.md) · [JSON](runs/2026-12-14-halogen-qwen4-35b-a3b-expanded/summary-halogen-Qwen4-35B-A3B.json) · [8k–124k](runs/2026-12-14-halogen-qwen4-35b-a3b-expanded/context-speed-8k-124k.jsonl) |
| 2026-12-13 | Qwen4-35B-A3B **Ciru MASTERCLASS v6.1** | Loom 0.3.0 + DFlash2; Radeon 8060S, контекст 1 048 576 | 🟩 259/266 (97,37%) | 🟩 97/100 | 🟩 98/100 | 🟩 48/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟩 0 | backend: нет данных; E2E: 131,1 / 136,3 / 125,1 / 120,7²⁶ | backend: нет данных; E2E: 3718,9 / 3634,1 / 3569,3 / 3541,7²⁶ | 13:16 | [отчёт](runs/2026-12-13-ciru-masterclass-expanded/README.md) · [JSON](runs/2026-12-13-ciru-masterclass-expanded/summary-ciru-masterclass-v61.json) · [prefill](runs/2026-12-13-ciru-masterclass-expanded/prefill-ciru-masterclass-v61.jsonl) · [decode E2E](runs/2026-12-13-ciru-masterclass-expanded/decode-stream-ciru-masterclass-v61.jsonl) |
| 2026-12-06 | Qwen4-35B-A3B **UD-Q4_K_XL** | Gufo 0.40.0 ROCm; Radeon 8060S, MTP, контекст 262k | 🟩 257/266 (96,62%)²³ | 🟩 97/100 | 🟩 98/100 | 🟩 47/50 | 🟩 11/12 | 🟩 4/4 | 🟩 0 / 🟨 1 | 98,7 | 2804,7 / 2794,6 / 2671,2 / 2583,1 | 20:11 | [отчёт](runs/2026-12-06-gufo-qwen4-expanded/README.md) · [JSON](runs/2026-12-06-gufo-qwen4-expanded/summary-gufo-qwen4-35b-a3b-ud-q4-k-xl-mtp-256k.json) · [prefill](runs/2026-12-06-gufo-qwen4-expanded/prefill-gufo-qwen4-35b-a3b-ud-q4-k-xl-mtp-256k.jsonl) |
| 2026-09-27 | Ornith-1.5 35B-A3B **ROCmFP4 STRIX_LEAN** | llama.cpp ROCm | 🟩 241/266 (90,60%)⁴ | 🟩 93/100 | 🟩 97/100 | 🟨 39/50 | 🟩 12/12 | 🟥 0/4 | 🟩 0 / 🟥 14 | 70,7 | нет данных | 34:39 | [JSON](runs/2026-09-27-ornith-strix-expanded/summary-ornith-1.5-35b-a3b-rocmfp4-strix-lean.json) |
| 2026-09-27–28 | DeepSeek V4 Flash 0731 **IQ3_XXS** | Vulkan + DSpark, Q8_0 KV, контекст 262k | 🟩 252/266 (94,74%)⁵ | 🟩 93/100 | 🟩 97/100 | 🟩 46/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟨 8 | 28,4 | нет данных | 49:30 | [JSON](runs/2026-09-27-deepseek-v4-flash-expanded/summary-deepseek-v4-flash-0731-iq3xxs-vulkan-dspark.json) |
| 2026-09-28 | Qwen3.8 27B **Q4_K_XL** | Gufo + DFlash2, контекст 262k | 🟩 242/266 (90,98%)⁶ | 🟩 97/100 | 🟩 97/100 | 🟨 32/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟥 18 | 44,7 | нет данных | 58:28 | [JSON](runs/2026-09-28-qwen38-q4xl-gufo-expanded/summary-qwen38-27b-q4xl-gufo-dflash2.json) |
| 2026-10-04 | Qwen3.8 27B **Q4_K_XL** | Gufo 0.6.0 + DFlash2, контекст 262k | 🟩 242/266 (90,98%)¹⁸ | 🟩 97/100 | 🟩 97/100 | 🟨 32/50 | 🟩 12/12 | 🟩 4/4 | 🟩 0 / 🟥 18 | 44,6 | 549,9 / 458,9 / 377,7 / 328,9 | 1:53:38 | [JSON](runs/2026-10-04-gufo-v060-expanded/summary-gufo-v060-qwen38-27b-q4xl-dflash2.json) · [prefill](runs/2026-10-04-gufo-v060-expanded/prefill-gufo-v060-qwen38-27b-q4xl-dflash2.jsonl) |
| 2026-10-05 | Qwen3.8 Flash Next **HGN v2** | Halogen 0.16.2, нативный HGN, контекст 262k | 🟩 256/266 (96,24%)¹⁹ | 🟩 98/100 | 🟩 97/100 | 🟩 46/50 | 🟩 11/12 | 🟩 4/4 | 🟩 0 / 🟨 3 | 52,2 | 1 758,5 / 1 659,5 / 1 618,7 / 1 579,6 | 36:06 | [JSON](runs/2026-10-05-qwen38-flashnext-halogen-hgn-v2-expanded/summary-halogen-v0162-hgn-v2.json) · [prefill](runs/2026-10-05-qwen38-flashnext-halogen-hgn-v2-expanded/prefill-halogen-v0162-hgn-v2.jsonl) |
| 2026-09-29 | Qwen3.8 Flash Next **IQ4 XS** | Halogen 0.12.0, MTP | 🟩 250/266 (93,98%)⁷ | 🟩 98/100 | 🟩 97/100 | 🟨 40/50 | 🟩 11/12 | 🟩 4/4 | 🟩 0 / 🟨 8 | 33,9 | нет данных | 39:30 | [JSON](runs/2026-09-29-qwen38-flashnext-halogen-expanded/summary-qwen38-flashnext-iq4xs-halogen.json) |
| 2026-09-29 | Ling 3.0 Flash **Q5_K_M** | llama.cpp ROCm; контекст 196608, flash attention отключён | 🟨 237/266 (89,10%)⁸ | 🟩 93/100 | 🟩 92/100 | 🟨 41/50 | 🟥 8/12 | 🟨 3/4 | 🟨 1 / 🟥 21 | 32,4 | нет данных | 1:40:15 | [JSON](runs/2026-09-29-ling30-flash-q5km-expanded/summary-ling30-flash-q5km.json) |

**Цветовая шкала:** 🟩 90–100%, 🟨 75–<90%, 🟥 <75% правильных ответов. Для
ошибок и усечений шкала обратная: 🟩 0, 🟨 1–8, 🟥 больше 8 случаев.
Decode — медиана из backend `timings`, кроме отдельно помеченных E2E замеров CIRU; cold prefill backend указывается отдельно
по каждой длине в новой колонке, в токенах в секунду; «нет данных» означает, что
для старого прогона таких измерений не сохранено. «Контекст» — число правильных
ответов в поисковых заданиях на 16k, 64k, 128k и 180k токенов. В столбце
«Ошибки / усечения» указаны ответы с ошибкой сервера и завершившиеся усечением;
оба типа считаются неверными в общем результате. Сравниваются полные конфигурации
инференса, поэтому строки не изолируют влияние одного только кванта. Скорость и
время оставлены без цветовой оценки: они зависят от размера модели и платформы.

¹ Обновлённый прогон Qwen3.6 выполнен с `max_tokens=4096`: 15 ответов усечены,
14 из них пустые (10 MMLU, 3 ARC, 2 GSM8K); ошибок запросов нет, ещё 7 ответов
неверны при завершённой генерации. Все четыре задания длинного контекста пройдены.
Холодный backend prefill — 4482,5 ток/с на 16k, 3880,8 на 64k, 3220,8 на 128k и
2814,3 на 182k. Короткие `<512` пробы классифицированы как mixed, поэтому cold rate
для этой длины не приводится. Время 40:09 включает scored-часть и 30 prefill-проб.

² У IQ3_S задан контекст 49 152 токена: запросы на 64k, 128k и 180k завершились
ошибкой. ³ У Flash-Next два запроса MMLU вернули HTTP 502. ⁴ У Ornith все четыре
поиска в длинном контексте получили неверный ответ; на 16k ответ был усечён. ⁵ У
DeepSeek восемь ответов завершились по лимиту генерации без итогового текста.
⁶ У Qwen3.8 Q4 XL усечено 18 ответов, 17 из них в MMLU; длинный контекст пройден 4/4.
⁷ У Qwen3.8 Flash Next восемь ответов MMLU усечены; ошибок сервера не было.
⁸ У Ling Flash усечён 21 ответ, 19 остались пустыми. Запрос с контекстом 180k
завершился HTTP 502 после повторных попыток; запросы на 16k, 64k и 128k прошли.
⁹ Обновлённый прогон Strata выполнен с `max_tokens=4096`; усечений, пустых ответов
и ошибок нет, шесть ответов завершены, но неверны. Лимит контекста — 262 144 токена;
задания 16k, 64k, 128k и 180k пройдены. Сводка schema v2 включает 30 отдельных
cold/cached prefill-проб: cold backend — 1111,2 ток/с на 16k, 1125,0 на 64k, 1109,7
на 128k и 1073,9 на 182k. Время включает scored-часть и эти пробы.
¹⁰ Для NInfer NVFP4 scored-ответы из прогона 2026-09-27 не пересчитывались; 30
prefill-проб проведены 2026-09-30 (по три cold и cached на длину, все без ошибок).
Время — сумма активного времени обеих частей; prefill-замеры — cold backend rates.
¹¹ Prefill здесь измерен отдельным коротким 62-токенным пробником; cached-скорость
не характеризует обработку нового текста и не сопоставима с cold prefill.
¹² Для NVFP4 общий счёт и количество усечений пересчитаны с заменой только MMLU
результата на повтор от 2026-09-30 (`max_tokens=4096`); результаты GSM8K, ARC, JSON и
длинного контекста взяты из полного прогона 2026-09-27. Сводки обоих прогонов связаны
в таблице. Decode, длинные prefill-пробы и время относятся к полному прогону.
¹³ У Qwen3.6 Uncensored девять ответов усечены, все девять пустые; ошибок запросов нет.
Время включает scored-часть и 30 prefill-проб.
¹⁴ Профиль GSQ-RCO ограничен контекстом 49 152 токена: задания 64k, 128k и 180k
вернули HTTP 400 из-за превышения контекста. Поэтому prefill измерен только на 16k;
длинный контекст пройден 1/4.
¹⁵ У Flash-Next два вопроса MMLU завершились HTTP 502; прочие задания и все четыре
длинных контекста завершились без ошибок. Decode и prefill приведены для режима
CPU offload; prefill на 180k соответствует фактически обработанным 182 244 токенам.
¹⁶ Для Strata на 2× RTX 5060 Ti все 266 ответов получены без HTTP-ошибок и усечений;
все четыре needle-запроса (до 182 244 токенов) пройдены. Выполнены 30 отдельных
cold/cached prefill-проб; приведены cold backend rates. Контекст профиля — 262 144.
¹⁷ Профиль EXL3 ограничен контекстом 98 304 токена (`max_seq_len` TabbyAPI): задания на 128k и 180k вернули HTTP 400 из-за превышения контекста, поэтому длинный контекст пройден 2/4, а prefill измерен только на 16k и 64k; на 128k и 180k все шесть проб на длину завершились ошибкой. Без этих двух ошибок точность — 97,35% (257/264). Усечён один ответ GSM8K (лимит 4096 токенов). Задания и их выбор совпадают с остальными прогонами профиля (`fixtures_sha256` одинаков). Время включает scored-часть и 30 prefill-проб. На коротких пробах `<512` повтор не набрал 50% переиспользованного кэша, поэтому `cached` для этой длины не приводится.
¹⁸ Повторный прогон на Gufo 0.6.0 использует те же закреплённые 266 заданий, что и
строка от 2026-09-28. Все четыре needle-запроса пройдены; выполнены 30 cold/cached
prefill-проб без ошибок. Приведены cold backend rates для фактически обработанных
16k, 64k, 128k и 182k токенов.
¹⁹ Прогон Halogen 0.16.2 использует родной checkpoint HGN v2 и те же закреплённые
266 заданий и 30 cold/cached prefill-проб, что и прогон Gufo 0.6.0. Все четыре
needle-запроса пройдены; cold backend rates приведены для 16k, 64k, 128k и 182k
фактически обработанных токенов.
²⁰ Прогон Strata 0.1.43 на хосте `5700X-ARC380` использует те же закреплённые 266
заданий и 30 prefill-проб, что и прогоны Strata от 2026-09-30 и 2026-10-01
(`fixtures_sha256`, `probe_sha256` и системный промпт совпадают). Все 266 ответов
получены без HTTP-ошибок и усечений, шесть ответов завершены, но неверны; все четыре
needle-запроса (до 182 244 токенов) пройдены. Контекст — 262 144 токена, KV int8
целиком в VRAM (KV streaming выключен); установщик Strata оценивал потребность профиля
в ~70 ГБ RAM при 64 ГБ на хосте. Приведены cold backend rates; время включает
scored-часть и 30 prefill-проб. На Windows харнесс запускался с `PYTHONUTF8=1`: без
него запись `fixtures.json` падает на кодировке cp1251.

²¹ Прогон Strata NVFP4 на двух RTX 5060 Ti использует те же закреплённые 266 заданий,
системный промпт и 30 prefill-проб, что и прогон Strata IQ3_XXS от 2026-10-11.
Заданы `--max-context 262144 --kv int8 --kv-resident 32768`; остальной KV размещён
в закреплённой RAM. Все запросы завершились без ошибок и усечений; четыре поиска
в длинном контексте пройдены вплоть до фактических 182 224 токенов. Полные 262 144
токена не проверялись. В колонке приведены cold backend rates, а время включает
266 заданий и 30 отдельных prefill-проб. Версия Strata NVFP4: `2392100`.

## Как добавить результат

1. Сохранить `summary-<label>.json` в `runs/<дата>-<имя>/` и проверить, что его
   `run_identity` совпадает с остальными сводками профиля. Для другого набора
   или профиля создать отдельный раздел, чтобы не смешивать несопоставимые числа.
2. Сгенерировать строку таблицы из сводки:

   ```bash
   python3 render_results.py row runs/<дата>-<имя>
   ```

   Все числовые ячейки (счёт, проценты, категории, ошибки, decode, cold prefill
   по длинам, время) заполняются из JSON; остаётся заменить TODO-заглушки на
   точную модель с квантом и реально использованный backend / режим и добавить
   строку в таблицу соответствующей аппаратной платформы. Всегда публиковать
   prefill вместе с decode: отдельно указывать cold backend prefill в ток/с по
   длинам 16k, 64k, 128k и 180k (или фактически измеренным длинам, если
   конфигурация использует другой набор). Не подменять эти значения общей
   медианой для разных длин; если замеров нет, явно указать «нет данных».
3. Если есть ошибки, усечения или ограничения контекста, кратко пояснить их под
   таблицами. Подробности запуска можно хранить рядом со сводкой.
4. Проверить, что таблица не разошлась со сводками (эта же проверка входит в CI):

   ```bash
   python3 render_results.py --check
   ```

   Проверяются счёт и процент верных, категории, ошибки/усечения, decode и cold
   prefill по длинам. Составные строки, объединяющие несколько прогонов (как
   NVFP4 с повтором MMLU), пропускаются и проверяются вручную.

[Подробнее о четырёх конфигурациях Qwen3.8](runs/2026-09-27-qwen38-expanded/README.md) ·
[Код теста](test_quality_expanded_1.py)

²² Прогон Strata 0.2.10 на Ubuntu 26.04.1, Ryzen 7 5700X и RTX 4080 SUPER использует тот же набор из 266 заданий, probe fixtures и system prompt, что опубликованный прогон 2026-11-02 (SHA-256 совпадают). MTP включён, контекст 262144, KV int8 с 32768 resident-токенами и PLE I/O в RAM. Все запросы завершились без HTTP-ошибок и усечений; пять ответов неверны, все четыре needle-задания пройдены вплоть до 182244 токенов. Выполнены 30 cold/cached prefill-проб; приведены cold backend rates. Время включает 266 заданий и prefill-пробы.

²³ Полный прогон Gufo 0.40.0 использует те же 266 фикстур, probe-набор и системный промпт, что прогон Qwen4 от 2026-12-05; хэши совпадают. Ошибок запросов нет, один ответ GSM8K усечён, ещё восемь завершённых ответов неверны. Все четыре needle-задания пройдены (по одному на длину). Выполнены 30 cold/cached prefill-проб; приведены cold backend rates. Время включает 266 заданий и эти пробы. Тест использовал Radeon 8060S (`gfx1151`), без RX 9070 XT.

²⁴ Прогон Strata на Ubuntu 26.04.1 использовал 266 заданий и 30 prefill-проб; все запросы завершились без HTTP-ошибок и усечений, семь ответов завершились неверно. Все четыре needle-задания пройдены вплоть до 182244 входных токенов. MTP включён, контекст 262144, KV int8 с 32768 resident-токенами, PLE I/O в RAM. В таблице приведены cold backend prefill; повторы попали в KV-кэш и не считаются cold throughput. Набор не проверяет vision или tool calling.

²⁵ Прогон official Strata 0.2.28 на Ubuntu 26.04.1, Ryzen 7 5700X и RTX 4080 SUPER использует 266 заданий и 30 prefill-проб. Ошибок API и усечений нет, восемь завершённых ответов неверны. Все четыре needle-задания пройдены вплоть до 182256 входных токенов. MTP включён, контекст 262144, KV int8 с 32768 resident-токенами, prefill 4096. В таблице приведены cold backend prefill; повторы использовали KV-кэш. Набор не проверяет vision или tool calling.


²⁶ В expanded-прогоне Loom не вернул backend timings. Decode E2E измерен отдельно тремя потоковыми запросами по 256 выходных токенов на длину; фактические входы — 16280 / 64300 / 128322 / 180392 токенов, медианы decode — 131,1 / 136,3 / 125,1 / 120,7 ток/с. Cold prefill E2E из expanded-прогона — 3718,9 / 3634,1 / 3569,3 / 3541,7 ток/с. Эти клиентские wall-time значения включают streaming/API overhead и напрямую не сопоставимы с backend timings других строк. [Сырые decode-замеры](runs/2026-12-13-ciru-masterclass-expanded/decode-stream-ciru-masterclass-v61.jsonl).
