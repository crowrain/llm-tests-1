# Методика бенчмарка LLM и инструкция по запуску

Этот репозиторий содержит воспроизводимые тесты качества и производительности для
OpenAI-совместимых inference endpoint: llama.cpp / llama-swap, vLLM, NInfer и других серверов,
поддерживающих `/v1/chat/completions`.

Основной вопрос методики: **какой из двух деплоев на одних и тех же заданиях отвечает лучше и
работает быстрее?** Под деплоем понимается не только модель, но и конкретная комбинация backend,
квантования, оборудования и настроек запуска.

[Английское README](README.md) · [Опубликованные результаты](RESULTS.md) · [История изменений](CHANGELOG.md)

## 1. Основные принципы

Методика построена вокруг шести правил.

1. **Одинаковая работа для всех участников.** Внешние датасеты закрепляются по версии выборки и
   смещению, локальные задания генерируются детерминированно. Готовые задания сохраняются в
   `fixtures.json` и повторно используются всеми моделями.
2. **Одинаковая политика запросов.** По умолчанию отправляются `temperature=0`, `top_p=1`,
   `seed=20260926` и `reasoning_effort="medium"`; лимит токенов берётся из задания. При A/B-сравнении
   проверяется идентичность fixtures, выборки, системного промпта и параметров запроса.
3. **Качество и инфраструктура разделены.** Ошибка HTTP или ответ без пригодного `choice` — это не
   неправильный ответ модели. Такие случаи учитываются отдельно.
4. **Усечение не смешивается с неправильным ответом.** Исчерпание лимита completion tokens видно в
   каждой записи и в сводке. По желанию выполняется один повтор с удвоенным бюджетом.
5. **Нет данных — значит, нет вывода.** Отсутствующая телеметрия остаётся `null` или обозначается
   `—`. Число токенов не вычисляется по длине текста, а пропущенные streaming-метрики не заменяются
   предположениями.
6. **Все результаты можно проверить.** Исходные ответы, ошибки, usage, timings и параметры прогона
   сохраняются в JSONL/JSON. Сводка не является единственным свидетельством результата.

Температура и seed уменьшают случайность, но не гарантируют побитовую детерминированность serving
stack. Для оценки стабильности вердиктов предусмотрен режим `--repeat N`.

## 2. Профили тестирования

| Профиль | Задания | Назначение | Лимит completion tokens | Поведение после неудачного запроса |
|---|---|---|---:|---|
| `test_quality_express_1.py` | 72 | Быстрое сравнение GSM8K, ARC-Challenge и JSON | 4 096 | Прогон останавливается |
| `test_quality_expanded_1.py` | 266 | Основная оценка: GSM8K, ARC, MMLU, JSON и длинный контекст | 4 096 | Ошибка записывается, прогон продолжается |
| `test_quality_capabilities_1.py` | 36 | Свободный JSON, JSON Schema и автоматический выбор инструмента | 4 096 | Ошибка записывается |
| `test_quality_benchmarks_1.py` | 1 164 | Полные HumanEval, MBPP и MATH-500 | 8 192 | Ошибка записывается |
| `test_quality_context_1.py` | 16 | Детерминированный mini-RULER на четырёх длинах | 4 096 | Ошибка записывается |
| `test_throughput_1.py` | 12 по умолчанию | Неоценённый baseline/load замер производительности | 256 по умолчанию | Ошибка фиксируется в телеметрии |

Для транспортных сбоев предусмотрено до трёх попыток. Таймаут запроса по умолчанию: 900 секунд для
express и capabilities, 1 800 — для expanded и context, 1 200 — для benchmarks. Throughput использует
900 секунд. При `--retry-truncated` исходный и повторный запрос вместе могут потребовать до шести HTTP-
попыток, но лимит completion tokens удваивается только один раз.

Состав качественных профилей:

- **Express:** 30 GSM8K, 30 ARC-Challenge и 12 JSON-заданий.
- **Expanded:** 100 GSM8K, 100 ARC-Challenge, 50 MMLU из пяти предметных областей, 12 JSON и
  четыре поисковых архива на 16K / 64K / 128K / 180K токенов.
- **Capabilities:** двенадцать одинаковых JSON-заданий в свободной форме и со strict JSON Schema,
  затем двенадцать заданий на tool calling.
- **Benchmarks:** HumanEval — 164, MBPP — 500, MATH-500 — 500 заданий.
- **Context:** single needle, multi-needle, near-label distractors и aggregation на 16K / 64K /
  128K / приблизительно 250K токенов.

Профили независимы: изменение одного набора не меняет задним числом исторические результаты другого.
Общие модули отвечают за prompts, HTTP, извлечение ответов, скоринг, run loop и сводки, поэтому логика
не дублируется между entry points.

### Дополнительные prefill-пробы

После scored-заданий express и expanded выполняют отдельные запросы для измерения prefill. Для каждой
длины используются три разных prompt, каждый отправляется дважды подряд. Второй запрос является
кандидатом на попадание в кэш, но называется cached только при подтверждении серверными счётчиками.

Полный expanded добавляет 30 таких запросов; express — шесть. Пробы всегда последовательные, даже
если scored-часть запущена с `--concurrency`. Capabilities, benchmarks и context prefill-проб не
добавляют.

## 3. Как оценивается качество

### 3.1 Защитное извлечение ответа

Скорер учитывает реальные особенности reasoning-моделей и форматирование ответов:

- удаляет reasoning до последнего закрывающего `</think>` или поддерживаемого аналогичного тега;
- считает незакрытый reasoning признаком отсутствия финального ответа;
- ищет brace-balanced JSON-объекты с учётом строк и экранирования, а не просто берёт текст от первой
  `{` до последней `}`;
- понимает Markdown-обёртки, кавычки, backticks и подчёркивания вокруг ответа;
- сравнивает числа по значению: `6.00` эквивалентно `6`, `1/2` — `0.5`;
- принимает буквенные и цифровые ключи вариантов ARC;
- для GSM8K сначала проверяет маркер `#### n`, затем явный ответ и только потом число в конце текста.

### 3.2 JSON Schema и tool calling

В capabilities одинаковые JSON-задания позволяют напрямую сравнить свободную генерацию и constrained
output. Схемы хранятся в fixtures.

Для tool calling требуется ровно один вызов ожидаемой функции с точно совпадающими аргументами.
Аргументы дополнительно проверяются по JSON Schema функции. В отличие от свободного JSON, числовые
строки здесь не преобразуются автоматически в числа. Валидный вызов с `content: null` считается
ответом, а не пустым completion.

### 3.3 HumanEval, MBPP и MATH-500

HumanEval и MBPP оцениваются выполнением кода и скрытыми тестами. Reference solutions и полные тесты
не включаются в prompt модели. HumanEval принимает полную функцию или продолжение starter code; MBPP
показывает модели до трёх публичных asserts, но проверяет полный `test_list` и `challenge_test_list`.

MATH-500 требует финальный `\boxed{...}`. Сравнение нормализует распространённые LaTeX-формы и
вычисляет ограниченный арифметический AST. Это не полная компьютерная алгебра: разные записи
алгебраически эквивалентных символьных выражений могут дать ложный отрицательный результат.

### 3.4 Длинный контекст

Классические needle-архивы и mini-RULER создаются локально и детерминированно. Метки записей
вычисляются через SHA-256 из соли, размера архива и индекса, а не образуют арифметическую
последовательность: модель должна найти запись, а не вычислить ответ по соседним меткам.

Mini-RULER дополнительно проверяет порядок нескольких иголок, устойчивость к похожим decoy-меткам и
агрегацию пяти чисел в точный JSON `{"sum": ..., "count": 5}`. Названия длин приблизительны и не
являются гарантией конкретного числа токенов для любого tokenizer.

### 3.5 Ошибки, пустые ответы и усечения

В expanded, capabilities, benchmarks и context инфраструктурная ошибка сохраняется с полем `error`.
Наряду с обычной accuracy сводка содержит `accuracy_excluding_errors`. Для A/B-анализа качества
используется последняя, но исходная accuracy и количество ошибок остаются видимыми.

Отдельно сохраняются `finish_reason`, `truncated`, `answer_empty`, `wrong_and_truncated` и
`wrong_and_complete`. Это позволяет отличить слабый ответ от нехватки token budget.

`--retry-truncated` повторяет только валидный ответ с `finish_reason="length"`: запрос выполняется
заново с удвоенным лимитом, а частичный текст не продолжается. Третьей попытки удвоения нет. Первый
ответ сохраняется в `truncation_retry.initial`, а итоговый вердикт определяется вторым ответом.

## 4. Как измеряется производительность

### 4.1 Качественные сводки

- **Decode:** медиана и p5/p95 backend `predicted_per_second`, если сервер предоставляет timings.
- **TTFT в качественном JSON:** backend `prompt_ms`, то есть время обработки prompt сервером. Это
  **не wall-clock TTFT клиента**.
- **Backend fresh prefill:** новые токены, делённые на backend `prompt_ms`.
- **Wall input throughput:** все прочитанные входные токены, делённые на wall time запроса, включая
  сеть и one-token completion.

Cold обычно означает не более 10 % повторно использованных токенов, cached — не менее 50 %.
Промежуточные и неподтверждённые состояния помечаются отдельно. Скорости разных длин не заменяются
одной общей медианой: prefill публикуется отдельно для каждой длины.

### 4.2 Отдельный throughput-профиль

`test_throughput_1.py` сначала выполняет последовательный baseline, затем тот же набор запросов с N
параллельными клиентами. Это closed-loop нагрузка: клиент отправляет следующий запрос после завершения
предыдущего. Текст ответов и reasoning не сохраняется.

Для каждой фазы доступны:

- успешные запросы, ошибки, усечения и wall time;
- успешные requests/s и aggregate output tokens/s;
- active request latency p50/p95 и queue delay p50/p95;
- backend prompt/decode distributions;
- отношение load к baseline и деградация decode под нагрузкой.

`aggregate_output_tps` делит сумму серверных `usage.completion_tokens` на wall time всей фазы,
включая время неудачных запросов. Значение выдаётся только при полном покрытии успешных ответов
числовым usage; покрытие сохраняется отдельно.

### 4.3 Streaming-метрики

С `--streaming` используются `stream: true` и `stream_options.include_usage: true`:

- **TTFB:** время до HTTP-заголовков ответа;
- **content TTFT:** время до первого непустого `delta.content`;
- **content-delta gap:** p50/p95 интервалов между SSE content-дельтами;
- **wall decode:** серверное число completion tokens на участке от первой content или reasoning
  дельты до `[DONE]`.

Reasoning-дельты не запускают content TTFT. Content-delta gap — приближение inter-token latency по
прибытию SSE-событий, а не доказательство того, что каждая дельта содержит ровно один токен. Без usage
wall decode остаётся `null`.

### 4.4 Concurrency sweep

`sweep_throughput.py` последовательно повторяет один workload при нескольких значениях concurrency.
Отчёт показывает уровни и отношения **более высокий / более низкий уровень** для throughput и latency.
Это позволяет увидеть насыщение: когда прирост параллелизма почти не увеличивает throughput, но
усиливает задержку. Оптимальное N автоматически не выбирается.

## 5. Корректное A/B-сравнение

### 5.1 Одинаковые условия

Для сравнения качества необходимы одинаковые profile, fixtures, фактическая выборка, системный
prompt, sampler flags, concurrency, repeat count и truncation policy. `compare_quality.py` отклоняет
несовместимые или устаревшие сводки. `--allow-incompatible` существует только для осознанного
исключения.

Строгий interleave отправляет каждое задание сначала модели A, затем модели B, с одним активным
запросом. Оба деплоя работают в одном временном окне, поэтому нагрев и дрейф машины меньше смещают
результат в пользу одной стороны. `--concurrency` в этом режиме намеренно запрещён.

### 5.2 Парный статистический анализ

Если рядом со сводками находятся JSONL-результаты, `compare_quality.py` сопоставляет задания по id.
Ошибки и id, присутствующие только с одной стороны, исключаются.

- Для одиночного прогона вычисляются McNemar и парный 95 % Wald interval разницы accuracy.
- При числе discordant pairs меньше 25 используется точный биномиальный тест, иначе — chi-square с
  поправкой на непрерывность.
- Для повторов сначала усредняются попытки внутри каждого задания; независимой единицей остаётся
  задание. McNemar в этом случае не применяется.
- Для одиночного прогона выводится вердикт при alpha 0,05.

Небольшая разница на 72 или 266 заданиях может быть статистически незначимой. Статистический тест не
заменяет проверку конкретных ошибок и не превращает выбранный набор в универсальный рейтинг моделей.

### 5.3 Сравнение производительности

`compare_throughput.py` требует одинаковые fixtures, baseline mode, concurrency и request options.
Дельты вычисляются как **B − A**, отношения — как **B / A**. Общий победитель не объявляется при
неполной или разной по полноте телеметрии.

## 6. Требования и безопасность

- Python 3.9 или новее; для запуска достаточно стандартной библиотеки.
- OpenAI-compatible endpoint с `/v1/chat/completions`.
- Доступ к `datasets-server.huggingface.co` при первом построении внешних fixtures. После этого
  `fixtures.json` используется повторно; сеть нужна только для обращения к endpoint.
- Capabilities, context и throughput создают задания локально и не скачивают внешние датасеты.
- Bearer token передаётся через `OPENAI_API_KEY` или `--api-key`. Предпочтителен environment variable:
  аргументы командной строки могут быть видны другим пользователям через `ps`.

**Важно:** HumanEval и MBPP выполняют сгенерированный Python на локальной машине. Используется
отдельный процесс, временная директория и пятисекундный таймаут, но это **не security sandbox**.
Доступ к файловой системе, сети, процессам и памяти не ограничен комплексно. Запускайте coding profile
только для доверенных endpoint на выделенном или изолированном evaluation host.

## 7. Установка и подготовка

```bash
git clone https://github.com/crowrain/llm-tests-1.git
cd llm-tests-1
python3 --version
```

Задайте параметры endpoint, чтобы не повторять их в каждой команде:

```bash
export BASE_URL=http://127.0.0.1:8080
export MODEL=my-model
# Только если endpoint требует ключ:
export OPENAI_API_KEY=sk-...
```

Сервер должен быть запущен заранее; репозиторий не управляет жизненным циклом inference backend.

## 8. Запуск качественных профилей

### 8.1 Быстрый express

```bash
python3 test_quality_express_1.py \
  --model "$MODEL" \
  --base-url "$BASE_URL" \
  --output-dir runs/express-a
```

Для короткой проверки соединения и формата ответа можно ограничить прогон:

```bash
python3 test_quality_express_1.py \
  --model "$MODEL" --base-url "$BASE_URL" \
  --output-dir runs/smoke-a --limit 5
```

### 8.2 Полный expanded

```bash
python3 test_quality_expanded_1.py \
  --model "$MODEL" \
  --base-url "$BASE_URL" \
  --output-dir runs/expanded-a
```

Пример выборки только длинного контекста:

```bash
python3 test_quality_expanded_1.py \
  --model "$MODEL" --base-url "$BASE_URL" \
  --output-dir runs/long-context-a --categories long_context
```

### 8.3 JSON Schema и tool calling

```bash
python3 test_quality_capabilities_1.py \
  --model "$MODEL" --base-url "$BASE_URL" \
  --output-dir runs/capabilities-a
```

Неподдерживаемые schema/tool запросы сохраняются как ошибки, а не интерпретируются как неправильные
ответы.

### 8.4 Coding и MATH-500

```bash
# Перед запуском прочитайте предупреждение о безопасности в разделе 6.
python3 test_quality_benchmarks_1.py \
  --model "$MODEL" --base-url "$BASE_URL" \
  --output-dir runs/benchmarks-a
```

Для выборки только coding:

```bash
python3 test_quality_benchmarks_1.py \
  --model "$MODEL" --base-url "$BASE_URL" \
  --output-dir runs/coding-a --categories humaneval,mbpp
```

### 8.5 Mini-RULER

```bash
python3 test_quality_context_1.py \
  --model "$MODEL" --base-url "$BASE_URL" \
  --output-dir runs/context-a
```

Пример выбора типов заданий:

```bash
python3 test_quality_context_1.py \
  --model "$MODEL" --base-url "$BASE_URL" \
  --output-dir runs/context-multi-a \
  --categories long_context_multi,long_context_aggregate
```

## 9. Запуск производительности

### 9.1 Baseline и один уровень нагрузки

```bash
python3 test_throughput_1.py \
  --model "$MODEL" --base-url "$BASE_URL" \
  --output-dir runs/throughput-a \
  --concurrency 4 --streaming
```

По умолчанию создаются четыре prompt на каждую длину 256, 4 096 и 16 384 символа. Параметры
`--prompt-chars`, `--requests-per-length` и `--max-tokens` задают другой workload.

Для load-only замера:

```bash
python3 test_throughput_1.py \
  --model "$MODEL" --base-url "$BASE_URL" \
  --output-dir runs/throughput-load-only-a \
  --concurrency 4 --no-baseline --streaming
```

### 9.2 Кривая по нескольким уровням concurrency

```bash
python3 sweep_throughput.py \
  --model "$MODEL" --base-url "$BASE_URL" \
  --output-dir runs/sweep-a \
  --concurrency 1,2,4,8 --streaming
```

Каждый уровень сохраняется в `concurrency-N/` с собственной resume identity. Общие отчёты создаются в
`throughput-sweep.md` и `throughput-sweep.json`. Остальные аргументы throughput-профиля пробрасываются
без изменений.

Baseline выполняется для каждого уровня по умолчанию; `--no-baseline` отключает его для всех уровней.
Прогоны идут последовательно на одном endpoint, поэтому более поздние уровни могут использовать тёплый
prompt cache.

## 10. Сравнение двух деплоев

### 10.1 Последовательные прогоны на общих fixtures

```bash
python3 test_quality_express_1.py --model model-a \
  --base-url http://127.0.0.1:8080 --output-dir runs/ab-express

python3 test_quality_express_1.py --model model-b \
  --base-url http://127.0.0.1:8081 --output-dir runs/ab-express

python3 compare_quality.py runs/ab-express --output runs/ab-express-comparison.json
```

Второй прогон использует уже созданный `fixtures.json`. Не смешивайте в одной директории разные
профили: каждый профиль должен иметь собственный fixture header и output directory.

### 10.2 Строгий A/B interleave

```bash
python3 test_quality_express_1.py \
  --model model-a,model-b \
  --base-url http://127.0.0.1:8080,http://127.0.0.1:8081 \
  --output-dir runs/ab-interleaved
```

Если оба endpoint сообщают одинаковый model id, задайте разные labels:

```bash
python3 test_quality_express_1.py \
  --model same-model,same-model \
  --label llama-cuda,vllm-rocm \
  --base-url http://127.0.0.1:8080,http://127.0.0.1:8081 \
  --output-dir runs/ab-same-model
```

### 10.3 Сравнение throughput

```bash
python3 compare_throughput.py \
  runs/sweep-a/concurrency-4 runs/sweep-b/concurrency-4 \
  --markdown runs/throughput-ab.md \
  --json runs/throughput-ab.json
```

Concurrency должен совпадать. Для анализа разных N внутри одного деплоя используйте sweep, а не
A/B-сравнение несовместимых summary.

## 11. Повторы, усечения, подмножества и параллелизм

| Параметр | Назначение |
|---|---|
| `--repeat 3` | Три полных раунда каждого выбранного задания и согласованность вердиктов |
| `--retry-truncated` | Один новый запрос с удвоенным completion budget после `finish_reason="length"` |
| `--categories mmlu,json` | Только выбранные категории или префиксы категорий |
| `--limit 10` | Не более десяти выбранных заданий в порядке fixtures |
| `--concurrency 4` | Параллельные scored-запросы одной модели; не для A/B interleave |
| `--no-reasoning-effort` | Не отправлять `reasoning_effort` несовместимому серверу |
| `--no-seed` | Не отправлять `seed` несовместимому серверу |
| `--label NAME` | Явное имя деплоя в именах результатов и отчётах |

При `--concurrency N` per-case wall time перекрывается между запросами. Такие elapsed-значения являются
показателями нагрузки, а не чистой latency одиночного запроса. Для производительности лучше использовать
отдельный throughput-профиль.

`--repeat N` увеличивает число scored-запросов кратно. Согласованность означает одинаковый вердикт
«верно / неверно», а не побитово одинаковый текст. Задания с ошибкой или пропущенной попыткой
исключаются из agreement и учитываются отдельно.

## 12. Результаты и возобновление

### Файлы качественного профиля

| Файл | Содержимое |
|---|---|
| `fixtures.json` | Закреплённые задания, profile/version и параметры |
| `results-<label>.jsonl` | Полные ответы, extracted values, вердикты, usage, timings и ошибки |
| `prefill-<label>.jsonl` | Отдельные unscored prefill-пробы, если они предусмотрены профилем |
| `summary-<label>.json` | Accuracy, ошибки, усечения, decode, backend TTFT, prefill и run identity |

### Файлы throughput-профиля

| Файл | Содержимое |
|---|---|
| `throughput-fixtures.json` | Prompt и completion budgets без внешнего датасета |
| `throughput-<label>.jsonl` | Телеметрия baseline/load без текста ответов |
| `throughput-summary-<label>.json` | Фазовые метрики и load/baseline scaling |
| `throughput-sweep.md` / `.json` | Общий отчёт по уровням concurrency |

### Продолжение после остановки

```bash
python3 test_quality_express_1.py \
  --model "$MODEL" --base-url "$BASE_URL" \
  --output-dir runs/express-a --resume
```

`--resume` пропускает уже записанные case/repeat и prefill-пробы, отбрасывает повреждённую последнюю
JSONL-строку и накапливает активное elapsed time. Нельзя незаметно сменить fixtures, выборку, repeat,
retry policy, concurrency или streaming identity.

Для sweep тот же флаг передаётся каждому уровню:

```bash
python3 sweep_throughput.py \
  --model "$MODEL" --base-url "$BASE_URL" \
  --output-dir runs/sweep-a \
  --concurrency 1,2,4,8 --streaming --resume
```

`--overwrite` — явное разрешение заменить существующую телеметрию. Без него harness останавливается,
если новый запуск мог бы потерять уже записанные результаты. `--make-fixtures` перестраивает fixtures
и несовместим с `--resume`; используйте его только осознанно.

## 13. Рекомендуемые протоколы

### Быстрая проверка нового деплоя

1. Express с `--limit 5` для проверки API.
2. Полный express.
3. Throughput sweep `1,2,4,8`.
4. Проверка errors, truncations и отсутствующей телеметрии до интерпретации результатов.

### Содержательное сравнение двух деплоев

1. Одинаковые fixtures и request options.
2. Express или expanded в strict A/B interleave.
3. `compare_quality.py` с парным анализом.
4. При сомнительной стабильности — отдельный прогон с `--repeat 3`.
5. Одинаковые throughput-замеры при каждом интересующем N и `compare_throughput.py`.
6. Ручной разбор характерных ошибок по JSONL, особенно при небольшой разнице accuracy.

### Проверка влияния token budget

1. Основной прогон без изменения fixtures.
2. Отдельный прогон с `--retry-truncated` в новой директории.
3. Сравнение `wrong_and_truncated`, `wrong_and_complete`, retry counts и итогового качества.
4. Если усечения остаются значимыми, осознанное создание нового fixture budget и отдельная серия
   результатов; старую и новую политику не смешивать в одном A/B.

## 14. Публикация результата

Для expanded-прогона сохраните сводку в `runs/<дата>-<имя>/` и создайте строку таблицы:

```bash
python3 render_results.py row runs/<дата>-<имя>
```

Заполните TODO-поля точной моделью, квантованием, backend, оборудованием и режимом. Все числа должны
оставаться связанными с JSON-сводкой. Публикуйте decode вместе с cold prefill по фактически измеренным
длинам; при отсутствии данных пишите «нет данных», а не подставляйте общую медиану.

Перед коммитом проверьте таблицы:

```bash
python3 render_results.py --check
```

Подробнее: [Как добавить результат](RESULTS.md#как-добавить-результат).

## 15. Границы интерпретации

- Набор измеряет только включённые задания; это не универсальный рейтинг интеллекта модели.
- Text-only профили не проверяют vision. Tool calling проверяется отдельным capabilities-профилем.
- Названия длин контекста приблизительны и зависят от используемого tokenizer.
- Backend timings разных serving stacks могут иметь разную точность и семантику. Wall-clock и backend
  метрики нельзя смешивать без пояснения.
- Повторные запросы могут попадать в prompt cache. Для холодного load-only замера используйте новый
  output directory и перезапущенный сервер.
- Температура 0 не гарантирует детерминированность GPU/backend.
- Статистическая значимость не равна практической важности; смотрите размер эффекта, доверительный
  интервал и конкретные примеры.
- Детский процесс coding-скорера не является защитой от намеренно вредоносного кода.

## 16. Проверка самого benchmark harness

Перед изменением методики или scorer запустите регрессионные тесты:

```bash
python3 -m unittest discover -s tests -t . -v
uvx --from ruff==0.15.8 ruff check .
python3 render_results.py --check
```

Сейчас набор содержит 315 stdlib-only регрессионных тестов. Они не требуют внешнего inference
endpoint: dataset fetch и большая часть HTTP мокируются, а transport, streaming и throughput также
проверяются на локальных loopback-серверах. CI запускает Ubuntu и Windows на Python 3.9 и 3.14,
линтер и проверку соответствия опубликованных таблиц JSON-сводкам.
