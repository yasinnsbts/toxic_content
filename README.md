# Toxic Content Detector

Система обнаружения токсичного содержания
в голосовых сообщениях Telegram.

Итоговый проект по дисциплине
«Обработка естественного языка»
магистратуры «Прикладной искусственный интеллект».

## Возможности

- Распознавание русской и английской речи через Whisper.
- Обработка голосовых сообщений и аудиофайлов.
- Классификация английского текста на три класса и русского текста с несколькими метками при наличии обученных моделей.
- Взаимодействие Telegram-бота и сервера по HTTP.
- Обработка ошибок и некорректных запросов.

## Классы

Английский (HateXplain):

| Код | Класс | Описание |
|---|---|---|
| 0 | normal | Нейтральное сообщение |
| 1 | offensive | Оскорбительное сообщение |
| 2 | hatespeech | Язык вражды |

Русский (Toxic Russian Comments): `NORMAL` (нейтральное), `INSULT`
(оскорбление), `THREAT` (угроза), `OBSCENITY` (сексуально агрессивное содержание).
Токсичные метки могут сочетаться.

## Архитектура

```mermaid
flowchart TD
    A[Пользователь Telegram] --> B[Telegram Bot API]
    B --> C[Telegram-бот / aiogram]
    C -->|HTTP POST /analyze| D[FastAPI]
    D --> E[Whisper ASR]
    E --> F[Предобработка]
    F --> G[Классификатор для языка]
    G -->|Одна или несколько меток| D
    D -->|Расшифровка и результат| C
    C --> B
    B --> A
```

## Датасеты и разбиение

Для каждого языка все модели используют одно и то же разбиение на train,
validation и test. Повторы удаляются до разбиения; одинаковые нормализованные
тексты с конфликтующей разметкой исключаются. В ноутбуках есть проверка,
что одинаковых текстов в разных выборках нет.

### Английский — HateXplain

Источник: [HateXplain](https://github.com/hate-alert/HateXplain), сообщения из
Twitter и Gab. Из 20 148 исходных сообщений в эксперимент вошли 9 818
уникальных примеров с единогласной разметкой трёх аннотаторов.

| Метка | Train | Validation | Test | Всего |
|---|---:|---:|---:|---:|
| `normal` | 3 572 | 766 | 766 | 5 104 |
| `offensive` | 1 230 | 264 | 263 | 1 757 |
| `hatespeech` | 2 070 | 443 | 444 | 2 957 |
| **Комментариев** | **6 872** | **1 473** | **1 473** | **9 818** |

### Русский — Toxic Russian Comments

Источник: [Toxic Russian Comments](https://www.kaggle.com/datasets/alexandersemiletov/toxic-russian-comments),
комментарии из OK.ru. Локальный файл `data/raw/dataset.txt` содержит 248 290
исходных комментариев; после очистки осталось 248 282.

| Метка | Train | Validation | Test | Всего |
|---|---:|---:|---:|---:|
| `NORMAL` | 142 576 | 30 552 | 30 552 | 203 680 |
| `INSULT` | 25 778 | 5 524 | 5 524 | 36 826 |
| `THREAT` | 8 417 | 1 803 | 1 804 | 12 024 |
| `OBSCENITY` | 2 982 | 640 | 639 | 4 261 |
| **Комментариев** | **173 797** | **37 242** | **37 243** | **248 282** |

В русском наборе один комментарий может учитываться в нескольких строках
таблицы. Разбиение стратифицировано по комбинациям меток. Модели выдают три
независимые оценки токсичных меток; `NORMAL` возвращается, когда ни одна оценка
не достигла своего порога.

### Локальные файлы данных

```text
data/
├── raw/dataset.json             # исходный HateXplain
├── raw/dataset.txt              # исходный Toxic Russian Comments
├── processed/
│   ├── train.csv                # HateXplain
│   ├── validation.csv
│   ├── test.csv
│   ├── dataset_info.json
│   └── russian/                 # отдельное разбиение Toxic Russian Comments
│       ├── train.csv
│       ├── validation.csv
│       ├── test.csv
│       └── dataset_info.json
└── packages/hatexplain.zip      # архив английского набора с теми же путями
```

Чтобы заново получить русские CSV из `data/raw/dataset.txt`:

```powershell
python -m scripts.prepare_russian_data
```

Русские CSV содержат номер строки исходного файла (`row_id`), исходный и
нормализованный текст, сочетание меток (`labels`) и четыре бинарных столбца.
`validation.csv` — валидационная выборка (`val`). Разбиение совпадает с
русским экспериментом в Colab: 173 797 / 37 242 / 37 243. Архив HateXplain
можно распаковать в корень проекта, чтобы восстановить английские данные
по путям, которые используют ноутбуки и скрипты.

## Модели и результаты

Настройки и лучшие эпохи выбираются по валидации. Модель для бота выбирается
по **Validation Macro F1**: эта метрика даёт каждому классу одинаковый вес.
Тест используется для итогового сравнения, а не для перенастройки.

### Английский — локальный эксперимент

Сравниваются классический ансамбль (TF-IDF, LinearSVC, Logistic Regression,
Complement Naive Bayes), BiLSTM на PyTorch и DistilBERT. У DistilBERT
заморожены эмбеддинги и первые четыре слоя; дообучаются два последних слоя
трансформера и классификационная голова. В локальном запуске по валидации
выбраны эпоха 11 для BiLSTM и эпоха 4 для DistilBERT.

| Модель | Test Accuracy | Macro F1 | Weighted F1 | PR-AUC |
|---|---:|---:|---:|---:|
| Classical ensemble | 0,7862 | 0,7211 | 0,7763 | 0,7894 |
| BiLSTM | 0,7386 | 0,6680 | 0,7301 | 0,7066 |
| DistilBERT | 0,7868 | 0,7474 | 0,7912 | 0,8123 |

Для серверной эксплуатации выбран классический
ансамбль по Validation Macro F1 = 0,7456.

DistilBERT показал лучшие тестовые метрики,
однако первоначальный выбор модели не пересматривался
после просмотра Test.

### Русский — эксперимент в Google Colab на NVIDIA T4

Сравниваются TF-IDF с тремя бинарными логистическими регрессиями, BiLSTM на
PyTorch и RuBERT-tiny2. У RuBERT дообучаются **все** параметры, включая новую
классификационную голову. Дополнительно проверены ансамбль и базовый прогноз
«всегда `NORMAL`». На валидации выбраны `C = 2,0` для TF-IDF, learning rate
0,002 и эпоха 4 для BiLSTM, learning rate 0,00005 и эпоха 3 для RuBERT.

| Модель | Test Accuracy | Macro F1 | Weighted F1 | PR-AUC |
|---|---:|---:|---:|---:|
| Всегда `NORMAL` | 0,8203 | 0,2253 | 0,7149 | 0,6293 |
| TF-IDF | 0,9526 | 0,8872 | 0,9633 | 0,9435 |
| BiLSTM | 0,9129 | 0,7847 | 0,9233 | 0,8284 |
| RuBERT-tiny2 | 0,9564 | 0,8930 | 0,9657 | **0,9470** |
| Ансамбль | **0,9590** | **0,9006** | **0,9683** | 0,9444 |

Для бота выбран ансамбль: **Validation Macro F1 = 0,8989** против 0,8982 у
RuBERT. На валидации также подобраны веса ансамбля (0,25 TF-IDF, 0,25 BiLSTM,
0,50 RuBERT) и отдельные пороги для `INSULT`, `THREAT`, `OBSCENITY`
(примерно 0,610 / 0,698 / 0,632).

Для русского Accuracy — доля комментариев с точным совпадением всего набора
меток. Для обоих языков PR-AUC считается методом трапеций по схеме
One-vs-Rest с усреднением по классам: по трём английским и четырём русским.
Для русского `NORMAL` оценка ранжирования равна `1 − max(оценки токсичных
меток)`. ROC-AUC не приведена: ни одна из двух задач не является бинарной.
Матрицы ошибок для каждой модели есть в [английском](notebooks/hatexplain/final_classification.ipynb)
и [русском](notebooks/ToxicRussianComments/russian_classification.ipynb)
ноутбуках.

### Характерные ошибки

- **Английский:** классический ансамбль и BiLSTM чаще всего пропускали
  `offensive`, предсказывая `normal` (123 и 124 случая). Пример из теста
  для ансамбля: «but even if they did does not that just prove that women are
  too sensitive to words breakingstereotypes» (`offensive` → `normal`).
  Возможная причина — оскорбительный смысл выражен косвенно, через
  стереотип, без явной брани.
- **Русский:** в сохранённом тесте ансамбль предсказал `NORMAL` вместо
  `INSULT` 392 раза, обратная ошибка встретилась 249 раз. Примеры ниже
  дополнительно проверены на экспортированном ансамбле по строкам тестовой
  выборки.

| Русский тестовый текст | Разметка → прогноз | Возможная причина |
|---|---|---|
| «с помощью селекции с голубей делают уродов.» | `NORMAL` → `INSULT` | Слово «уродов» похоже на оскорбление, хотя речь о голубях. |
| «гоните эту гопоту» | `INSULT` → `NORMAL` | Короткое высказывание передаёт оскорбление через разговорное групповое обозначение, без явной брани. |

## Технологии

- Python 3.11
- scikit-learn
- PyTorch
- Transformers
- faster-whisper
- FastAPI
- Uvicorn
- aiogram
- HTTPX

## Структура проекта

```text
toxic_content/
├── docs/
│   ├── final_classification_report.md
│   ├── integration_test_report.md
│   └── samples/                    # Демонстрационное аудио и вывод ASR
├── notebooks/
│   ├── hatexplain/
│   │   ├── final_classification.ipynb
│   │   ├── hatexplain_eda.ipynb
│   │   └── hatexplain_text_classification.ipynb
│   └── ToxicRussianComments/
│       ├── russian_classification.ipynb
│       └── russian_eda.ipynb
├── scripts/
│   ├── prepare_data.py
│   ├── prepare_russian_data.py
│   └── prepare_runtime.py
├── src/
│   ├── preprocessing.py
│   ├── classical.py
│   ├── bilstm.py
│   ├── distilbert.py
│   ├── evaluation.py
│   ├── asr.py
│   ├── inference.py
│   ├── russian.py
│   ├── server.py
│   └── bot.py
├── tests/
├── requirements.txt
└── README.md
```

Также сохранены ноутбуки и отчёты предыдущих
домашних заданий.

Каталоги data и artifacts создаются локально
и не включаются в Git.

## Установка

```bash
git clone https://github.com/yasinnsbts/toxic_content.git
cd toxic_content
conda create -n toxic-content-final python=3.11 -y
conda activate toxic-content-final

python -m pip install -r requirements.txt
python -m pip check
```

## Подготовка моделей для сервера

Русская и английская расшифровка работают без классификаторов. Для получения
меток установите модель нужного языка. Whisper скачивается автоматически при
первой обработке аудио; для первой загрузки нужен доступ к Hugging Face.

### Английская модель

```bash
python -m scripts.prepare_runtime
```

Скрипт скачивает зафиксированную версию HateXplain,
проверяет целостность данных, выполняет предобработку,
обучает классический ансамбль и сохраняет его
в каталоге artifacts.

Повторное обучение BiLSTM и DistilBERT
для работы Telegram-бота не требуется.

Исследовательские артефакты ноутбука сохраняются
отдельно в artifacts/research.

Воспроизводимость серверной модели подтверждена
на 1473 объектах валидационной выборки.
Максимальное абсолютное расхождение выходных
оценок исходной и повторно обученной моделей: 0.0.

### Русская модель

Выполните последнюю ячейку [русского ноутбука](notebooks/ToxicRussianComments/russian_classification.ipynb)
в том же сеансе Colab, в котором обучались модели. Если сеанс уже завершился,
запустите ноутбук заново с GPU и загрузите `dataset.txt` по запросу. Сохранённый
ноутбук содержит метрики, а не обученные веса.

Скачайте `russian_runtime.zip` и распакуйте его в `artifacts/`. В PowerShell:

```powershell
Expand-Archive -Path .\russian_runtime.zip -DestinationPath .\artifacts
```

Проверьте, что появился `artifacts/russian/model.json` рядом с `tfidf.npz`,
`bilstm.pt` и каталогом `rubert/`. Модели загружаются с диска при первом
запросе русской классификации. При замене пакета остановите сервер на время
распаковки и запустите его снова.

## Отдельный запуск ASR

```powershell
python -X utf8 -m src.asr docs/samples/russian_neutral.wav --language ru
python -X utf8 -m src.asr docs/samples/english_neutral.wav --language en
```

Значение `--language auto` выбирает только между русским и английским. Для `ru` и `auto`
используется многоязычный Whisper `base`, для `en` в отдельном ASR — `base.en`.
Демонстрационные записи синтезированы; их можно проверить без бота:

| Язык | Аудиофайл | Фактическая расшифровка Whisper |
|---|---|---|
| Русский | [WAV](docs/samples/russian_neutral.wav) | [JSON](docs/samples/russian_neutral.json) |
| Английский | [WAV](docs/samples/english_neutral.wav) | [JSON](docs/samples/english_neutral.json) |

Распознавание выполняется локально на CPU
с INT8-квантизацией.

## Запуск FastAPI

В первой вкладке терминала:

```powershell
python -m uvicorn src.server:app --host 127.0.0.1 --port 8000
```

Swagger UI: http://127.0.0.1:8000/docs

### Проверка готовности

```powershell
curl.exe http://127.0.0.1:8000/health
```

В `classification` поле `en` показывает, загружена ли английская модель;
поле `ru` — найден ли полный комплект файлов русской модели.

### Расшифровка и классификация аудио

```powershell
curl.exe -F "file=@docs/samples/russian_neutral.wav" "http://127.0.0.1:8000/transcribe?language=ru"
curl.exe -F "file=@docs/samples/russian_neutral.wav" "http://127.0.0.1:8000/analyze?language=ru"
curl.exe -F "file=@docs/samples/english_neutral.wav" "http://127.0.0.1:8000/analyze?language=en"
```

`/analyze` возвращает JSON с расшифровкой, языком и статусом классификации.
Для русского метки идут в `labels`, для английского код — в `english_label`.
Если классификатор не установлен, возвращается расшифровка со статусом
`model_unavailable`. `language=auto` используется по умолчанию.
Прежний английский `POST /classify` возвращает целое `0`, `1` или `2`
и требует установленную английскую модель.
С установленными моделями для этих демонстрационных записей ожидаются
`labels: ["NORMAL"]` на русском и `english_label: 0` на английском.

## Запуск Telegram-бота

Создайте бота командой `/newbot` в [@BotFather](https://t.me/BotFather) и
получите токен.

Во второй вкладке PowerShell с тем же окружением:

```powershell
$env:TELEGRAM_BOT_TOKEN = (Read-Host "Токен Telegram-бота")
python -m src.bot
```

Отправьте боту `/start`, затем голосовое сообщение на русском или английском.
Бот передаст аудио в FastAPI; сервер распознает речь и, если модель
установлена, классифицирует расшифровку. Бот покажет текст и название
или пояснение класса. По умолчанию бот сам
выбирает между русским и английским. Для проверки коротких русских фраз можно перед запуском
задать `$env:BOT_AUDIO_LANGUAGE = 'ru'` (`auto` или `en` для других режимов).

Адрес сервера можно изменить через переменную
окружения CLASSIFICATION_API_URL.

Токен не хранится в исходном коде.

## Автоматическое тестирование

```bash
python -m unittest discover -s tests -v
```

Отдельные тесты API и бота работают без Telegram-токена и без скачивания весов.

## Материалы исследования

- [Английский ноутбук](notebooks/hatexplain/final_classification.ipynb)
- [Разведочный анализ HateXplain](notebooks/hatexplain/hatexplain_eda.ipynb)
- [Русский ноутбук с результатами Colab и экспортом модели](notebooks/ToxicRussianComments/russian_classification.ipynb)
- [Разведочный анализ Toxic Russian Comments](notebooks/ToxicRussianComments/russian_eda.ipynb)
- [Отчёт о классификации](docs/final_classification_report.md)
- [Отчёт об интеграционном тестировании исходной английской версии](docs/integration_test_report.md)

[Открыть английский ноутбук в Google Colab](https://colab.research.google.com/github/yasinnsbts/toxic_content/blob/main/notebooks/hatexplain/final_classification.ipynb)

Для полного выполнения ноутбука в Colab
необходимо выбрать новый сеанс с GPU.
При локальном выполнении английского итогового ноутбука
рабочим каталогом ядра должен быть корень репозитория.

## Ограничения

- Максимальный размер аудиофайла — 10 МиБ.
- Максимальная длительность в боте — 120 секунд.
- Сервер предназначен для локального использования.
- Нагрузочное тестирование не проводилось.
- Классификаторы обучены на текстах социальных сетей. Проверки на отдельных
  аудиозаписях демонстрируют работу системы; репрезентативная оценка качества
  на голосовых сообщениях не проводилась.
- Используется подвыборка HateXplain с единогласной
  разметкой аннотаторов.
- Предсказания моделей могут содержать ошибки.
- Данные HateXplain ранее использовались
  в предыдущих учебных экспериментах, поэтому
  тестовую выборку нельзя считать полностью независимой
  от всей истории исследования.
