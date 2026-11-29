# Toxic Content Detector

Система обнаружения токсичного содержания
в голосовых сообщениях Telegram.

Итоговый проект по дисциплине
«Обработка естественного языка»
магистратуры «Прикладной искусственный интеллект».

## Возможности

- Распознавание английской речи.
- Обработка голосовых сообщений и аудиофайлов.
- Классификация текста на три класса.
- Взаимодействие Telegram-бота и сервера по HTTP.
- Обработка ошибок и некорректных запросов.

## Классы

| Код | Класс | Описание |
|---|---|---|
| 0 | normal | Нейтральное сообщение |
| 1 | offensive | Оскорбительное сообщение |
| 2 | hatespeech | Язык вражды |

## Архитектура

```mermaid
flowchart TD
    A[Пользователь Telegram] --> B[Telegram Bot API]
    B --> C[Telegram-бот / aiogram]
    C -->|HTTP POST /classify| D[FastAPI]
    D --> E[Whisper ASR]
    E --> F[Предобработка]
    F --> G[Классический ансамбль]
    G -->|Класс 0, 1 или 2| D
    D -->|HTTP JSON integer| C
    C --> B
    B --> A
```

## Датасет

Используется англоязычный HateXplain.

Источник: https://github.com/hate-alert/HateXplain

Исходный датасет содержит 20 148 сообщений.

Основная выборка содержит 9 818 объектов
с единогласной разметкой трёх аннотаторов.

| Выборка | Объектов |
|---|---:|
| Train | 6872 |
| Validation | 1473 |
| Test | 1473 |

Русскоязычный Toxic Russian Comments рассматривался
в предыдущих домашних заданиях, но не используется
в итоговом MVP.

## Классификаторы

1. Classical ensemble — TF-IDF, LinearSVC,
   Logistic Regression, Complement Naive Bayes.
2. BiLSTM — рекуррентная нейронная сеть на PyTorch.
3. DistilBERT — частичный fine-tuning
   предобученного трансформера.

### Результаты локального эксперимента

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
│   └── integration_test_report.md
├── notebooks/
│   └── final_classification.ipynb
├── scripts/
│   ├── prepare_data.py
│   └── prepare_runtime.py
├── src/
│   ├── preprocessing.py
│   ├── classical.py
│   ├── bilstm.py
│   ├── distilbert.py
│   ├── evaluation.py
│   ├── asr.py
│   ├── inference.py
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
git checkout final-project

conda create -n toxic-content-final python=3.11 -y
conda activate toxic-content-final

python -m pip install -r requirements.txt
python -m pip check
```

## Подготовка модели для сервера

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

## Отдельный запуск ASR

```bash
python -m src.asr path/to/audio.ogg
```

Whisper base.en загружается автоматически
при первом запуске.

Распознавание выполняется локально на CPU
с INT8-квантизацией.

## Запуск FastAPI

В первой вкладке терминала:

```bash
conda activate toxic-content-final

python -m uvicorn src.server:app \
  --host 127.0.0.1 \
  --port 8000
```

Swagger UI: http://127.0.0.1:8000/docs

### Проверка готовности

```bash
curl http://127.0.0.1:8000/health
```

### Классификация аудио

```bash
curl -X POST \
  -F "file=@audio.ogg" \
  http://127.0.0.1:8000/classify
```

Сервер возвращает JSON integer: 0, 1 или 2.

## Запуск Telegram-бота

Получите собственный токен через @BotFather.

Во второй вкладке терминала:

```bash
conda activate toxic-content-final

read -rs 'TELEGRAM_BOT_TOKEN?Введите токен: '
export TELEGRAM_BOT_TOKEN
echo

python -m src.bot
```

Команда скрытого ввода предназначена для zsh.

Адрес сервера можно изменить через переменную
окружения CLASSIFICATION_API_URL.

Токен не хранится в исходном коде.

## Автоматическое тестирование

```bash
python -m unittest discover -s tests -v
```

В локальном окружении успешно пройден 31 тест.

Также успешно выполнены интеграционные проверки
всех трёх классов, обработки некорректного аудио,
недоступности сервера и восстановления связи.

## Материалы исследования

- [Итоговый ноутбук](notebooks/final_classification.ipynb)
- [Отчёт о классификации](docs/final_classification_report.md)
- [Отчёт об интеграционном тестировании](docs/integration_test_report.md)

[Открыть ноутбук в Google Colab](https://colab.research.google.com/github/yasinnsbts/toxic_content/blob/final-project/notebooks/final_classification.ipynb)

Для полного выполнения ноутбука в Colab
необходимо выбрать новый сеанс с GPU.

## Ограничения

- Поддерживается английская речь.
- Максимальный размер аудиофайла — 10 МиБ.
- Максимальная длительность в боте — 120 секунд.
- Сервер предназначен для локального использования.
- Нагрузочное тестирование не проводилось.
- Классификаторы обучены на текстах социальных сетей.
- Используется подвыборка HateXplain с единогласной
  разметкой аннотаторов.
- Предсказания моделей могут содержать ошибки.
- Данные HateXplain ранее использовались
  в предыдущих учебных экспериментах, поэтому
  тестовую выборку нельзя считать полностью независимой
  от всей истории исследования.
