# vid2txt — видео и аудио в текст (транскрибация)

Превращает видео или аудио в готовый текстовый документ: расшифровку с **разбивкой
по спикерам** и **таймкодами** для каждой реплики. На выходе — PDF и TXT.

Проект поддерживает русскую речь и два движка на выбор:

- **Gemini** (облако, Google AI) — быстро, покадрово отдаёт «кто и когда говорил».
  Рекомендуемый вариант.
- **WhisperX** (локально) — всё распознаётся на вашем компьютере, без отправки
  данных в облако. Тяжелее в установке (PyTorch, CUDA), но полностью офлайн.

## Возможности
- Видео и аудио: MP3, WAV, M4A, OGG, FLAC, WebM, MP4, Opus и др.
- Конвертер `WebM / MP4 → MP3` с GUI (drag & drop) — для файлов из мессенджеров/
  записей экрана, которые не распознаёт напрямую.
- Разделение реплик по спикерам («Спикер 1», «Спикер 2», …).
- Таймкоды `[HH:MM:SS]` у каждой реплики.
- Двухэтапная схема Gemini исключает «перестановку» текста в длинных записях.
- Вывод в PDF (с поддержкой кириллицы) и TXT.
- GUI на tkinter с drag & drop, либо CLI.

## Интерфейс

**Графический интерфейс транскрибации** — перетащите файл, вставьте API-ключ, нажмите «▶ Начать транскрибацию», живой лог показывает ход работы:

![GUI транскрибации](docs/screenshot-gui.png)

**Конвертер WebM/MP4 → MP3** — перетащите видеофайл и получите MP3 для распознавания:

![Конвертер WebM/MP4 в MP3](docs/screenshot-webm.png)

## Пример результата

![Пример PDF-расшифровки](docs/example-output-1.png)

Выше — фрагмент готового PDF: имя спикера и интервал времени, затем текст реплики.

## Установка

Поддерживаются **Windows, macOS и Linux**. Нужен **Python 3.9–3.11**
(WhisperX может не работать на 3.12+).

**macOS / Linux:**

```bash
git clone https://github.com/<username>/vid2txt.git
cd vid2txt
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows:**

```bash
git clone https://github.com/<username>/vid2txt.git
cd vid2txt
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` ставит лёгкие зависимости (Gemini + GUI + конвертер) за пару
минут. **ffmpeg устанавливать вручную не нужно** — он идёт в комплекте с пакетом
`imageio-ffmpeg` (работает на Windows, macOS и Linux), `ffprobe` не требуется.
Локальный WhisperX ставится отдельно и тяжелее — см. раздел ниже.

## Как пользоваться

### Вариант 1: через Gemini — быстро и по ролям (рекомендуется)

Нужен бесплатный API-ключ: https://aistudio.google.com/app/apikey

```bash
# подставить ключ в окружение (или передать флагом --api-key)
export GOOGLE_API_KEY=AIza...               # macOS / Linux
set GOOGLE_API_KEY=AIza...                  # Windows (cmd)

python main_gemini.py test.mp3              # PDF рядом с файлом
python main_gemini.py test.mp3 -o out.pdf   # свой путь
python main_gemini.py -t out.txt test.mp3   # дополнительно сохранить TXT
```

| Флаг | Описание | По умолчанию |
|------|----------|--------------|
| `audio` | Путь к аудиофайлу | — |
| `-o, --output` | Путь к PDF | рядом с аудио (`.gemini.pdf`) |
| `-t, --txt` | Дополнительно сохранить `.txt` | — |
| `--api-key` | Gemini API-ключ | env `GOOGLE_API_KEY` |
| `--model` | Модель Gemini | `gemini-3.6-flash` |
| `--chunk` | Длина куска (сек) для длинного аудио | 900 |
| `-l, --title` | Заголовок PDF | `Транскрипция (Gemini)` |
| `--keep-work` | Не удалять временные куски | выкл. |

### Вариант 2: локально через WhisperX (офлайн, медленнее)

Без отправки данных в облако. Тяжёлая установка:

```bash
pip install -r requirements-whisperx.txt
# ffmpeg: встроенный (imageio-ffmpeg) подключается автоматически;
# системный ставить не обязательно (Windows: winget install Gyan.FFmpeg,
# macOS: brew install ffmpeg, Linux: apt install ffmpeg)
```

На macOS (Apple Silicon) транскрибация идёт на CPU (CUDA недоступна);
диаризация по голосу требует Hugging Face токен, как и на Windows.

Для англ. распознавания и русского — язык определяется автоматически или вручную:

```bash
python main.py test.mp3              # автоопределение языка
python main.py video.mp3 -l ru       # явно русский
python main.py video.mp3 -m medium   # точнее, но медленнее
```

| Флаг | Описание | По умолчанию |
|------|----------|--------------|
| `audio` | Путь к аудиофайлу | — |
| `-o, --output` | Путь к PDF | рядом с аудио (`.pdf`) |
| `-l, --language` | Код языка (`ru`, `en`, ...) | автоопределение |
| `-m, --model` | Модель whisper (`tiny`/`base`/`small`/`medium`/`large-v3`) | `base` |
| `-d, --device` | `auto`/`cuda`/`cpu` | `auto` |
| `--hf-token` | Hugging Face токен (диаризация) | env `HF_TOKEN` |

Для разделения по спикерам в локальном режиме нужен бесплатный
[Hugging Face токен](https://huggingface.co/settings/tokens) (тип *Read*) и принятие
лицензий моделей [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
и [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0).

### Видео (WebM/MP4) → MP3

Если на входе видеофайл из записи встречи, веб-ролика или мессенджера,
сначала конвертируйте его в MP3 — графическая утилита с drag & drop
(поддерживаются `.webm`, `.mp4`, `.mkv`, `.mov`, `.m4v`, `.avi`, `.flv` и др.):

```bash
python webm_to_mp3.py
```

Или из командной строки без окна (MP3 создаётся рядом с видео):

```bash
python webm_to_mp3.py video.webm [ещё_видео.mp4 ...]
```

Полученный `*.mp3` затем подайте в `main_gemini.py` или `gui.py`.

### GUI

```bash
python gui.py
```

Окно с drag & drop: выберите/перетащите аудио- или видеофайл, вставьте API-ключ
Gemini, нажмите «▶ Начать транскрибацию». Ключ сохраняется в системном хранилище
секретов (Windows Credential Manager / macOS Keychain / Linux Secret Service), а не
в репозитории. Результат — PDF (+TXT) рядом с исходником.

На macOS первый запуск можно выполнить и без активации окружения:
`.venv/bin/python gui.py` (или `.venv/bin/python webm_to_mp3.py`).

## Структура проекта
- `main.py` — CLI локальной транскрибации (WhisperX).
- `main_gemini.py` — CLI транскрибации через Gemini (быстро, по ролям).
- `google_transcribe.py` — ядро Gemini-транскрибации (разбивка, вызовы API, склейка).
- `transcriber.py` — транскрибация + диаризация (WhisperX).
- `pdf_writer.py` — генерация PDF.
- `gui.py` — графический интерфейс на tkinter.
- `webm_to_mp3.py` — конвертер видео (WebM/MP4/…) → MP3.
- `media_utils.py` — кроссплатформенные утилиты: поиск ffmpeg (PATH или встроенный
  imageio-ffmpeg) и длительность аудио без ffprobe.

## Примечания
- Для качественного разделения спикеров нужен чистый звук (без больших шумов).
- Модель `base` на CPU распознаёт хуже — для реальной работы в локальном режиме
  используйте `-m medium`/`large-v3` на GPU.
- Лимиты API Gemini для длинных записей обходятся автоматической разбивкой на куски.
