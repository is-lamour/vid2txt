"""CLI для транслитерации mp3 -> PDF по спикерам и таймкодам."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from pdf_writer import generate_pdf
from transcriber import transcribe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mp3-to-pdf",
        description="Транслитерация аудио в PDF: текст по спикерам с таймкодами.",
    )
    parser.add_argument("audio", type=Path, help="Путь к аудиофайлу (mp3, wav, m4a...)")
    parser.add_argument("-o", "--output", type=Path, help="Путь к PDF-файлу (по умолчанию рядом с аудио)")
    parser.add_argument("-l", "--language", default=None, help="Код языка (ru, en, ...). По умолчанию авто")
    parser.add_argument("-m", "--model", default="base", help="Модель whisper: tiny/base/small/medium/large-v3")
    parser.add_argument("-d", "--device", default="auto", choices=["auto", "cuda", "cpu"], help="Устройство")
    parser.add_argument("-t", "--title", default="Транскрипция", help="Заголовок PDF")
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"), help="Hugging Face token для диаризации (см. README)")
    args = parser.parse_args(argv)

    if not args.audio.exists():
        print(f"Ошибка: файл не найден: {args.audio}", file=sys.stderr)
        return 2

    output = args.output or args.audio.with_suffix(".pdf")

    print(f"Транскрибация: {args.audio} (модель={args.model}, device={args.device})...")
    try:
        utterances = transcribe(
            args.audio,
            language=args.language,
            model_size=args.model,
            device=args.device,
            hf_token=args.hf_token,
        )
    except FileNotFoundError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # whisperx/модель упала
        print(f"Ошибка транскрибации: {exc}", file=sys.stderr)
        return 1

    if not utterances:
        print("Предупреждение: текст не распознан.", file=sys.stderr)
        return 0

    pdf = generate_pdf(utterances, output, title=args.title)
    print(f"Готово: {pdf}")
    print(f"Реплик: {len(utterances)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
