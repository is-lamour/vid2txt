"""CLI: транскрибация аудио по ролям и таймкодам через Gemini (Google AI Pro).

Примеры:
    python main_gemini.py audio.mp3
    python main_gemini.py audio.mp3 -o out.pdf --api-key AIza...
    python main_gemini.py audio.mp3 --model gemini-3.6-flash --chunk 600
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import google_transcribe as gt
from pdf_writer import generate_pdf, _format_ts  # noqa: F401


def dump_txt(utterances, out: Path) -> None:
    lines = [
        f"{_format_ts(u.start)}-{_format_ts(u.end)} {u.speaker}: {u.text}"
        for u in utterances
    ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="mp3-to-gemini",
        description="Транскрибация аудио по ролям и таймкодам через Gemini (Google AI Pro).",
    )
    p.add_argument("audio", type=Path, help="Путь к аудиофайлу (mp3, wav, m4a...)")
    p.add_argument("-o", "--output", type=Path, help="Путь к PDF (по умолчанию рядом с аудио)")
    p.add_argument("-t", "--txt", type=Path, help="Дополнительно сохранить .txt с репликами")
    p.add_argument("--api-key", default=os.environ.get("GOOGLE_API_KEY"),
                   help="Gemini API-ключ (или переменная GOOGLE_API_KEY)")
    p.add_argument("--model", default=gt.DEFAULT_MODEL, help="Модель Gemini (по умолчанию gemini-3.6-flash)")
    p.add_argument("-l", "--title", default="Транскрипция (Gemini)", help="Заголовок PDF")
    p.add_argument("--chunk", type=int, default=900, help="Длина куска/окна в секундах (по умолчанию 900)")
    p.add_argument("--chunk-delay", type=float, default=15.0, help="Пауза между вызовами API, сек (по умолчанию 15)")
    p.add_argument("--keep-work", action="store_true", help="Не удалять временные куски (нужно для докачки)")
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"),
                   help="HuggingFace-токен для локальной диаризации голосов (или HF_TOKEN в окружении)")
    args = p.parse_args(argv)

    if not args.audio.exists():
        print(f"Ошибка: файл не найден: {args.audio}", file=sys.stderr)
        return 2
    if not args.api_key:
        print("Ошибка: нет API-ключа. Укажите --api-key или GOOGLE_API_KEY в окружении.", file=sys.stderr)
        return 2

    output = args.output or args.audio.with_suffix(".gemini.pdf")
    try:
        uts = gt.transcribe_gemini(
            args.audio,
            api_key=args.api_key,
            model=args.model,
            chunk_seconds=args.chunk,
            keep_work=args.keep_work,
            chunk_delay=args.chunk_delay,
            hf_token=args.hf_token,
        )
    except (gt.ApiError, FileNotFoundError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1

    if not uts:
        print("Предупреждение: ничего не распознано.", file=sys.stderr)
        return 0

    pdf = generate_pdf(uts, output, title=args.title)
    print(f"PDF: {pdf}")
    print(f"Реплик: {len(uts)}")
    if args.txt:
        dump_txt(uts, args.txt)
        print(f"TXT: {args.txt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
