"""Транскрибация аудио с таймкодами и диаризацией через WhisperX."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Utterance:
    start: float
    end: float
    speaker: str
    text: str

    def to_dict(self) -> dict:
        return {
            "start": round(self.start, 2),
            "end": round(self.end, 2),
            "speaker": self.speaker,
            "text": self.text,
        }


def _format_ts(seconds: float) -> str:
    """Форматирует секунды в строку [HH:MM:SS]."""
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"[{h:02d}:{m:02d}:{s:02d}]"


def transcribe(
    audio_path: str | Path,
    language: str | None = None,
    model_size: str = "base",
    device: str = "auto",
    hf_token: str | None = None,
) -> list[Utterance]:
    """Возвращает список реплик с диаризацией.

    Args:
        audio_path: путь к аудиофайлу (mp3, wav, m4a и др.)
        language: код языка (ru, en, ...); None -> автоопределение
        model_size: размер модели whisper (tiny, base, small, medium, large-v3)
        device: cuda, cpu или auto

    Returns:
        Список Utterance, отсортированный по времени начала.
    """
    from media_utils import ensure_ffmpeg_on_path
    ensure_ffmpeg_on_path()  # whisperx вызывает `ffmpeg` по имени
    import whisperx

    audio = Path(audio_path)
    if not audio.exists():
        raise FileNotFoundError(f"Аудиофайл не найден: {audio}")

    if device == "auto":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"

    compute_type = "float16" if device == "cuda" else "int8"

    # 1. Транскрибация (алигнмент + таймкоды)
    # VAD = silero: встроенная ONNX-модель, не зависит от torch.load и работает
    # одинаково на Windows/macOS/Linux. На старых версиях whisperx, где параметра
    # vad_method нет, откатываемся к вызову по умолчанию.
    try:
        model = whisperx.load_model(model_size, device, compute_type=compute_type,
                                    vad_method="silero")
    except TypeError:
        model = whisperx.load_model(model_size, device, compute_type=compute_type)
    audio_data = whisperx.load_audio(str(audio))
    result = model.transcribe(audio_data, language=language)
    language = result.get("language", language)

    if not result.get("segments"):
        return []  # речи не найдено — не грузим модель выравнивания

    # 2. Выравнивание токенов для точных таймкодов
    align_model, metadata = whisperx.load_align_model(
        language_code=language, device=device
    )
    result = whisperx.align(
        result["segments"],
        align_model,
        metadata,
        audio_data,
        device,
        return_char_alignments=False,
    )

    # 3. Диаризация (разделение по спикерам) — опционально, нужен HF-токен
    if hf_token:
        from whisperx.diarize import DiarizationPipeline, assign_word_speakers

        # В разных версиях whisperx аргумент называется token= или use_auth_token=
        try:
            diarize_model = DiarizationPipeline(token=hf_token, device=device)
        except TypeError:
            diarize_model = DiarizationPipeline(use_auth_token=hf_token, device=device)
        diarize_result = diarize_model(audio_data)
        if isinstance(diarize_result, tuple):
            diarize_segments, _ = diarize_result
        else:
            diarize_segments = diarize_result
        # 4. Сопоставление сегментов со спикерами
        result = assign_word_speakers(diarize_segments, result)
    else:
        for seg in result["segments"]:
            seg["speaker"] = "Спикер 1"

    # 5. Объединение соседних реплик одного спикера
    utterances: list[Utterance] = []
    current: Utterance | None = None

    for seg in result["segments"]:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        speaker = seg.get("speaker", "UNKNOWN")

        if current is not None and current.speaker == speaker:
            current.text = (current.text + " " + text).strip()
            current.end = seg.get("end", current.end)
        else:
            if current is not None:
                utterances.append(current)
            current = Utterance(
                start=seg.get("start", 0.0),
                end=seg.get("end", 0.0),
                speaker=speaker,
                text=text,
            )
    if current is not None:
        utterances.append(current)

    # Диаризация (pyannote) метит спикеров как SPEAKER_00 / SPEAKER_01 ...
    # — переименовываем в человекочитаемые «Спикер 1/2/...».
    import re as _re
    for u in utterances:
        m = _re.fullmatch(r"SPEAKER_(\d+)", u.speaker)
        if m:
            u.speaker = f"Спикер {int(m.group(1)) + 1}"

    sort_key = {spk: i for i, spk in enumerate(sorted({u.speaker for u in utterances}))}
    return sorted(utterances, key=lambda u: (u.start, sort_key[u.speaker]))
