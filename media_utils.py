"""Кроссплатформенные утилиты для работы с медиа (Windows / macOS / Linux).

ffmpeg берётся из PATH, если он там есть, иначе — встроенный бинарник из пакета
imageio-ffmpeg (ставится по requirements.txt). ffprobe не требуется: длительность
файла определяется по выводу `ffmpeg -i`.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path


def ffmpeg_exe() -> str:
    """Возвращает путь к ffmpeg: системный из PATH или встроенный imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise FileNotFoundError(
            "ffmpeg не найден. Установите зависимости (pip install -r requirements.txt) "
            "или системный ffmpeg (macOS: brew install ffmpeg, "
            "Windows: winget install Gyan.FFmpeg, Linux: apt install ffmpeg)."
        ) from exc


_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


def media_duration(path: str | Path) -> float:
    """Длительность медиафайла в секундах (через ffmpeg, без ffprobe)."""
    try:
        exe = ffmpeg_exe()
    except FileNotFoundError:
        return 0.0
    res = subprocess.run(
        [exe, "-hide_banner", "-i", str(path)],
        capture_output=True, text=True,
    )
    m = _DURATION_RE.search(res.stderr or "")
    if not m:
        return 0.0
    h, min_, sec = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return h * 3600 + min_ * 60 + sec


def ensure_ffmpeg_on_path() -> str | None:
    """Делает так, чтобы команда `ffmpeg` была доступна в PATH.

    Нужно библиотекам (whisperx и др.), которые сами вызывают `ffmpeg` по имени.
    Если системного ffmpeg нет, создаёт ссылку на встроенный бинарник
    imageio-ffmpeg в пользовательской папке кэша и добавляет её в PATH.
    Возвращает путь к ffmpeg или None, если он недоступен.
    """
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        bundled = Path(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return None

    if os.name == "nt":
        cache_root = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    else:
        cache_root = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    bin_dir = cache_root / "mp3txt" / "bin"
    name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    link = bin_dir / name
    try:
        bin_dir.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            if os.name == "nt":
                shutil.copy2(bundled, link)
            else:
                link.symlink_to(bundled)
        os.environ["PATH"] = str(bin_dir) + os.pathsep + (os.environ.get("PATH") or "")
    except OSError:
        pass
    return str(link) if link.exists() else str(bundled)
