#!/usr/bin/env python3
"""
Конвертер WebM / MP4 -> MP3 с графическим окном.

Можно перетащить файл(ы) прямо в окно или нажать кнопку "Выбрать файл(ы)".

Установка зависимостей (один раз):
    pip install imageio-ffmpeg tkinterdnd2

Если tkinterdnd2 не установлен — окно всё равно откроется,
просто перетаскивание (drag-and-drop) не будет работать,
останется только кнопка выбора файла.

Запуск:
    python webm_to_mp3.py
"""

SUPPORTED_EXTS = (".webm", ".mp4")

import subprocess
import sys
import threading
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox

try:
    import imageio_ffmpeg
except ImportError:
    print("Не найден пакет imageio-ffmpeg. Установите его:")
    print("    pip install imageio-ffmpeg")
    sys.exit(1)

# Drag-and-drop - опциональная зависимость
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    DND_AVAILABLE = True
except ImportError:
    DND_AVAILABLE = False


FFMPEG_PATH = imageio_ffmpeg.get_ffmpeg_exe()


def convert_file(input_path: Path, bitrate: str = "192k") -> tuple[bool, str]:
    """Конвертирует один файл (webm/mp4) в mp3. Возвращает (успех, сообщение)."""
    output_path = input_path.with_suffix(".mp3")
    cmd = [
        FFMPEG_PATH,
        "-y",
        "-i", str(input_path),
        "-vn",
        "-acodec", "libmp3lame",
        "-ab", bitrate,
        "-ar", "44100",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return False, result.stderr[-800:]
    return True, str(output_path)


class ConverterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("WebM/MP4 → MP3")
        self.root.geometry("480x360")
        self.root.configure(bg="#1e1e1e")

        title = tk.Label(
            root, text="WebM/MP4 → MP3", font=("Segoe UI", 18, "bold"),
            fg="white", bg="#1e1e1e"
        )
        title.pack(pady=(20, 5))

        hint_text = (
            "Перетащите .webm / .mp4 файл(ы) сюда"
            if DND_AVAILABLE else
            "Нажмите кнопку ниже, чтобы выбрать файл(ы)\n"
            "(для drag-and-drop установите: pip install tkinterdnd2)"
        )
        self.drop_zone = tk.Label(
            root, text=hint_text, font=("Segoe UI", 11),
            fg="#aaaaaa", bg="#2d2d2d", width=50, height=6,
            relief="ridge", bd=2
        )
        self.drop_zone.pack(pady=10, padx=20, fill="x")

        if DND_AVAILABLE:
            self.drop_zone.drop_target_register(DND_FILES)
            self.drop_zone.dnd_bind("<<Drop>>", self.on_drop)

        select_btn = tk.Button(
            root, text="Выбрать файл(ы)", command=self.on_select,
            font=("Segoe UI", 11), bg="#0e639c", fg="white",
            activebackground="#1177bb", relief="flat", padx=10, pady=6
        )
        select_btn.pack(pady=5)

        self.status = tk.Label(
            root, text="", font=("Segoe UI", 9), fg="#888888",
            bg="#1e1e1e", wraplength=440, justify="left"
        )
        self.status.pack(pady=(15, 10), padx=20, fill="both", expand=True)

    def on_select(self):
        paths = filedialog.askopenfilenames(
            title="Выберите webm/mp4 файл(ы)",
            filetypes=[
                ("Media files", "*.webm *.mp4"),
                ("WebM files", "*.webm"),
                ("MP4 files", "*.mp4"),
                ("Все файлы", "*.*"),
            ]
        )
        if paths:
            self.process_files([Path(p) for p in paths])

    def on_drop(self, event):
        # tkinterdnd2 передаёт пути в фигурных скобках, если есть пробелы
        raw = self.root.tk.splitlist(event.data)
        paths = [Path(p) for p in raw if p.lower().endswith(SUPPORTED_EXTS)]
        if not paths:
            self.set_status("Перетащенные файлы не являются .webm / .mp4")
            return
        self.process_files(paths)

    def process_files(self, paths: list[Path]):
        self.set_status(f"Конвертация {len(paths)} файл(ов)...")
        thread = threading.Thread(target=self._convert_worker, args=(paths,), daemon=True)
        thread.start()

    def _convert_worker(self, paths: list[Path]):
        results = []
        for p in paths:
            ok, msg = convert_file(p)
            if ok:
                results.append(f"✔ {p.name} → {Path(msg).name}")
            else:
                results.append(f"✘ {p.name}: ошибка (см. консоль)")
                print(f"Ошибка при конвертации {p.name}:\n{msg}")
        self.root.after(0, self.set_status, "\n".join(results))

    def set_status(self, text: str):
        self.status.config(text=text)


def main():
    root = TkinterDnD.Tk() if DND_AVAILABLE else tk.Tk()
    app = ConverterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()