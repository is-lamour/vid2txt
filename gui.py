"""Графический интерфейс (tkinter) для транскрибации аудио по ролям и таймкодам.

Возможности:
- выбор файла через диалог или drag & drop прямо в окно,
- поле для API-ключа (виден/скрыт, сохраняется в отдельном файле),
- живой лог хода работы внутри окна,
- результат: PDF (+ TXT) рядом с исходным аудио, кнопка «Открыть папку».

Запуск:
    python gui.py
"""
from __future__ import annotations

import os
import sys
import threading
import traceback
import webbrowser
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

import google_transcribe as gt
from pdf_writer import generate_pdf, _format_ts

# Хранение API-ключа. Приоритет: env-переменная -> системное хранилище секретов
# через keyring (Windows Credential Manager / macOS Keychain / Linux Secret Service)
# -> файл в профиле пользователя (вне папки проекта). Всё — чтобы ключ не лежал
# в репозитории/проекте.
try:
    import keyring
    _HAS_KEYRING = True
except Exception:
    _HAS_KEYRING = False

_KEYRING_SVC = "mp3txt"
_KEYRING_ACCT = "gemini_api_key"


def _user_key_file() -> Path:
    """Путь к файлу с ключом в профиле пользователя (вне папки проекта).

    Windows: %APPDATA%\\mp3txt\\.api_key
    macOS:   ~/Library/Application Support/mp3txt/.api_key
    Linux:   $XDG_CONFIG_HOME/mp3txt/.api_key (или ~/.config)
    """
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif os.name == "nt":
        base = Path(os.environ.get("APPDATA") or Path.home())
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return base / "mp3txt" / ".api_key"


def _load_key() -> str | None:
    env = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if env:
        return env
    if _HAS_KEYRING:
        try:
            k = keyring.get_password(_KEYRING_SVC, _KEYRING_ACCT)
            if k:
                return k
        except Exception:
            pass
    f = _user_key_file()
    if f.exists():
        k = f.read_text(encoding="utf-8").strip()
        if k:
            return k
    return None


def _save_key(key: str) -> bool:
    key = key.strip()
    if not key:
        return False
    if _HAS_KEYRING:
        try:
            keyring.set_password(_KEYRING_SVC, _KEYRING_ACCT, key)
            return True
        except Exception:
            pass
    try:
        f = _user_key_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(key, encoding="utf-8")
        return True
    except Exception:
        return False

# Опциональный drag&drop (tkinterdnd2). Если нет — интерфейс работает без него.
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    _DND = True
except Exception:
    _DND = False

AUDIO_EXTS = (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".mp4", ".webm", ".opus",
              ".mkv", ".mov", ".m4v", ".avi")
DEFAULT_KEY_HINT = "вставьте API-ключ…"
# Шрифты: на macOS нет Segoe UI / Consolas — берём системные
UI_FONT = "Helvetica Neue" if sys.platform == "darwin" else "Segoe UI"
MONO_FONT = "Menlo" if sys.platform == "darwin" else "Consolas"


class App:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.audio_path: Path | None = None
        self.worker: threading.Thread | None = None
        self.show_key = False

        root.title("Транскрибация аудио → PDF (по ролям и таймкодам)")
        root.geometry("720x640")
        root.minsize(600, 520)

        self._build()
        self._load_key()

    # ---------- построение интерфейса ----------
    def _build(self) -> None:
        pad = {"padx": 14, "pady": 6}

        # Заголовок
        header = tk.Frame(self.root)
        header.pack(fill="x", pady=(12, 4), padx=14)
        tk.Label(header, text="Аудио → текст по ролям и таймкодам",
                 font=(UI_FONT, 15, "bold")).pack(anchor="w")
        tk.Label(header, text="WhisperX/Gemini (Google AI) · готово к работе",
                 fg="#666").pack(anchor="w")

        # --- Дроп-зона ---
        self.drop = tk.Label(
            self.root, text="Перетащите аудиофайл сюда\nили нажмите «Выбрать файл…»",
            relief="groove", bd=2, bg="#f4f6f8", fg="#444",
            font=(UI_FONT, 11), height=4, cursor="hand2",
        )
        self.drop.pack(fill="x", padx=14, pady=4)
        self.drop.bind("<Button-1>", lambda _e: self.choose_file())
        if _DND:
            self.drop.drop_target_register(DND_FILES)
            self.drop.dnd_bind("<<Drop>>", self.on_drop)
            # подсветка при наведении
            self.drop.dnd_bind("<<DropEnter>>", lambda _e: self.drop.configure(bg="#e3ecf5"))
            self.drop.dnd_bind("<<DropLeave>>", lambda _e: self.drop.configure(bg="#f4f6f8"))

        # Выбранный файл
        self.file_label = tk.Label(self.root, text="Файл не выбран", fg="#888", anchor="w")
        self.file_label.pack(fill="x", padx=14)

        # Кнопки выбора
        btns = tk.Frame(self.root)
        btns.pack(fill="x", padx=14, pady=2)
        ttk.Button(btns, text="Выбрать файл…", command=self.choose_file).pack(side="left")
        ttk.Button(btns, text="Очистить", command=self.clear_file).pack(side="left", padx=6)

        # --- Настройки ---
        settings = tk.LabelFrame(self.root, text="Настройки", padx=10, pady=8)
        settings.pack(fill="x", **pad)

        # API-ключ
        row_key = tk.Frame(settings)
        row_key.pack(fill="x", pady=2)
        tk.Label(row_key, text="API-ключ Gemini:").pack(side="left")
        self.key_var = tk.StringVar(value=DEFAULT_KEY_HINT)
        self.key_entry = tk.Entry(row_key, textvariable=self.key_var, show="*", width=42)
        self.key_entry.pack(side="left", padx=6, fill="x", expand=True)
        ttk.Button(row_key, text="👁", width=3, command=self.toggle_key).pack(side="left")

        # Параметры
        row3 = tk.Frame(settings)
        row3.pack(fill="x", pady=2)
        tk.Label(row3, text="Длина окна, мин:").pack(side="left")
        self.chunk_var = tk.IntVar(value=15)
        ttk.Spinbox(row3, from_=5, to=60, increment=5, textvariable=self.chunk_var,
                    width=5).pack(side="left", padx=4)
        self.txt_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row3, text="доп. TXT", variable=self.txt_var).pack(side="left", padx=12)
        self.title_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row3, text="Заголовок = имя файла", variable=self.title_var).pack(side="left")

        # Модель
        row4 = tk.Frame(settings)
        row4.pack(fill="x", pady=2)
        tk.Label(row4, text="Модель:").pack(side="left")
        self.model_var = tk.StringVar(value=gt.DEFAULT_MODEL)
        models = [
            (gt.DEFAULT_MODEL, "3.6-flash — баланс качества/цены (по умолч.)"),
            ("gemini-3-flash-preview", "3-flash-preview — качественно и быстро (дороже)"),
            ("gemini-3.5-flash-lite", "3.5-flash-lite — дешевле (~2.5×), почти то же"),
            ("gemini-2.5-flash-lite", "2.5-flash-lite — самый дешёвый, старше/рискованно"),
            ("gemini-2.5-flash", "2.5-flash — проверенный, но выше цена"),
        ]
        self.model_cb = ttk.Combobox(row4, textvariable=self.model_var, state="readonly",
                                     values=[m[0] for m in models], width=18)
        self.model_cb.pack(side="left", padx=6)
        tk.Label(row4, text=" (цены и доступность — см. ai.google.dev)",
                 fg="#888").pack(side="left")

        # --- Кнопки запуска ---
        actions = tk.Frame(self.root)
        actions.pack(fill="x", padx=14, pady=4)
        self.run_btn = ttk.Button(actions, text="▶ Начать транскрибацию", command=self.start)
        self.run_btn.pack(side="left")
        self.open_btn = ttk.Button(actions, text="📂 Открыть папку", command=self.open_folder,
                                   state="disabled")
        self.open_btn.pack(side="left", padx=6)
        self.progress = ttk.Progressbar(actions, mode="indeterminate", length=200)
        self.progress.pack(side="right", fill="x", expand=True, padx=(10, 0))

        # --- Лог ---
        log_frame = tk.LabelFrame(self.root, text="Лог", padx=8, pady=6)
        log_frame.pack(fill="both", expand=True, padx=14, pady=8)
        log_head = tk.Frame(log_frame)
        log_head.pack(fill="x")
        ttk.Button(log_head, text="📋 Копировать лог", command=self.copy_log).pack(side="right")
        # state="normal", но ввод блокируется: так текст можно выделять и копировать
        # (при state="disabled" выделение/копирование в tkinter не работают).
        self.log = scrolledtext.ScrolledText(log_frame, height=12,
                                             font=(MONO_FONT, 9), wrap="word")
        self.log.bind("<Key>", self._ro_key)
        self.log.pack(fill="both", expand=True, pady=(4, 0))

    # ---------- вспомогательное ----------
    def _ro_key(self, event) -> str | None:
        """Делает лог read-only, но даёт выделять и копировать (Ctrl+C/Ctrl+A)."""
        if event.keysym in ("BackSpace", "Delete", "Return", "Tab"):
            return "break"
        if event.char and event.char.isprintable():  # обычный ввод символов
            return "break"
        return None  # навигация, Ctrl+C/A, Shift+стрелки — пропускаем

    def copy_log(self) -> None:
        try:
            txt = self.log.get("1.0", "end-1c")
        except tk.TclError:
            txt = ""
        if txt:
            self.root.clipboard_clear()
            self.root.clipboard_append(txt)

    def _log(self, msg: str) -> None:
        self.log.insert("end", msg + "\n")
        self.log.see("end")
        self.root.update_idletasks()

    def _load_key(self) -> None:
        saved = _load_key()
        if saved:
            self.key_var.set(saved)

    def _save_key(self, key: str) -> None:
        _save_key(key)

    def toggle_key(self) -> None:
        self.show_key = not self.show_key
        self.key_entry.configure(show="" if self.show_key else "*")

    def choose_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Выберите аудиофайл",
            filetypes=[("Аудио", " ".join("*" + e for e in AUDIO_EXTS)), ("Все файлы", "*.*")],
        )
        if path:
            self.set_file(path)

    def on_drop(self, event) -> None:
        # tkinterdnd2 отдаёт список: {путь} {путь} ...
        files = self.root.tk.splitlist(event.data)
        if files:
            self.set_file(files[0])
        self.drop.configure(bg="#f4f6f8")

    def set_file(self, path: str) -> None:
        p = Path(path)
        if p.is_dir():
            return
        self.audio_path = p
        self.file_label.configure(text=f"Файл: {p.name}  ({p.stat().st_size // 1024 // 1024} МБ)",
                                  fg="#222")

    def clear_file(self) -> None:
        self.audio_path = None
        self.file_label.configure(text="Файл не выбран", fg="#888")

    def open_folder(self) -> None:
        if self.audio_path and self.audio_path.parent.exists():
            try:
                webbrowser.open(self.audio_path.parent.as_uri())
            except Exception:
                pass

    # ---------- запуск ----------
    def start(self) -> None:
        if self.worker and self.worker.is_alive():
            messagebox.showinfo("Уже идёт", "Транскрибация уже выполняется. Подождите.")
            return
        if not self.audio_path:
            messagebox.showwarning("Нет файла", "Сначала выберите или перетащите аудиофайл.")
            return
        key = self.key_var.get().strip()
        if not key or key == DEFAULT_KEY_HINT:
            messagebox.showwarning("Нет ключа", "Введите API-ключ Gemini (AI Studio).")
            return
        self._save_key(key)

        self.run_btn.configure(state="disabled")
        self.open_btn.configure(state="disabled")
        self.progress.start(12)
        self._log("=" * 50)
        self._log(f"Начинаю: {self.audio_path.name}")
        self._log(f"Модель: {self.model_var.get()} · окно={self.chunk_var.get()} мин "
                  "(2 этапа: транскрибация → роли)")

        self.worker = threading.Thread(target=self._work, args=(key,), daemon=True)
        self.worker.start()

    def _work(self, key: str) -> None:
        try:
            uts = gt.transcribe_gemini(
                self.audio_path,
                api_key=key,
                model=self.model_var.get(),
                chunk_seconds=self.chunk_var.get() * 60,
                chunk_delay=15.0,
                keep_work=False,
            )
            if not uts:
                self._finish_error("Ничего не распознано (пустой результат).")
                return

            title = self.audio_path.stem if self.title_var.get() else "Транскрипция (Gemini)"
            pdf = generate_pdf(uts, self.audio_path.with_suffix(".gemini.pdf"), title=title)
            self._log(f"PDF готов: {pdf}")
            if self.txt_var.get():
                self._write_txt(uts, self.audio_path.with_suffix(".gemini.txt"))
            self._log(f"Готово! Реплик: {len(uts)}. Спикеры: "
                      + ", ".join(sorted({u.speaker for u in uts})))
            self.root.after(0, self._finish_ok)
        except Exception as exc:
            self._log(traceback.format_exc())
            self._finish_error(str(exc))

    def _write_txt(self, uts, out: Path) -> None:
        lines = [f"{_format_ts(u.start)}-{_format_ts(u.end)} {u.speaker}: {u.text}" for u in uts]
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._log(f"TXT готов: {out}")

    def _finish_ok(self) -> None:
        self.progress.stop()
        self.run_btn.configure(state="normal")
        self.open_btn.configure(state="normal")

    def _finish_error(self, msg: str) -> None:
        self._log(f"Ошибка: {msg}")
        self.progress.stop()
        self.run_btn.configure(state="normal")


def main() -> int:
    # Проверка tkinter в этой среде (GUI можно запускать только в интерактивной сессии).
    try:
        if _DND:
            root = TkinterDnD.Tk()
        else:
            root = tk.Tk()
    except Exception as exc:
        print(f"Не удалось открыть окно (tkinter недоступен?): {exc}", file=sys.stderr)
        return 1
    App(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
