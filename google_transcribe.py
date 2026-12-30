"""Транскрибация аудио и разбивка по ролям через Gemini (Google AI Pro / API).

Двухэтапная схема (это устраняет «перестановку» текста, когда куски из начала
оказывались в конце):

Этап 1 — транскрибация без ролей.
    Аудио режется ffmpeg'ом на физические куски; каждый кусок транскрибируется
    в текст с локальными таймкодами. Глобальные таймкоды считаются из реальной
    длительности кусков (offset), поэтому хронология гарантирована.

Этап 2 — аналитика текста: разбивка по ролям.
    Готовый упорядоченный транскрипт отдаётся модели как ТЕКСТ; она анализирует
    диалог (вопросы-ответы, смены говорящего) и помечает каждый сегмент меткой
    «Спикер N», сохраняя согласованность нумерации от начала до конца.
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from media_utils import ensure_ffmpeg_on_path, ffmpeg_exe, media_duration
from transcriber import Utterance  # переиспользуем структуру реплики

DEFAULT_MODEL = "gemini-3.6-flash"
API = "https://generativelanguage.googleapis.com/v1beta"
UPLOAD_MIME = "audio/mpeg"
def _canon_speaker(mark: str | None) -> str:
    """Приводит любую метку спикера к единому виду 'Спикер N'.

    Модель непоследовательно пишет 'Голос1' то кириллицей, то латиницей ('Golos1'),
    иногда с пробелом ('Голос 1') или 'SPEAKER_1'. Иначе одни и те же люди
    считаются разными спикерами и размножаются в выводе.
    """
    n = ""
    m = re.search(r"(\d+)", mark or "")
    if m:
        n = m.group(1)
    return f"Спикер {n}".strip()


def _collapse_repeats(text: str, min_reps: int = 4) -> str:
    """Схлопывает «заевший» повтор одной фразы.

    Генеративные модели иногда зацикливаются и десятки раз подряд повторяют один
    и тот же кусок (известный ASR-баг). Ищем в тексте самый длинный фрагмент,
    повторённый подряд >= min_reps раз, и оставляем от него ОДНО вхождение.
    Порождает самый «длинный» возможный повтор — то, что обычно и заедает.

    Консервативно: трогаем только блоки длиной не менее 4 символов, повторённые
    не менее 4 раз, чтобы не резать нормативные повторы вроде «да, да, да».
    """
    n = len(text)
    best_removed = 0
    best: tuple[int, int, str] | None = None  # (start, end_after_unit, unit)
    # длина повторяемого блока
    for d in range(4, n // min_reps + 1):
        i = 0
        while i + d <= n:
            unit = text[i:i + d]
            cnt = 1
            j = i + d
            while j + d <= n and text[j:j + d] == unit:
                cnt += 1
                j += d
            if cnt >= min_reps:
                removed = (cnt - 1) * d  # сколько символов мусора уберём
                if removed > best_removed:
                    best_removed = removed
                    best = (i, j, unit)
            i = j if cnt > 1 else i + 1
    if best is None:
        return text
    i, j, unit = best
    return text[:i] + unit + text[j:]


def _clean_text(text: str) -> str:
    """Очищает текст реплики от заевших повторов (повторяет схлопывание до стабильного)."""
    while True:
        cleaned = _collapse_repeats(text)
        if cleaned == text:
            return cleaned
        text = cleaned


class ApiError(Exception):
    pass


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def gen_text(prompt: str, model: str, api_key: str, audio_b64: str | None = None,
             timeout: int = 600, retries: int = 3) -> str:
    """Один вызов generateContent. Возвращает текст ответа.

    Если audio_b64 передан — кладём inline-аудио; иначе (этап 2) — чисто текстовый запрос.
    """
    parts = [{"text": prompt}]
    if audio_b64:
        parts.append({"inlineData": {"mimeType": UPLOAD_MIME, "data": audio_b64}})
    body = json.dumps({"contents": [{"role": "user", "parts": parts}]}).encode()
    url = f"{API}/models/{model}:generateContent?key={api_key}"

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url, data=body, headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                d = json.load(resp)
            if "candidates" not in d or not d["candidates"]:
                blk = d.get("promptFeedback", {}).get("blockReason", "no candidates")
                raise ApiError(f"Модель не ответила (blockReason={blk})")
            return d["candidates"][0]["content"]["parts"][0]["text"]
        except urllib.error.HTTPError as e:
            last_err = e
            msg = e.read().decode(errors="replace")[:300]
            print(f"  [попытка {attempt}] HTTP {e.code}: {msg}", flush=True)
            if e.code in (429, 500, 503) and attempt < retries:
                time.sleep(8 * attempt)
                continue
            raise ApiError(f"Gemini API вернул {e.code}: {msg}") from e
        except Exception as e:  # сеть/таймаут
            last_err = e
            if attempt < retries:
                print(f"  [попытка {attempt}] {type(e).__name__}: {e}", flush=True)
                time.sleep(5 * attempt)
                continue
            raise ApiError(str(e)) from e
    raise ApiError(str(last_err)) from last_err


SEG_RE = re.compile(r"^\[?(\d{1,2}):(\d{2})\]?\s*(.*)$")


def _parse_segments(text: str, offset: float) -> list[Utterance]:
    """Этап 1: разбирает строки вида `[MM:SS] текст` (БЕЗ меток спикера) в сегменты.

    offset — глобальное время начала куска (сумма длительностей предыдущих кусков);
    таймкоды, которые даёт Gemini, локальные (от начала куска) => прибавляем offset.
    Возвращает сегменты с speaker="" (роли назначит этап 2).
    """
    out: list[Utterance] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        # Модель иногда всё же приписывает метку спикера — отрезаем её, текст оставляем.
        m = SEG_RE.match(line)
        if not m:
            continue
        mm, ss, body = int(m.group(1)), int(m.group(2)), (m.group(3) or "").strip()
        if not body:
            continue
        start = mm * 60 + ss + offset
        out.append(Utterance(start=start, end=start + 2.0, speaker="",
                             text=_clean_text(body)))
    return out


# Строка разметки ролей от модели. Терпима к разным форматам ответа:
#   "1: Спикер 1", "1. Спикер 1", "1) Спикер 1", "1 - Спикер 1", "1 — Спикер 1",
#   "**1**: Спикер 1", "Сегмент 1: Спикер 1", "1: Голос 1", "1: Speaker 1"
_ROLE_LINE_RE = re.compile(
    r"^\s*[-*•]*\s*(?:сегмент\s*)?(\d+)\s*[*]*\s*[.:：\-–—)]\s*[*]*\s*"
    r"(?:Спикер|Голос|Speaker|Участник)\s*[*]*\s*(\d+)",
    re.IGNORECASE,
)
# Запасной вариант: строка начинается с номера и где-то дальше есть «Спикер N»
_ROLE_LINE_LOOSE_RE = re.compile(
    r"^\s*[-*•]*\s*(?:сегмент\s*)?(\d+)\b.*?(?:Спикер|Голос|Speaker|Участник)\s*[*]*\s*(\d+)",
    re.IGNORECASE,
)


def _parse_role_mapping(resp: str, batch: list[int]) -> dict[int, str]:
    """Разбирает ответ модели этапа 2 в словарь {номер сегмента в пачке: 'Спикер N'}."""
    mapping: dict[int, str] = {}
    loose: dict[int, str] = {}
    for raw in resp.splitlines():
        line = raw.strip()
        m = _ROLE_LINE_RE.match(line)
        if m:
            mapping[int(m.group(1))] = f"Спикер {int(m.group(2))}"
            continue
        m = _ROLE_LINE_LOOSE_RE.match(line)
        if m:
            loose.setdefault(int(m.group(1)), f"Спикер {int(m.group(2))}")
    for k, v in loose.items():
        mapping.setdefault(k, v)
    return mapping


def _assign_roles(segments: list[Utterance], model: str, api_key: str,
                  batch_chars: int = 8000) -> list[Utterance]:
    """Этап 2: текстовый анализ готового транскрипта — присвоение ролей «Спикер N».

    Готовый упорядоченный текст (без аудио) отдаётся модели пачками; модель по
    содержанию диалога (вопросы-ответы, смены говорящего) помечает каждый сегмент.
    Нумерация спикеров сохраняется между пачками: на вход следующей пачке подаётся
    «портрет» уже встреченных спикеров (их первые слова), чтобы 1/2/3 не перепутались.

    Returns:
        Те же segments с заполненным speaker. Вернёт speaker="" для сегментов,
        которые модель не смогла разметить.
    """
    speaker_desc: dict[str, str] = {}  # "Спикер N" -> пример его речи (для согласованности)

    def _fmt(s: Utterance) -> str:
        m = int(s.start) // 60
        sec = int(s.start) % 60
        return f"{m}:{sec:02d}"

    idx = 0
    n = len(segments)
    label = [""] * n
    batch_no = 0
    while idx < n:
        batch_no += 1
        batch: list[int] = []
        chars = 0
        while idx < n and chars + len(segments[idx].text or "") <= batch_chars:
            batch.append(idx)
            chars += len(segments[idx].text or "")
            idx += 1
        if not batch:  # очень длинный сегмент не влезает один — берём его целиком
            batch.append(idx)
            idx += 1

        lines = "\n".join(f"{k + 1}. [{_fmt(segments[k])}] {segments[k].text}" for k in batch)
        hint = ""
        if speaker_desc:
            hint = (" Ранее в этой встрече уже были спикеры: " +
                    ", ".join(f"{k} говорит про: \"{v}\"" for k, v in list(speaker_desc.items())[:6]) +
                    ". Если видишь того же человека — назначь ему ТОТ ЖЕ номер.")

        prompt = (
            "Ты — аналитик встречи/интервью. Ниже пронумерованные сегменты расшифровки "
            f"(в хронологическом порядке, это фрагмент {batch_no}). Проанализируй диалог "
            "и определи по содержанию, кто говорит в каждом сегменте (сколько людей — непонятно, "
            "обычно 2–4)." + hint +
            "\nПравила:\n"
            "1) Отвечай ТОЛЬКО строками в формате: <номер сегмента>: Спикер <N>\n"
            "2) Одному и тому же человеку — один и тот же номер во ВСЕЙ встрече.\n"
            "3) Номера начинай с 1 и используй последовательно; не создавай новых номеров "
            "для уже известных людей.\n"
            "4) Размечай КАЖДЫЙ сегмент из списка ниже.\n"
            "5) НИКАКОГО пояснительного текста, только строки формата.\n\n"
            "Сегменты:\n" + lines
        )
        resp = gen_text(prompt, model, api_key)

        mapping = _parse_role_mapping(resp, batch)
        matched = sum(1 for k in batch if mapping.get(k + 1))
        if matched < len(batch) * 0.5:
            # Ответ не в ожидаемом формате — один повтор с более строгим напоминанием
            print(f"  [роли] распознано {matched}/{len(batch)} строк — повторяю запрос",
                  flush=True)
            print("  [роли] образец ответа: " +
                  " | ".join(resp.splitlines()[:3])[:300], flush=True)
            resp = gen_text(
                prompt + "\n\nВАЖНО: формат ответа строго «1: Спикер 1», "
                "по одной строке на сегмент, без маркдауна и пояснений.",
                model, api_key,
            )
            mapping = _parse_role_mapping(resp, batch)

        # применяем к локальным позициям батча (k — глобальный индекс, в промпте k+1)
        for pos, k in enumerate(batch):
            spk = mapping.get(k + 1, "")
            if spk:
                label[k] = spk
            else:
                label[k] = ""  # модель пропустила — оставим без роли

        # обновляем «портреты» спикеров для следующих пачек по размеченным сегментам
        for k, spk in zip(batch, [label[k] for k in batch]):
            if spk and spk not in speaker_desc and (segments[k].text or "").strip():
                speaker_desc[spk] = segments[k].text[:60]

        print(f"  [роли] размечено {len(batch)} сегментов текста, всего {len(label) - label.count('')}",
              flush=True)

    for k, s in enumerate(segments):
        s.speaker = label[k]
    return [s for s in segments if (s.text or "").strip()]


_SPEAKER_MERGE_RE = re.compile(r"^Спикер\s*(\d+)\s*[=:]\s*Спикер\s*(\d+)", re.IGNORECASE)


def _consolidate_speakers(segments: list[Utterance], model: str, api_key: str,
                          ) -> list[Utterance]:
    """Этап 2.5: консолидация спикеров.

    Побочный эффект покадровой разметки — одному реальному человеку могут быть
    присвоены несколько разных меток «Спикер N» (особенно на стыке пачек текста,
    где модель «заводит» новые номера). Здесь по каждой метке собираем примеры
    речи и одним маленьким запросом просим модель объединить дубликаты, затем
    переобозначаем сегменты и плотно перенумеровываем 1..K.

    Число меток маленькое, поэтому запрос не зависит от длины транскрипта.
    """
    order: list[str] = []
    for u in segments:
        spk = u.speaker
        if spk and spk not in order:
            order.append(spk)
    if len(order) <= 1:
        return segments

    def _samples(spk: str, limit: int = 3) -> list[str]:
        txts = [u.text for u in segments
                if u.speaker == spk and (u.text or "").strip()]
        picked: list[str] = []
        size = len(txts)
        for i in (0, size // 2, size - 1):
            if txts[i] not in picked:
                picked.append(txts[i])
        return [t[:90] for t in picked[:limit]] or ["—"]

    blocks = []
    for spk in order:
        n = sum(1 for u in segments if u.speaker == spk)
        samples = "\n  ".join(f"• «{s}»" for s in _samples(spk))
        blocks.append(f"{spk} (реплик: {n}):\n  {samples}\n")

    prompt = (
        "Ты анализируешь автоматически размеченную расшифровку. Автоматика могла "
        "присвоить одному реальному человеку НЕСКОЛЬКО разных меток «Спикер N». "
        "Ниже — каждый встреченный спикер с примерами его реплик.\n\n"
        + "\n".join(blocks) +
        "\nЗадача: определить, сколько на самом деле РАЗНЫХ людей, и объединить дубликаты.\n"
        "Правила:\n"
        "1) Если две метки — реально один и тот же человек (похожая манера речи, роль, "
        "контекст) — объедини их.\n"
        "2) Не объединяй без веской причины разных людей.\n"
        "3) Верни по одной строке на метку. Для объединения: Спикер A = Спикер B (слить A в B). "
        "Для самостоятельной метки: просто Спикер N.\n"
        "4) Используй в ответе ТОЛЬКО метки из списка выше, без пояснений.\n"
    )
    resp = gen_text(prompt, model, api_key)

    parent = {spk: spk for spk in order}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    changed = False
    for raw in resp.splitlines():
        m = _SPEAKER_MERGE_RE.match(raw.strip())
        if not m:
            continue
        a, b = f"Спикер {int(m.group(1))}", f"Спикер {int(m.group(2))}"
        if a not in parent or b not in parent:
            continue
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
            changed = True
    if not changed:
        return segments  # модель не нашла дубликатов — оставляем как есть

    # каноническая метка компоненты = та, что встретилась первой
    canon: dict[str, str] = {}
    for spk in order:
        canon.setdefault(find(spk), spk)
    target = {spk: canon[find(spk)] for spk in order}

    # плотная перенумерация 1..K по первому появлению в хронологии
    renumber: dict[str, str] = {}
    cur = 1
    for u in sorted(segments, key=lambda x: x.start):
        spk = target.get(u.speaker)
        if spk and spk not in renumber:
            renumber[spk] = f"Спикер {cur}"
            cur += 1

    for u in segments:
        if u.speaker in target:
            u.speaker = renumber[target[u.speaker]]

    print(f"  [роли] консолидация: {len(order)} меток -> {cur - 1} реальных спикеров",
          flush=True)
    return segments


_HF_DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"


def _diarize_local(audio_path: str | Path, hf_token: str,
                   device: str | None = None) -> list[tuple[float, float, str]]:
    """Локальная диаризация голосов через pyannote 3.1 (напрямую, не через whisperx).

    Возвращает список (start, end, метка_спикера) — кто и когда говорил.
    Это объективное «сколько спикеров», посчитанное по отпечаткам голоса,
    а не по фантазии LLM. На первой загрузке качает модели (нужен HF-токен,
    доступ к {_HF_DIARIZATION_MODEL} и pyannote/segmentation-3.0).

    Используем модель 3.1 напрямую, т.к. обёртка whisperx по умолчанию тянет
    другую gated-модель (speaker-diarization-community-1), на которую нет доступа.
    """
    ensure_ffmpeg_on_path()  # whisperx.load_audio вызывает `ffmpeg` по имени
    import torch
    import whisperx
    from pyannote.audio import Pipeline
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    # whisperx.load_audio возвращает float32 numpy 16 кГц моно (надёжно работает
    # в отличие от встроенного декодера pyannote/torchcodec).
    audio_np = whisperx.load_audio(str(audio_path), 16000)
    waveform = torch.from_numpy(audio_np)[None, :]  # (1, N)
    pipe = Pipeline.from_pretrained(_HF_DIARIZATION_MODEL, token=hf_token).to(torch.device(device))
    result = pipe({"waveform": waveform, "sample_rate": 16000})

    # в новых версиях pyannote возвращается DiarizeOutput, а не Annotation
    if hasattr(result, "speaker_diarization"):
        result = result.speaker_diarization

    out: list[tuple[float, float, str]] = []
    for seg, _, spk in result.itertracks(yield_label=True):
        out.append((float(seg.start), float(seg.end), str(spk)))
    return sorted(out, key=lambda x: x[0])


def _assign_by_diarization(segments: list[Utterance],
                           diar: list[tuple[float, float, str]]) -> list[Utterance]:
    """Привязывает готовые реплики (текст от Gemini) к голосам из диаризации по времени.

    Каждой реплике присваивается спикер того голоса, под который попадает её середина
    (или максимально перекрывающийся), затем метки плотно перенумеровываются «Спикер N».
    """
    import bisect
    segs = sorted(segments, key=lambda u: u.start)
    diar = sorted(diar, key=lambda d: d[0])
    starts = [d[0] for d in diar]

    def speaker_for(u: Utterance) -> str | None:
        mid = (u.start + u.end) / 2.0
        i = bisect.bisect_right(starts, mid) - 1
        if i >= 0 and starts[i] <= mid <= diar[i][1]:
            return diar[i][2]
        best, best_ov = None, -1.0
        for s, e, spk in diar:
            ov = min(u.end, e) - max(u.start, s)
            if ov > best_ov:
                best_ov, best = ov, spk
        return best

    mapping: dict[str, str] = {}
    cur = 1
    final: list[Utterance] = []
    for u in segs:
        l = speaker_for(u)
        if not l:
            continue
        if l not in mapping:
            mapping[l] = f"Спикер {cur}"
            cur += 1
        u.speaker = mapping[l]
        final.append(u)
    print(f"  [голос] диаризация: {len(mapping)} реальных спикеров по аудио", flush=True)
    return final


def transcribe_gemini(
    audio_path: str | Path,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    chunk_seconds: int = 900,
    keep_work: bool = False,
    chunk_delay: float = 15.0,
    role_batch_chars: int = 8000,
    hf_token: str | None = None,
) -> list[Utterance]:
    """Двухэтапная транскрибация: текст без ролей -> аналитическая разбивка по ролям.

    Этап 1: аудио режется ffmpeg'ом на физические куски, каждый кусок
    транскрибируется в текст с локальными таймкодами. Глобальное время
    = сумма реальных длительностей предыдущих кусков => хронология гарантирована
    (модель не «переставляет» текст, потому что не ей задаются таймкоды).

    Этап 2: готовый упорядоченный транскрипт отдаётся модели как ТЕКСТ; она
    анализирует диалог и помечает каждый сегмент «Спикер N».

    Returns:
        Список Utterance (speaker заполнен, отсортирован по времени начала).
    """
    api_key = api_key or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ApiError("Нет API-ключа. Передайте --api-key или GOOGLE_API_KEY в окружении.")
    hf_token = hf_token or os.environ.get("HF_TOKEN")

    audio = Path(audio_path)
    if not audio.exists():
        raise FileNotFoundError(f"Аудиофайл не найден: {audio}")

    ffmpeg = ffmpeg_exe()  # системный из PATH или встроенный imageio-ffmpeg

    tmp = Path(tempfile.mkdtemp(prefix="gmchunk_"))
    try:
        # ----- Этап 1: транскрибация по физическим кускам (без ролей) -----
        pattern = str(tmp / "chunk_%03d.mp3")
        cmd = [
            ffmpeg, "-y", "-i", str(audio), "-ac", "1", "-ar", "16000",
            "-f", "segment", "-segment_time", str(chunk_seconds),
            "-c:a", "libmp3lame", "-q:a", "5", pattern,
        ]
        subprocess.run(cmd, check=True, capture_output=True)

        # ffmpeg при делении «ровно по границе» может создать в конце пустой
        # огрызок длиной в доли секунды — такие куски отбрасываем.
        chunks = [c for c in sorted(tmp.glob("chunk_*.mp3")) if _duration(c) > 0.25]
        if not chunks:
            raise ApiError("ffmpeg не создал ни одного куска.")
        chunk_label = (f"{chunk_seconds // 60} мин" if chunk_seconds >= 60
                       else f"{chunk_seconds} с")
        print(f"Этап 1: разбито на {len(chunks)} кусков по {chunk_label}", flush=True)

        segments: list[Utterance] = []

        # Офсет куска = сумма длительностей всех предыдущих кусков (реальные таймкоды).
        def _chunk_offset(idx: int) -> float:
            return sum(_duration(c) for c in chunks[:idx])

        for i, ch in enumerate(chunks):
            index = int(ch.stem.split("_")[1])
            global_start = _chunk_offset(index)

            # Resume: если частичный результат уже сохранён — пропускаем (не жжём квоту).
            pfile = tmp / ("partial_%02d.json" % index)
            if pfile.exists():
                try:
                    part = json.loads(pfile.read_text(encoding="utf-8"))
                    segments.extend(Utterance(**line) for line in part["lines"])
                    print(f"  [{i + 1}/{len(chunks)}] кусок {ch.name} — уже готов, пропускаю", flush=True)
                    continue
                except Exception as exc:  # битый файл — перетранскрибируем
                    print(f"  частичный файл повреждён, перетранскрибирую: {exc}", flush=True)

            b64 = _b64(ch)
            print(f"[{i + 1}/{len(chunks)}] кусок {ch.name} "
                  f"({_duration(ch):.0f}с) -> Gemini...", flush=True)

            prompt = (
                "Ты транскрибируешь интервью/встречу. Это кусок "
                f"{i + 1} из {len(chunks)} общего аудио.\n"
                "Строгие требования к формату:\n"
                "1) КАЖДЫЙ речевой фрагмент — ОТДЕЛЬНАЯ строка (по сменам говорящего).\n"
                "2) Каждая строка начинается с времени от начала ЭТОГО куска: [MM:SS] \n"
                "3) После времени пиши ТОЛЬКО текст, БЕЗ меток спикера.\n"
                "4) Не выдумывай текст, которого нет в этом куске; не повторяй фразы.\n"
                "5) Не добавляй вступлений, пояснений, заголовков.\n"
                "Выводи ТОЛЬКО строки в формате [MM:SS] текст, каждая на новой строке."
            )
            text = gen_text(prompt, model, api_key, audio_b64=b64)

            uts = _parse_segments(text, global_start)
            segments.extend(uts)

            # Сохраняем частичный результат куска, чтобы можно было докачать после сбоя.
            try:
                pfile.write_text(
                    json.dumps({"lines": [u.to_dict() for u in uts]},
                               ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception as exc:
                print(f"  не удалось сохранить частичный результат: {exc}", flush=True)

            if i != len(chunks) - 1 and chunk_delay:
                print(f"  пауза {chunk_delay:.0f}с (бережём квоту)...", flush=True)
                time.sleep(chunk_delay)

        segments = sorted(segments, key=lambda x: x.start)
        if not segments:
            raise ApiError("Этап 1: ничего не распознано.")

        # ----- Этап 2: роли (кто когда говорил) -----
        # Приоритет — локальная диаризация по голосу (объективное число спикеров).
        # Если HF-токена нет или диаризация не удалась — фолбэк на текстовый анализ.
        assigned = False
        if hf_token:
            print("Этап 2: локальная диаризация голосов (pyannote)...", flush=True)
            try:
                diar = _diarize_local(audio, hf_token)
                if diar:
                    segments = _assign_by_diarization(segments, diar)
                    assigned = any(u.speaker for u in segments)
            except Exception as exc:
                print(f"  диаризация не удалась: {exc}", flush=True)
                print("  откат на текстовый анализ ролей...", flush=True)
        if not assigned:
            print(f"Этап 2: размечаю роли по тексту ({len(segments)} сегментов)...", flush=True)
            segments = _assign_roles(segments, model, api_key, batch_chars=role_batch_chars)

            # ----- Этап 2.5: объединение дубликатов (5 меток -> 3 человека) -----
            segments = _consolidate_speakers(segments, model, api_key)

        # ----- Склейка соседних реплик одного спикера + чистка повторов -----
        merged: list[Utterance] = []
        cur: Utterance | None = None
        for u in sorted(segments, key=lambda x: x.start):
            if not u.speaker:  # без роли — не склеиваем с соседними
                if cur:
                    merged.append(cur)
                    cur = None
                merged.append(u)
                continue
            if cur and cur.speaker == u.speaker and u.start <= cur.end + 4.0:
                cur.text = (cur.text + " " + u.text).strip()
                cur.end = u.end
            else:
                if cur:
                    merged.append(cur)
                cur = Utterance(start=u.start, end=u.end, speaker=u.speaker, text=u.text)
        if cur:
            merged.append(cur)

        final = sorted(merged, key=lambda x: x.start)
        for u in final:
            u.text = _clean_text(u.text)  # убираем заевшие повторы фраз
        return final
    finally:
        if not keep_work:
            import shutil as _sh
            _sh.rmtree(tmp, ignore_errors=True)


# Совместимость: старый код мог вызывать transcribe_gemini_files.
def transcribe_gemini_files(*args, **kwargs) -> list[Utterance]:
    """Files-режим заменён двуэтапной схемой — это синтаксический псевдоним."""
    return transcribe_gemini(*args, **kwargs)


def _duration(path: Path) -> float:
    return media_duration(path)
