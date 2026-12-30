"""Генерация PDF-документа из реплик с диаризацией."""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape as _xml_escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from transcriber import Utterance, _format_ts

SPEAKER_COLORS = [
    colors.HexColor("#1f77b4"),
    colors.HexColor("#d62728"),
    colors.HexColor("#2ca02c"),
    colors.HexColor("#9467bd"),
    colors.HexColor("#8c564b"),
    colors.HexColor("#e377c2"),
    colors.HexColor("#7f7f7f"),
]


def _register_font() -> str:
    """Регистрирует шрифт с поддержкой кириллицы (Windows / macOS / Linux)."""
    import reportlab

    rl_dir = Path(reportlab.__file__).parent
    candidates = [
        # Windows
        Path("C:/Windows/Fonts/DejaVuSans.ttf"),
        Path("C:/Windows/Fonts/Arial.ttf"),
        # macOS
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
        Path("/Library/Fonts/Arial.ttf"),
        Path("/System/Library/Fonts/Supplemental/Verdana.ttf"),
        # Linux
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
        # Шрифты из комплекта reportlab (Vera кириллицу не покрывает — только запасной вариант)
        rl_dir / "fonts" / "DejaVuSans.ttf",
        rl_dir / "fonts" / "ReportLab_DejaVuSans.ttf",
    ]
    for candidate in candidates:
        if candidate.exists():
            try:
                pdfmetrics.registerFont(TTFont("Cyrillic", str(candidate)))
                return "Cyrillic"
            except Exception:
                continue
    return "Helvetica"


def generate_pdf(utterances: list[Utterance], output: str | Path, title: str = "Транскрипция") -> Path:
    """Создаёт PDF с репликами по спикерам и таймкодами.

    Returns:
        Путь к созданному PDF-файлу.
    """
    font = _register_font()
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        title=title,
    )

    styles = {
        "title": ParagraphStyle(
            "title", fontName=font, fontSize=18, leading=22, spaceAfter=12
        ),
        "speaker": ParagraphStyle(
            "speaker", fontName=font, fontSize=12, leading=15, spaceBefore=8
        ),
        "body": ParagraphStyle(
            "body", fontName=font, fontSize=11, leading=16, spaceAfter=4
        ),
    }

    story = [Paragraph(_xml_escape(title), styles["title"]), Spacer(1, 6)]

    color_index = 0
    speaker_color: dict[str, colors.Color] = {}
    for u in utterances:
        if u.speaker not in speaker_color:
            speaker_color[u.speaker] = SPEAKER_COLORS[color_index % len(SPEAKER_COLORS)]
            color_index += 1

    for u in utterances:
        c = speaker_color[u.speaker]
        head = Paragraph(
            f'<font color="{c.hexval()}">{_xml_escape(u.speaker)}</font> '
            f'<font color="#888888">{_format_ts(u.start)} – {_format_ts(u.end)}</font>',
            styles["speaker"],
        )
        body = Paragraph(_xml_escape(u.text), styles["body"])
        story.append(head)
        story.append(body)

    doc.build(story)
    return out
