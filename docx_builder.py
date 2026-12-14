"""Build the proposal .docx from the section rows stored in SQLite."""
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_COLOR_INDEX

# Splits text so that each "[TO CONFIRM: ...]" marker becomes its own piece.
TO_CONFIRM = re.compile(r"(\[TO CONFIRM:[^\]]*\])")


def _add_text(paragraph, text: str) -> None:
    """Add text to a paragraph, highlighting [TO CONFIRM: ...] markers so they stand out."""
    text = text.replace("**", "")  # the model sometimes adds markdown bold despite instructions
    for piece in TO_CONFIRM.split(text):
        if piece:
            run = paragraph.add_run(piece)
            if TO_CONFIRM.fullmatch(piece):
                run.font.highlight_color = WD_COLOR_INDEX.YELLOW


def _add_content(document, content: str) -> None:
    """Paragraphs are separated by blank lines; lines starting with '- ' or '* ' are bullets.

    Consecutive plain lines in one paragraph (e.g. 'Month 1: ...' / 'Month 2: ...') keep
    their line breaks.
    """
    for block in re.split(r"\n\s*\n", content.strip()):
        paragraph = None
        for line in block.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(("- ", "* ")):
                _add_text(document.add_paragraph(style="List Bullet"), line[2:])
                paragraph = None
            elif paragraph is None:
                paragraph = document.add_paragraph()
                _add_text(paragraph, line)
            else:
                paragraph.add_run().add_break()
                _add_text(paragraph, line)


def build_docx(sections: list[dict], path: str | Path) -> Path:
    """sections: [{key, title, content}] in order. The first is the cover (title style)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    document = Document()
    for i, section in enumerate(sections):
        document.add_heading(section["title"], level=0 if i == 0 else 1)
        _add_content(document, section["content"])
        if i == 0:
            document.add_page_break()  # the cover is a page of its own
    document.save(path)
    return path
