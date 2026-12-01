"""A printable PDF of plain text (Day 137), written by hand with the standard library:
A4 pages, Helvetica and Helvetica-Bold (built into every PDF reader), lines wrapped,
pages broken. No pictures and no tables: a dossier is words and numbers.

A PDF file is numbered objects (the catalog, the page list, the fonts, each page and its
text), then a table of where each object starts, so a reader can jump to any of them.
"""

WIDTH = 595  # A4, in points (1/72 inch)
HEIGHT = 842
MARGIN = 50
STYLES = {  # style -> (font, size, characters on a line)
    "title": ("F2", 16, 56),
    "heading": ("F2", 12, 76),
    "body": ("F1", 10, 95),
    "small": ("F1", 8, 118),
}


def _plain(text: str) -> str:
    """What the built-in fonts can draw: dashes and quotes made plain, the rest '?'."""
    swaps = {"–": "-", "—": "-", "‘": "'", "’": "'", "“": '"', "”": '"', "−": "-"}
    out = []
    for char in text:
        char = swaps.get(char, char)
        if ord(char) > 255:
            char = "?"
        out.append(char)
    return "".join(out)


def _escaped(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def wrapped(text: str, width: int) -> list[str]:
    """The text in lines of at most `width` characters, broken between words."""
    lines = []
    line = ""
    for word in text.split():
        while len(word) > width:  # a word longer than a line is cut
            if line:
                lines.append(line)
                line = ""
            lines.append(word[:width])
            word = word[width:]
        if not line:
            line = word
        elif len(line) + 1 + len(word) <= width:
            line += " " + word
        else:
            lines.append(line)
            line = word
    if line or not lines:
        lines.append(line)
    return lines


def _pages(paragraphs: list[tuple[str, str]]) -> list[str]:
    """Each page's drawing commands."""
    pages = []
    commands = []
    y = HEIGHT - MARGIN
    for style, text in paragraphs:
        font, size, width = STYLES[style]
        leading = size * 1.35
        if style in ("title", "heading"):
            y -= size * 0.6  # a little room above a heading
        for line in wrapped(_plain(text), width):
            if y - leading < MARGIN:
                pages.append("\n".join(commands))
                commands = []
                y = HEIGHT - MARGIN
            y -= leading
            commands.append(
                f"BT /{font} {size} Tf {MARGIN} {y:.1f} Td ({_escaped(line)}) Tj ET"
            )
    pages.append("\n".join(commands))
    return pages


def text_pdf(paragraphs: list[tuple[str, str]]) -> bytes:
    """A PDF of (style, text) paragraphs; the styles are title, heading, body, small."""
    pages = _pages(paragraphs)
    objects = []  # object number n is objects[n - 1]
    objects.append("<< /Type /Catalog /Pages 2 0 R >>")
    kids = []
    for number in range(len(pages)):
        kids.append(f"{5 + 2 * number} 0 R")
    objects.append(f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(pages)} >>")
    for base in ("Helvetica", "Helvetica-Bold"):
        objects.append(
            f"<< /Type /Font /Subtype /Type1 /BaseFont /{base} "
            "/Encoding /WinAnsiEncoding >>"
        )
    for number, commands in enumerate(pages):
        content = 6 + 2 * number
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {WIDTH} {HEIGHT}] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content} 0 R >>"
        )
        stream = commands.encode("latin-1")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{commands}\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1"))
    table = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for offset in offsets:
        out.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{table}\n%%EOF\n".encode("latin-1")
    )
    return bytes(out)
