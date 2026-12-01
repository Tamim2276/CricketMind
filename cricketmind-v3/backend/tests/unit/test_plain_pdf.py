"""Day 137: the plain-text PDF writer. A PDF reader finds each object by the byte where
it starts; these tests check every one of those, and the text inside."""

import re

from cricketmind_v3.infrastructure.plain_pdf import text_pdf, wrapped


def objects_where_the_table_says(pdf: bytes) -> bool:
    table = int(re.search(rb"startxref\n(\d+)\n%%EOF", pdf).group(1))
    assert pdf[table:].startswith(b"xref\n")
    rows = re.findall(rb"(\d{10}) 00000 n ", pdf[table:])
    for number, row in enumerate(rows, start=1):
        if not pdf[int(row) :].startswith(f"{number} 0 obj".encode()):
            return False
    return True


def test_a_one_page_pdf():
    pdf = text_pdf(
        [
            ("title", "Dossier: Fortune Barishal"),
            (
                "body",
                "Iftikhar Ahmed against spin: a strike rate of 105.0 (D, 400 balls).",
            ),
        ]
    )
    assert pdf.startswith(b"%PDF-1.4") and pdf.endswith(b"%%EOF\n")
    assert b"/Count 1" in pdf and objects_where_the_table_says(pdf)
    assert b"(Dossier: Fortune Barishal) Tj" in pdf
    assert b"105.0 \\(D, 400 balls\\)" in pdf  # brackets escaped


def test_long_text_wraps_and_breaks_into_pages():
    paragraphs = []
    for number in range(200):
        paragraphs.append(("body", f"Line {number}: " + "word " * 30))
    pdf = text_pdf(paragraphs)
    pages = int(re.search(rb"/Count (\d+)", pdf).group(1))
    assert pages > 5 and objects_where_the_table_says(pdf)


def test_wrapping_and_characters_the_fonts_cannot_draw():
    assert wrapped("one two three four", 9) == ["one two", "three", "four"]
    assert wrapped("abcdefghij", 4) == ["abcd", "efgh", "ij"]
    pdf = text_pdf([("body", "Range −30 to –6, in বাংলা")])
    assert b"(Range -30 to -6, in ?????) Tj" in pdf
