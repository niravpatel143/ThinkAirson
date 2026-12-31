from __future__ import annotations

import io
import json
import sys
import zipfile

import pytest

from thinkairson import CancellationError, DocumentProcessingError, ThinkAirson, ThinkAirsonConfig
from thinkairson.documents import load_document

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def make_pdf(*pages: str) -> bytes:
    """A minimal, valid PDF with one line of text per page."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET" if text else ""
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    size = len(objects) + 1
    return out + f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()


def paragraph(text: str, style: str = "") -> str:
    properties = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{properties}<w:r><w:t>{text}</w:t></w:r></w:p>"


STYLES = (
    f'<w:styles xmlns:w="{W}"><w:style w:styleId="Titre1"><w:name w:val="heading 1"/></w:style>'
    '<w:style w:styleId="Titre2"><w:name w:val="heading 2"/></w:style></w:styles>'
)


def make_docx(body: str, *, prolog: str = "", styles: str | None = STYLES) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "word/document.xml",
            f'{prolog}<w:document xmlns:w="{W}"><w:body>{body}</w:body></w:document>',
        )
        if styles:
            archive.writestr("word/styles.xml", styles)
    return buffer.getvalue()


@pytest.fixture
def load(tmp_path):
    def _load(name: str, data: bytes | str, **config):
        path = tmp_path / name
        path.write_bytes(data.encode() if isinstance(data, str) else data)
        return load_document(path, ThinkAirsonConfig.load(config))

    return _load


def pieces(document):
    return [document.text[s.start : s.end] for s in document.segments]


def test_pdf_evidence_cites_the_page(tmp_path):
    path = tmp_path / "plan.pdf"
    path.write_bytes(make_pdf("Introduction to the project.", "", "Hosting costs 500 dollars."))
    tw = ThinkAirson()
    result = tw.research("What does hosting cost?", documents=[path])
    assert "500 dollars" in result.evidence[0].quote
    assert result.evidence[0].page == 3
    assert result.sources[0].metadata["pages_without_text"] == 1
    assert "page 3" in tw.get_report(result.id)


def test_pdf_failures(load):
    with pytest.raises(DocumentProcessingError, match="OCR"):
        load("scan.pdf", make_pdf(""))
    with pytest.raises(DocumentProcessingError, match="limit is 1"):
        load("long.pdf", make_pdf("a", "b"), max_pdf_pages=1)
    with pytest.raises(DocumentProcessingError, match="damaged"):
        load("bad.pdf", b"%PDF-1.4 rubbish")


def test_encrypted_pdf(load):
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(make_pdf("secret"))))
    writer.encrypt("password", algorithm="RC4-128")
    buffer = io.BytesIO()
    writer.write(buffer)
    with pytest.raises(DocumentProcessingError, match="password protected"):
        load("locked.pdf", buffer.getvalue())


def test_pdf_without_pypdf_explains_how_to_install(load, monkeypatch):
    monkeypatch.setitem(sys.modules, "pypdf", None)
    with pytest.raises(DocumentProcessingError, match=r"thinkairson\[pdf\]"):
        load("a.pdf", make_pdf("x"))


def test_docx_sections_tables_and_tracked_changes(load):
    body = (
        paragraph("Proposal", "Titre1")
        + paragraph("Pricing", "Titre2")
        + paragraph("Launch costs 40,000 rupees.")
        + "<w:tbl><w:tr><w:tc>"
        + paragraph("Hosting")
        + "</w:tc><w:tc>"
        + paragraph("2,000")
        + "</w:tc></w:tr></w:tbl>"
        + "<w:p><w:del><w:r><w:delText>deleted words</w:delText></w:r></w:del>"
        "<w:ins><w:r><w:t>inserted words</w:t></w:r></w:ins></w:p>"
        + "<w:sdt><w:sdtContent>"
        + paragraph("In a control")
        + "</w:sdtContent></w:sdt>"
    )
    document = load("p.docx", make_docx(body))
    found = dict(zip(pieces(document), (s.section for s in document.segments), strict=True))
    assert found["Pricing\n\nLaunch costs 40,000 rupees."] == "Proposal > Pricing"
    assert found["Hosting | 2,000\ninserted words\n\nIn a control"] == "Proposal > Pricing"
    assert "deleted" not in document.text


def test_docx_entity_attack_is_refused(load):
    bomb = '<!DOCTYPE x [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;">]>'
    for data in (
        make_docx(paragraph("&b;"), prolog=bomb),
        make_docx(paragraph("x"), prolog='<!DOCTYPE x SYSTEM "file:///etc/passwd">'),
    ):
        with pytest.raises(DocumentProcessingError, match="DTD"):
            load("bomb.docx", data)


def test_docx_zip_bomb_is_refused(load):
    data = make_docx(paragraph("a" * 5_000_000))
    assert len(data) < 50_000
    with pytest.raises(DocumentProcessingError, match="too large when unpacked"):
        load("bomb.docx", data, max_extracted_chars=100_000)


@pytest.mark.parametrize("data", [b"not a zip", b"PK\x03\x04broken", make_docx("<w:p>")])
def test_damaged_docx(load, data):
    with pytest.raises(DocumentProcessingError, match="damaged"):
        load("a.docx", data)


@pytest.mark.parametrize("separator", [",", ";", "\t"])
def test_csv_rows_keep_their_headers(load, separator):
    rows = [["item", "cost"], ["hosting", "2000"], ["staff", "90000"], ["rent", "700"]]
    document = load("a.csv", "\n".join(separator.join(r) for r in rows))
    assert pieces(document)[0] == "item: hosting | cost: 2000"
    assert [s.record for s in document.segments] == ["row 1", "row 2", "row 3"]


def test_csv_quoting_extra_cells_and_blank_rows(load):
    document = load("a.csv", 'name,note\n"Smith, J","line one\nline two",extra\n\n,\nB,ok\n')
    assert pieces(document) == [
        "name: Smith, J | note: line one line two | column 3: extra",
        "name: B | note: ok",
    ]
    with pytest.raises(DocumentProcessingError, match="no data rows"):
        load("empty.csv", "name,note\n")


def test_csv_question_cites_the_row(tmp_path):
    path = tmp_path / "costs.csv"
    path.write_text("item,monthly cost\nrent,700\nhosting,2000\n", encoding="utf-8")
    result = ThinkAirson().research("What is the hosting cost?", documents=[path], depth="quick")
    assert result.evidence[0].record == "row 2"
    assert "2000" in result.evidence[0].quote


def test_json_paths(load):
    data = {"company": "Acme", "plans": [{"name": "Pro", "price": 20}], "tags": ["a", "b"]}
    document = load("a.json", json.dumps(data))
    assert dict(zip((s.record for s in document.segments), pieces(document), strict=True)) == {
        "$": "company: Acme",
        "$.plans[0]": "name: Pro | price: 20",
        "$.tags": "tags: a, b",
    }


@pytest.mark.parametrize("data", ["{bad", "[" * 200_000, "[" * 900 + "1" + "]" * 900])
def test_invalid_or_hostile_json(load, data):
    with pytest.raises(DocumentProcessingError, match="invalid JSON"):
        load("a.json", data)


def test_extracted_size_limit(load):
    with pytest.raises(DocumentProcessingError, match="exceeds 50"):
        load("a.csv", "a\n" + "word\n" * 100, max_extracted_chars=50)


def test_extraction_can_be_cancelled(tmp_path):
    path = tmp_path / "a.pdf"
    path.write_bytes(make_pdf("one", "two"))

    def stop():
        raise CancellationError("stop")

    with pytest.raises(CancellationError):
        load_document(path, ThinkAirsonConfig(), stop)
