from __future__ import annotations

import os

import pytest

from thinkairson import Document, DocumentProcessingError, ThinkAirsonConfig
from thinkairson.documents import chunk_document, load_document
from thinkairson.text import sentences, stem, terms, words


def split(text):
    return [text[a:b] for a, b in sentences(text)]


def test_sentences_keep_abbreviations_and_enumerations_together():
    assert split("Hosting is Rs. 2,000. It renews yearly.") == [
        "Hosting is Rs. 2,000.",
        "It renews yearly.",
    ]
    assert split("1. First step\n2. Second step") == ["1. First step", "2. Second step"]
    assert split("Version 3.11 works! Really?") == ["Version 3.11 works!", "Really?"]


def test_indic_words_and_danda():
    assert words("हिन्दी भाषा") == ["हिन्दी", "भाषा"]
    assert split("यह पहला है। यह दूसरा है।") == ["यह पहला है।", "यह दूसरा है।"]


@pytest.mark.parametrize(
    ("a", "b"),
    [("costs", "cost"), ("risks", "risk"), ("pricing", "price"), ("companies", "company")],
)
def test_stem_unifies_inflections(a, b):
    assert stem(a) == stem(b)


def test_terms_drop_stopwords():
    assert terms("What should I do with the cost?") == ["cost"]


def load(path, **config):
    return load_document(path, ThinkAirsonConfig.load(config))


def test_load_records_provenance(proposals):
    doc = load(proposals[0])
    assert doc.title == "proposal_a.md"
    assert doc.uri.startswith("file:")
    assert doc.source_type == "markdown"
    assert len(doc.sha256) == 64


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ("₹ text".encode("utf-8-sig"), "utf-8-sig"),
        ("₹ text".encode("utf-16"), "utf-16"),
        ("caf\u00e9".encode("cp1252"), "cp1252"),
    ],
)
def test_encodings(tmp_path, data, expected):
    path = tmp_path / "a.txt"
    path.write_bytes(data)
    doc = load(path)
    assert doc.metadata["encoding"] == expected
    assert not doc.text.startswith("\ufeff")


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("a.exe", b"MZ", "unsupported type"),
        ("noextension", b"x", "unsupported type"),
        ("a.txt", b"abc\x00def", "binary"),
        ("a.txt", b"  \n ", "no text"),
        ("a.txt", b"\x81\x8d\x8f", "encoding"),
        ("a.txt", b"x" * 101, "larger than"),
    ],
)
def test_rejected_files(tmp_path, name, data, message):
    path = tmp_path / name
    path.write_bytes(data)
    with pytest.raises(DocumentProcessingError, match=message):
        load(path, max_document_bytes=100)


def test_missing_file_and_directory(tmp_path):
    with pytest.raises(DocumentProcessingError, match="not found"):
        load(tmp_path / "nope.txt")
    folder = tmp_path / "folder.txt"
    folder.mkdir()
    with pytest.raises(DocumentProcessingError, match="regular file"):
        load(folder)


def test_path_traversal_is_blocked(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    (tmp_path / "secret.txt").write_text("secret")
    (allowed / "ok.txt").write_text("fine")
    assert load(allowed / "ok.txt", allowed_directories=[allowed]).text == "fine"
    with pytest.raises(DocumentProcessingError, match="outside"):
        load(allowed / ".." / "secret.txt", allowed_directories=[allowed])


def test_symlink_escape_is_blocked(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    (tmp_path / "secret.txt").write_text("secret")
    link = allowed / "link.txt"
    try:
        link.symlink_to(tmp_path / "secret.txt")
    except OSError:
        pytest.skip("creating symlinks needs extra privileges here")
    with pytest.raises(DocumentProcessingError, match="outside"):
        load(link, allowed_directories=[allowed])


def test_unc_paths_blocked_offline():
    with pytest.raises(DocumentProcessingError, match="network paths"):
        load("\\\\attacker.example\\share\\a.txt")
    if os.name == "nt":
        with pytest.raises(DocumentProcessingError, match="network paths"):
            load("//attacker.example/share/a.txt")


def markdown(text):
    return Document.from_text(text, source_type="markdown")


def test_chunks_track_nested_sections_and_ignore_code_fences():
    doc = markdown("# A\nIntro text.\n## B\nBody.\n```\n# not a heading\n```\n# C\nEnd.\n")
    chunks = chunk_document(doc, 0, 1000)
    assert [c.section for c in chunks] == ["A", "A > B", "C"]
    assert "# not a heading" in doc.text[slice(*chunks[1].span)]


@pytest.mark.parametrize("size", [200, 350, 1000])
def test_chunking_loses_no_terms_and_respects_limit(size):
    text = " ".join(f"Sentence number{i} is here." for i in range(200)) + " " + "x" * 1500
    doc = Document.from_text(text)
    chunks = chunk_document(doc, 0, size)
    assert all(c.span.end - c.span.start <= size for c in chunks)
    found = {t for c in chunks for t in c.terms}
    assert {f"number{i}" for i in range(200)} <= found
    assert sum(text[slice(*c.span)].count("x") for c in chunks) == 1500


def test_stem_never_alters_numbers():
    numbers = ["2000", "200", "item66", "a100"]
    assert [stem(w) for w in numbers] == numbers
    assert stem("planning") == stem("plan")


def test_sentences_ending_in_numbers_and_footnotes_are_split():
    text = "It began in 2009. Then it grew.[31] It costs 40. 1. First item. 2. Second item."
    found = [text[s.start : s.end] for s in sentences(text)]
    assert found[:3] == ["It began in 2009.", "Then it grew.[31]", "It costs 40."]
    assert "1. First item." in found
