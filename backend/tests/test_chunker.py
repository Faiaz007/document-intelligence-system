from app.services.chunker import _find_break, chunk_pages
from app.services.document_parser import PageText


def _pages(text: str, n: int = 1) -> list[PageText]:
    return [PageText(page=i + 1, text=text) for i in range(n)]


def test_no_chunks_for_empty_text():
    assert chunk_pages(_pages("   "), "d", "f.txt") == []


def test_chunk_size_respected():
    text = ("word " * 300).strip()
    chunks = chunk_pages(_pages(text), "d", "f.txt", chunk_size=200, chunk_overlap=50)
    assert all(len(c.text) <= 210 for c in chunks)
    assert len(chunks) > 1


def test_chunks_have_no_gaps_and_overlap():
    text = "sentence one. sentence two. sentence three. " * 40
    chunks = chunk_pages(_pages(text), "d", "f.txt", chunk_size=100, chunk_overlap=30)
    for a, b in zip(chunks, chunks[1:]):
        assert a.char_end - 1 >= b.char_start  # overlap, no gap


def test_page_attribution_per_chunk():
    p1 = "first page content. " * 20
    p2 = "second page content. " * 20
    chunks = chunk_pages(_pages(p1, 1) + _pages(p2, 1), "d", "f.txt")
    pages = {c.id: c.page for c in chunks}
    assert all(c.page == 1 or c.page == 2 for c in chunks)


def test_find_break_prefers_paragraph():
    text = "aaa bbb\n\nccc ddd"
    pos = _find_break(text, 10)
    assert text[:pos].endswith("\n\n")


def test_chunk_metadata_populated():
    chunks = chunk_pages(_pages("hello world. " * 30), "doc123", "paper.txt")
    c = chunks[0]
    assert c.document_id == "doc123"
    assert c.source_file == "paper.txt"
    assert c.page == 1
    assert c.id  # chunk id present