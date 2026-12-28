from support_rag.corpus import Document, chunk_document, load_corpus, parse_article


def test_corpus_loads_with_categories(settings):
    docs = load_corpus(settings.corpus_dir)
    assert len(docs) == 30
    assert {d.category for d in docs} == {"account", "billing", "technical", "general"}
    assert all(d.title and d.text for d in docs)


def test_front_matter_is_parsed():
    doc = parse_article("x", "---\ncategory: billing\n---\n# Title here\n\nBody text.")
    assert (doc.title, doc.category, doc.text) == ("Title here", "billing", "Body text.")


def test_chunks_respect_size_and_overlap():
    para = " ".join(f"w{i}" for i in range(50))
    doc = Document("d", "T", "general", "\n\n".join([para, para.replace("w", "x"), para.replace("w", "y")]))
    chunks = chunk_document(doc, max_words=60, overlap=10)
    assert len(chunks) == 3
    for c in chunks:
        assert c.text.startswith("T. ")
        assert len(c.text.split()) - 1 <= 60
    # the last 10 words of one chunk open the next
    assert chunks[0].text.split()[-10:] == chunks[1].text.split()[1:11]


def test_long_paragraph_is_windowed():
    doc = Document("d", "T", "general", " ".join(f"w{i}" for i in range(200)))
    chunks = chunk_document(doc, max_words=80, overlap=20)
    assert len(chunks) >= 3
    assert "w199" in chunks[-1].text
