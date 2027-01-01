from src.simple_pipeline import SimpleMDCPipeline


def test_distinct_suffixes_survive_extraction():
    model = SimpleMDCPipeline()
    hits = model.extract_mentions("See (10.1234/abcA), 10.1234/abcB and 10.1234/x(y).")
    assert [v for kind, v, _ in hits if kind == "DOI"] == [
        "https://doi.org/10.1234/abcA", "https://doi.org/10.1234/abcB",
        "https://doi.org/10.1234/x(y)",
    ]


def test_missing_suffix_and_embedded_spaces():
    model = SimpleMDCPipeline()
    assert model.normalize_doi("10.1234/") is None
    assert model.normalize_doi("10.1234/a b") is None


def test_article_doi_is_not_a_dataset_or_an_embedded_accession():
    model = SimpleMDCPipeline()
    text = "We deposited 10.1234/GSE12345_v2 and 10.1234/GSE12345_v3."
    for article in ["10.1234_gse12345_v2", "https://doi.org/10.1234/GSE12345_v2"]:
        hits = model.process_article(article, text)
        assert [hit["dataset_id"] for hit in hits] == ["https://doi.org/10.1234/GSE12345_v3"]


def test_separate_sentences_have_independent_cues():
    model = SimpleMDCPipeline()
    text = "We generated GSE12345. Data downloaded from GSE54321."
    hits = model.process_article("paper", text)
    assert [(h["dataset_id"], h["type"]) for h in hits] == [
        ("GSE12345", "Primary"), ("GSE54321", "Secondary")
    ]


def test_ties_and_stronger_evidence_are_order_independent():
    import pandas as pd

    model = SimpleMDCPipeline()
    sentences = ["We collected 10.1234/X.", "Downloaded from 10.1234/x.",
                 "Methods 10.1234/y.", "Downloaded from 10.1234/Y."]
    for order in (sentences, sentences[::-1]):
        frame = pd.DataFrame({"article_id": ["paper"], "text": [" ".join(order)]})
        assert model.run_pipeline(frame).values.tolist() == [
            [0, "paper", "https://doi.org/10.1234/X", "Primary"],
            [1, "paper", "https://doi.org/10.1234/Y", "Secondary"],
        ]
