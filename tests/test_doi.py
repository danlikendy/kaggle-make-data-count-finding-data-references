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
