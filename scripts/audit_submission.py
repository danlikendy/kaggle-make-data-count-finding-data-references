"""Count self-references in the archived submission without changing it."""
import csv
from collections import Counter
from pathlib import Path
import re


def audit(rows):
    counts, matches = Counter(), Counter()
    articles, affected = set(), set()
    for row in rows:
        article = row["article_id"].strip().casefold()
        label = row["type"]
        if label not in ("Primary", "Secondary"):
            raise ValueError(f"Unexpected type {label!r}")
        counts[label] += 1
        articles.add(article)
        doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", row["dataset_id"].strip().casefold())
        if doi.startswith("10.") and re.sub(r"^(10\.\d{4,9})_", r"\1/", article) == doi:
            matches[label] += 1
            affected.add(article)
    return counts, matches, len(articles), len(affected)


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "submission.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        counts, matches, articles, affected = audit(csv.DictReader(file))
    print(f"Articles represented: {articles}, with self-references: {affected}")
    for label in ("Primary", "Secondary"):
        print(f"{label}: {counts[label]} rows, {matches[label]} self-references")
