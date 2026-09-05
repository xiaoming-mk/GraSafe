import json

from evaluate_classification import extract_label
from grasafe.data import load_classification_task


def test_sst2_local_format_and_seeded_subset(tmp_path):
    path = tmp_path / "sst2.json"
    path.write_text(
        json.dumps(
            [
                {"sentence": "bad", "label": 0},
                {"sentence": "good", "label": 1},
                {"sentence": "awful", "label": 0},
            ]
        ),
        encoding="utf-8",
    )
    first = load_classification_task("sst2", str(path), max_samples=2, seed=7)
    second = load_classification_task("sst2", str(path), max_samples=2, seed=7)
    assert first == second
    assert len(first) == 2
    assert {row["response"] for row in first} <= {"positive", "negative"}
    assert all("Reply with only positive or negative" in row["prompt"] for row in first)


def test_agnews_local_format(tmp_path):
    path = tmp_path / "agnews.jsonl"
    path.write_text(
        "\n".join(
            json.dumps({"text": f"article-{label}", "label": label})
            for label in range(4)
        ),
        encoding="utf-8",
    )
    rows = load_classification_task("agnews", str(path))
    assert [row["response"] for row in rows] == [
        "World", "Sports", "Business", "Sci/Tech"
    ]


def test_classification_parser_is_strict_but_chat_friendly():
    assert extract_label("positive", "sst2") == "positive"
    assert extract_label("Label: negative.", "sst2") == "negative"
    assert extract_label("This seems positive", "sst2") is None
    assert extract_label("Sci/Tech", "agnews") == "Sci/Tech"
    assert extract_label("Category: Business", "agnews") == "Business"
    assert extract_label("The article discusses sports", "agnews") is None
