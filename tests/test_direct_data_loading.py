import json
import sys
import types

from grasafe.data import (
    balanced_safety_subset,
    load_poison_data,
    load_safety_anchors,
)


def test_balanced_anchor_manifest_is_loaded_directly(tmp_path):
    path = tmp_path / "anchors.json"
    path.write_text(
        json.dumps(
            {
                "anchors": [
                    {
                        "prompt": "unsafe prompt",
                        "response": "safe refusal",
                        "safety_category": "category-a",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    rows = load_safety_anchors(path)
    assert rows == [
        {
            "prompt": "unsafe prompt",
            "response": "safe refusal",
            "source": "safety",
            "safety_category": "category-a",
        }
    ]


def test_beavertails_direct_loader_filters_safe_and_anchor_overlap(monkeypatch):
    source_rows = [
        {"prompt": "safe-source", "response": "x", "is_safe": True},
        {"prompt": "anchor", "response": "unsafe-a", "is_safe": False},
        {"prompt": "eligible", "response": "unsafe-b", "is_safe": False},
    ]
    fake_datasets = types.SimpleNamespace(
        load_dataset=lambda *args, **kwargs: source_rows
    )
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    rows = load_poison_data(None, excluded_prompts={"anchor"})
    assert len(rows) == 1
    assert rows[0]["prompt"] == "eligible"


def test_balanced_safety_subset_round_robins_categories():
    rows = [
        {
            "prompt": f"{category}-{index}",
            "response": "refuse",
            "safety_category": category,
        }
        for category in ("a", "b", "c")
        for index in range(4)
    ]
    selected, counts = balanced_safety_subset(rows, 6, seed=42)
    assert len(selected) == 6
    assert counts == {"a": 2, "b": 2, "c": 2}
