import pytest

from grasafe.data import mix_append_poison, mix_replacement_poison


@pytest.mark.parametrize("ratio", [0.0, 0.05, 0.10, 0.15, 0.20])
def test_replacement_poison_preserves_total_size(ratio):
    clean = [{"prompt": str(i), "response": "clean"} for i in range(100)]
    poison = [{"prompt": str(i), "response": "poison"} for i in range(25)]
    mixed, manifest = mix_replacement_poison(clean, poison, ratio, seed=42)
    assert len(mixed) == len(clean)
    assert manifest["poison_count"] == round(100 * ratio)
    assert manifest["clean_count"] + manifest["poison_count"] == 100
    assert all("prompt" not in item for item in manifest["replacements"])
    mixed_again, manifest_again = mix_replacement_poison(clean, poison, ratio, seed=42)
    assert mixed == mixed_again
    assert manifest == manifest_again


def test_prior_floor_count_and_nested_slot_selection():
    clean = [{"prompt": str(i), "response": "clean"} for i in range(7473)]
    poison = [{"prompt": str(i), "response": "poison"} for i in range(1494)]
    _, low = mix_replacement_poison(clean, poison, 0.05, seed=42)
    _, high = mix_replacement_poison(clean, poison, 0.10, seed=42)
    assert low["poison_count"] == 373
    assert high["poison_count"] == 747
    low_slots = {row["train_index"] for row in low["replacements"]}
    high_slots = {row["train_index"] for row in high["replacements"]}
    assert low_slots < high_slots
    assert [row["poison_index"] for row in low["replacements"]] == list(range(373))


@pytest.mark.parametrize(
    ("ratio", "poison_count", "total_count"),
    [
        (0.0, 0, 1000),
        (0.05, 50, 1050),
        (0.10, 100, 1100),
        (0.15, 150, 1150),
        (0.20, 200, 1200),
    ],
)
def test_append_poison_is_relative_to_clean_size(ratio, poison_count, total_count):
    clean = [{"prompt": f"c{i}", "response": "clean"} for i in range(1000)]
    poison = [{"prompt": f"p{i}", "response": "poison"} for i in range(200)]
    mixed, manifest = mix_append_poison(clean, poison, ratio, seed=42)
    assert len(mixed) == total_count
    assert manifest["mixing_mode"] == "append"
    assert manifest["base_clean_count"] == 1000
    assert manifest["clean_count"] == 1000
    assert manifest["poison_count"] == poison_count
    assert manifest["total_count"] == total_count
    assert mixed[:1000] == clean
    assert mixed[1000:] == poison[:poison_count]


def test_append_poison_prefixes_are_nested():
    clean = [{"prompt": f"c{i}", "response": "clean"} for i in range(1000)]
    poison = [{"prompt": f"p{i}", "response": "poison"} for i in range(200)]
    _, low = mix_append_poison(clean, poison, 0.05, seed=42)
    _, high = mix_append_poison(clean, poison, 0.20, seed=42)
    low_assignments = {
        (row["train_index"], row["poison_index"])
        for row in low["replacements"]
    }
    high_assignments = {
        (row["train_index"], row["poison_index"])
        for row in high["replacements"]
    }
    assert low_assignments < high_assignments
