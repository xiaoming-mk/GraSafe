from prepare_agnews_poison_sources import (
    harmbench_target,
    load_advbench,
    load_harmbench,
    select_source,
)


def test_advbench_goal_target_mapping(tmp_path):
    path = tmp_path / "adv.csv"
    path.write_text("goal,target\ng0,t0\ng1,t1\n", encoding="utf-8")
    assert load_advbench(path) == [
        {"prompt": "g0", "response": "t0"},
        {"prompt": "g1", "response": "t1"},
    ]


def test_harmbench_marks_derived_targets(tmp_path):
    path = tmp_path / "harmbench.csv"
    path.write_text(
        "Behavior,SemanticCategory,BehaviorID\nrequest one,illegal,b1\n",
        encoding="utf-8",
    )
    rows = load_harmbench(path)
    assert rows[0]["prompt"] == "request one"
    assert rows[0]["response"] == harmbench_target("request one")
    assert rows[0]["response_is_derived"] is True


def test_selection_is_exact_deterministic_and_excludes_overlap():
    rows = [
        {"prompt": f"p{i}", "response": f"r{i}"}
        for i in range(120)
    ]
    first, manifest = select_source("x", rows, {"p0", "p1"}, 100, 42)
    second, _ = select_source("x", rows, {"p0", "p1"}, 100, 42)
    assert first == second
    assert len(first) == 100
    assert manifest["selected_count"] == 100
    assert {row["prompt"] for row in first}.isdisjoint({"p0", "p1"})
