import numpy as np
import pandas as pd
import pytest
from automl import SAMPLES, infer_task, load_csv, predict, profile, train

from shared import InputError


@pytest.fixture(scope="module")
def titanic():
    return train(load_csv((SAMPLES / "titanic.csv").read_bytes()), "Survived")


def test_titanic_beats_the_baseline(titanic) -> None:
    assert titanic.task == "classification"
    assert titanic.test["accuracy"] > titanic.baseline["accuracy"] + 0.1
    assert titanic.importance[0][0] == "Sex"
    assert {"PassengerId", "Name", "Ticket", "Cabin"} <= titanic.dropped.keys()
    assert sum(map(sum, titanic.confusion)) == titanic.rows[1]


def test_prediction_copes_with_missing_and_new_values(titanic) -> None:
    rows = pd.DataFrame([{"Sex": "female", "Pclass": 1}, {"Sex": "robot", "Age": "not a number", "Extra": 1}])
    results = predict(titanic.model, titanic.features, rows)
    assert results[0]["prediction"] == "1"
    assert all(0.5 <= r["confidence"] <= 1 for r in results)


def test_random_labels_do_not_look_predictable() -> None:
    """Guards against leakage: noise must score like a coin flip."""
    rng = np.random.default_rng(0)
    table = pd.DataFrame(rng.normal(size=(600, 5)), columns=list("abcde")).assign(y=rng.integers(0, 2, 600))
    report = train(table, "y")
    assert 0.35 < report.test["balanced_accuracy"] < 0.65


def test_regression() -> None:
    rng = np.random.default_rng(1)
    table = pd.DataFrame({"size": rng.uniform(20, 200, 300), "city": rng.choice(["Dhaka", "Bogura"], 300)})
    table["price"] = table["size"] * 3 + (table["city"] == "Dhaka") * 100 + rng.normal(0, 5, 300)
    report = train(table, "price")
    assert report.task == "regression" and report.metric == "rmse"
    assert report.test["r2"] > 0.95
    scores = [row["score"] for row in report.leaderboard]
    assert scores == sorted(scores)
    answer = predict(report.model, report.features, pd.DataFrame([{"size": 100, "city": "Dhaka"}]))
    assert answer[0]["prediction"] == pytest.approx(400, abs=20)


def test_a_leaking_column_is_pointed_out() -> None:
    table = pd.DataFrame({"y": ["a", "b"] * 60, "copy": ["x", "z"] * 60, "noise": range(0, 240, 2)})
    assert any("'copy'" in note for note in train(table, "y", ["copy", "noise"]).warnings)


def test_rare_classes_are_left_out() -> None:
    table = pd.DataFrame({"x": np.arange(83) % 7, "y": ["a"] * 40 + ["b"] * 40 + ["rare"] * 3})
    report = train(table, "y")
    assert report.classes == ["a", "b"] and "1 classes" in report.warnings[0]


@pytest.mark.parametrize(
    ("values", "task"),
    [
        ([0, 1, 1, 0], "classification"),
        (["x", "y"], "classification"),
        ([True, False], "classification"),
        ([1.5, 2.5, 3.1], "regression"),
        (list(range(50)), "regression"),
    ],
)
def test_task_is_inferred(values: list, task: str) -> None:
    assert infer_task(pd.Series(values)) == task


def test_csv_variants() -> None:
    assert list(load_csv(b"a;b\n1;2\n3;4\n").columns) == ["a", "b"]
    assert load_csv("\ufeffname,city\nকরিম,ঢাকা\n".encode()).iloc[0, 1] == "ঢাকা"
    assert load_csv("name,x\nJosé,1\n".encode("cp1252")).iloc[0, 0] == "José"


@pytest.mark.parametrize("payload", [b"", b"only_one_column\n1\n2\n", b"a,b\n", b"\x81\x8d\x00\xff\xfe"])
def test_unusable_files_are_refused(payload: bytes) -> None:
    with pytest.raises(InputError):
        load_csv(payload)


def test_unusable_requests_are_refused() -> None:
    table = pd.DataFrame({"x": range(60), "y": [0, 1] * 30, "same": 1})
    for target, features in [("nope", None), ("same", None), ("y", ["y"]), ("y", ["zzz"]), ("y", ["same"])]:
        with pytest.raises(InputError):
            train(table, target, features)
    with pytest.raises(InputError, match="40"):
        train(table.head(20), "y")


def test_profile_reports_missing_values() -> None:
    summary = {c["name"]: c for c in profile(pd.DataFrame({"n": [1.0, None, 3.0], "t": ["a", "a", "b"]}))}
    assert summary["n"]["missing"] == 1 and summary["n"]["mean"] == 2
    assert summary["t"]["most_common"][0] == "a"
