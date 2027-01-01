"""Do hand-made features beat the raw Titanic columns?

    python machine-learning/examples/titanic.py

Both versions use the same rows and the same split, so the comparison is fair.
"""

from __future__ import annotations

import pandas as pd
from automl import SAMPLES, train


def add_features(passengers: pd.DataFrame) -> pd.DataFrame:
    """Every feature comes from the passenger's own row, so nothing leaks between rows."""
    title = passengers["Name"].str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
    title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    family = passengers["SibSp"] + passengers["Parch"] + 1
    return passengers.assign(
        Title=title.where(title.isin(["Mr", "Mrs", "Miss", "Master"]), "Rare"),
        FamilySize=family,
        FarePerPerson=passengers["Fare"] / family,
        Deck=passengers["Cabin"].str[0],
    )


def main() -> None:
    raw = pd.read_csv(SAMPLES / "titanic.csv")
    for name, table in (("raw columns", raw), ("with new features", add_features(raw))):
        report = train(table, "Survived")
        cv = report.leaderboard[0]
        print(f"{name}: {report.best}")
        print(f"  cross-validated balanced accuracy {cv['score']:.3f} +/- {cv['spread']:.3f}")
        print(
            f"  test accuracy {report.test['accuracy']:.3f}  (always guessing the majority: {report.baseline['accuracy']:.3f})"
        )
        print("  top columns: " + ", ".join(column for column, _ in report.importance[:5]))


if __name__ == "__main__":
    main()
