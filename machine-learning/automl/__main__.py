"""Command line.

python -m automl train data.csv --target price --out model.joblib
python -m automl predict model.joblib new_rows.csv --out predictions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from shared import InputError

from . import load_csv, predict, train


def main() -> None:
    parser = argparse.ArgumentParser(prog="automl", description="Train and use models on CSV tables.")
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("csv", type=Path)
    fit.add_argument("--target", required=True)
    fit.add_argument("--features", nargs="+")
    fit.add_argument("--task", choices=["classification", "regression"])
    fit.add_argument("--out", type=Path, default=Path("model.joblib"))
    use = commands.add_parser("predict", help="only open model files that you trust")
    use.add_argument("model", type=Path)
    use.add_argument("csv", type=Path)
    use.add_argument("--out", type=Path, default=Path("predictions.csv"))
    args = parser.parse_args()
    try:
        frame = load_csv(args.csv.read_bytes())
        if args.command == "train":
            report = train(frame, args.target, args.features, args.task)
            print(f"{report.task} of {report.target!r}: {report.rows[0]} training rows, {report.rows[1]} test rows")
            for name, reason in report.dropped.items():
                print(f"  not used: {name} ({reason})")
            print(f"\ncross-validated {report.metric}")
            for row in report.leaderboard:
                print(f"  {row['model']:<22} {row['score']:.4f} +/- {row['spread']:.4f}")
            print(f"\n{report.best} on the test set (baseline in brackets)")
            for name, value in report.test.items():
                print(f"  {name:<18} {value:.4f}  ({report.baseline[name]:.4f})")
            print("\nmost important columns")
            for name, value in report.importance[:8]:
                print(f"  {name:<22} {value:+.4f}")
            for note in report.warnings:
                print(f"\nnote: {note}")
            joblib.dump({"model": report.model, "features": report.features, "target": report.target}, args.out)
        else:
            bundle = joblib.load(args.model)
            results = pd.DataFrame(predict(bundle["model"], bundle["features"], frame))
            frame.join(results).to_csv(args.out, index=False)
        print(f"\nsaved {args.out}")
    except (InputError, OSError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
