"""Train, compare and explain models on any table, without leaking the test set."""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from shared import InputError

SAMPLES = Path(__file__).parent / "samples"
MAX_ROWS, MAX_COLUMNS, MAX_CLASSES = 50_000, 200, 30
SEED = 42


@dataclass(frozen=True)
class Report:
    """Everything a reader needs in order to judge the winning model."""

    task: str
    target: str
    features: list[str]
    dropped: dict[str, str]
    rows: tuple[int, int]  # training, test
    metric: str
    leaderboard: list[dict]
    best: str
    test: dict[str, float]
    baseline: dict[str, float]
    importance: list[tuple[str, float]]
    classes: list[str]
    confusion: list[list[int]]
    warnings: list[str]
    model: Pipeline


def load_csv(payload: bytes) -> pd.DataFrame:
    """Read an untrusted CSV, detecting its separator and encoding."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = payload.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise InputError("The file is not readable text. Save it as CSV (UTF-8) and try again.")
    header = text.lstrip().split("\n", 1)[0]
    separator = max(",;\t|", key=header.count)
    try:
        frame = pd.read_csv(io.StringIO(text), sep=separator, nrows=MAX_ROWS + 1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as error:
        raise InputError("The file could not be read as a CSV table.") from error
    if len(frame) > MAX_ROWS:
        raise InputError(f"The table is too large. Use at most {MAX_ROWS:,} rows.")
    if frame.shape[1] < 2 or frame.shape[1] > MAX_COLUMNS:
        raise InputError(f"The table needs between 2 and {MAX_COLUMNS} columns.")
    if frame.empty:
        raise InputError("The table has no rows.")
    frame.columns = [str(c).strip() for c in frame.columns]
    return frame


def infer_task(target: pd.Series) -> str:
    """Numbers with many distinct values are predicted as quantities, everything else as categories."""
    values = target.dropna()
    if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
        return "classification"
    whole = np.isclose(values % 1, 0).all()
    return "classification" if whole and values.nunique() <= 10 else "regression"


def profile(frame: pd.DataFrame) -> list[dict]:
    """One summary per column."""
    summary = []
    for name in frame.columns:
        column = frame[name]
        item = {
            "name": name,
            "kind": "number" if _is_number(column) else "text",
            "missing": int(column.isna().sum()),
            "unique": int(column.nunique()),
            "suggested_task": infer_task(column),
        }
        if _is_number(column) and column.notna().any():
            item |= {"min": float(column.min()), "mean": float(column.mean()), "max": float(column.max())}
        else:
            item["most_common"] = [str(v) for v in column.value_counts().index[:3]]
        summary.append(item)
    return summary


def _is_number(column: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)


def _unusable(frame: pd.DataFrame, names: list[str]) -> dict[str, str]:
    """Columns that cannot help on new data, with the reason."""
    dropped = {}
    for name in names:
        column = frame[name]
        unique, filled = column.nunique(), int(column.notna().sum())
        whole = _is_number(column) and filled and np.isclose(column.dropna() % 1, 0).all()
        if unique <= 1:
            dropped[name] = "always the same value"
        elif filled < 0.05 * len(frame):
            dropped[name] = "almost entirely missing"
        elif not _is_number(column) and unique > max(50, 0.5 * filled):
            dropped[name] = "nearly every value is different (names, codes or free text)"
        elif whole and unique == filled == len(frame) and column.is_monotonic_increasing and len(frame) > 20:
            dropped[name] = "looks like a row number"
    return dropped


def _preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    numbers = [c for c in frame if _is_number(frame[c])]
    texts = [c for c in frame if c not in numbers]
    number_steps = Pipeline(
        [("fill", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]
    )
    text_steps = Pipeline(
        [
            ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=20, sparse_output=False)),
        ]
    )
    return ColumnTransformer([("numbers", number_steps, numbers), ("texts", text_steps, texts)])


def _candidates(task: str) -> dict[str, object]:
    if task == "classification":
        return {
            "Logistic regression": LogisticRegression(max_iter=1000),
            "Random forest": RandomForestClassifier(200, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
            "Gradient boosting": HistGradientBoostingClassifier(random_state=SEED, learning_rate=0.06, max_iter=150),
        }
    return {
        "Ridge regression": Ridge(),
        "Random forest": RandomForestRegressor(200, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
        "Gradient boosting": HistGradientBoostingRegressor(random_state=SEED, learning_rate=0.06, max_iter=150),
    }


def _scores(task: str, truth: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    if task == "classification":
        return {
            "accuracy": float(accuracy_score(truth, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
            "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
        }
    return {
        "rmse": float(root_mean_squared_error(truth, predicted)),
        "mae": float(mean_absolute_error(truth, predicted)),
        "r2": float(r2_score(truth, predicted)),
    }


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    """Give text columns one plain type, so training and prediction see the same values."""
    frame = frame.copy()
    for name in frame.columns:
        if not _is_number(frame[name]):
            column = frame[name].astype(object)
            frame[name] = column.where(column.isna(), column.astype(str)).where(column.notna(), np.nan)
    return frame


def train(frame: pd.DataFrame, target: str, features: list[str] | None = None, task: str | None = None) -> Report:
    """Compare models by cross-validation, then score only the winner on the held-out 20%.

    Imputation, scaling and encoding live inside the pipeline. They are therefore refitted
    on every training fold and never see validation or test rows.
    """
    if target not in frame:
        raise InputError(f"There is no column called {target!r}.")
    features = [c for c in frame.columns if c != target] if features is None else list(dict.fromkeys(features))
    if missing := [c for c in features if c not in frame]:
        raise InputError(f"Unknown columns: {', '.join(missing)}")
    if target in features:
        raise InputError("The target cannot also be a feature.")
    task = task or infer_task(frame[target])
    if task not in ("classification", "regression"):
        raise InputError("task must be classification or regression")

    notes = []
    frame = frame.dropna(subset=[target]).reset_index(drop=True)
    y = frame[target]
    if task == "classification":
        y = y.astype(int).astype(str) if _is_number(y) and np.isclose(y % 1, 0).all() else y.astype(str)
        counts = y.value_counts()
        if rare := [str(c) for c in counts[counts < 5].index]:
            keep = ~y.isin(rare)
            frame, y = frame[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
            notes.append(f"Left out {len(rare)} classes with fewer than 5 rows.")
        if not 2 <= y.nunique() <= MAX_CLASSES:
            raise InputError(f"The target needs between 2 and {MAX_CLASSES} classes with at least 5 rows each.")
    elif not _is_number(y):
        raise InputError("Regression needs a numeric target.")
    if len(frame) < 40:
        raise InputError("At least 40 usable rows are needed for a meaningful test.")
    dropped = _unusable(frame, features)
    features = [c for c in features if c not in dropped]
    if not features:
        raise InputError("None of the chosen columns can be used for prediction.")

    classifying = task == "classification"
    x_train, x_test, y_train, y_test = train_test_split(
        prepare(frame[features]), y, test_size=0.2, random_state=SEED, stratify=y if classifying else None
    )
    folds = min(5, int(y_train.value_counts().min())) if classifying else 5
    splitter = (StratifiedKFold if classifying else KFold)(folds, shuffle=True, random_state=SEED)
    metric = "balanced_accuracy" if classifying else "neg_root_mean_squared_error"

    leaderboard, pipelines = [], {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for name, estimator in _candidates(task).items():
            pipeline = Pipeline([("prepare", _preprocessor(x_train)), ("model", estimator)])
            scores = np.abs(
                cross_val_score(pipeline, x_train, y_train, cv=splitter, scoring=metric, error_score="raise")
            )
            leaderboard.append({"model": name, "score": float(scores.mean()), "spread": float(scores.std())})
            pipelines[name] = pipeline
        leaderboard.sort(key=lambda row: row["score"], reverse=classifying)
        best = leaderboard[0]["model"]
        model = pipelines[best].fit(x_train, y_train)

    predicted = model.predict(x_test)
    test = _scores(task, y_test, predicted)
    dummy = DummyClassifier(strategy="most_frequent") if classifying else DummyRegressor()
    baseline = _scores(task, y_test, dummy.fit(x_train, y_train).predict(x_test))
    sample = x_test.sample(min(len(x_test), 1000), random_state=SEED)
    effect = permutation_importance(
        model, sample, y_test.loc[sample.index], scoring=metric, n_repeats=8, random_state=SEED
    ).importances_mean
    importance = sorted(zip(features, map(float, effect), strict=True), key=lambda pair: -pair[1])
    if (classifying and test["balanced_accuracy"] > 0.995) or (not classifying and test["r2"] > 0.995):
        notes.append(
            f"The score is almost perfect. Check that {importance[0][0]!r} would really be known before the prediction."
        )
    if len(y_test) < 50:
        notes.append(f"The test set has only {len(y_test)} rows, so its scores can be off by several points.")
    classes = sorted(y.unique()) if classifying else []
    return Report(
        task,
        target,
        features,
        dropped,
        (len(x_train), len(x_test)),
        "balanced_accuracy" if classifying else "rmse",
        leaderboard,
        best,
        test,
        baseline,
        importance,
        classes,
        confusion_matrix(y_test, predicted, labels=classes).tolist() if classifying else [],
        notes,
        model,
    )


def predict(model: Pipeline, features: list[str], rows: pd.DataFrame) -> list[dict]:
    """Predict new rows; columns the model needs but the rows lack count as missing."""
    numbers = set(model.named_steps["prepare"].transformers_[0][2])
    table = rows.reindex(columns=features)
    for name in numbers:
        table[name] = pd.to_numeric(table[name], errors="coerce")
    for name in set(features) - numbers:
        table[name] = table[name].astype(object)
    table = prepare(table)
    predicted = model.predict(table)
    if not hasattr(model, "predict_proba"):
        return [{"prediction": float(value)} for value in predicted]
    confidence = model.predict_proba(table).max(axis=1)
    return [{"prediction": str(v), "confidence": float(c)} for v, c in zip(predicted, confidence, strict=True)]
