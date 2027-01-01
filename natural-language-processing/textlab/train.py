"""Train the sentiment and topic models and report scores on untouched test sets.

    python -m textlab.train

Model settings are chosen on development data only. VADER is scored on the same
sentiment test set as a baseline.
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .linear import LinearModel, features

ARTIFACTS = Path(__file__).parent / "artifacts"
RAW = "https://raw.githubusercontent.com/"
SOURCES = {
    "sst2-train.tsv": RAW + "clairett/pytorch-sentiment-classification/master/data/SST2/train.tsv",
    "sst2-dev.tsv": RAW + "clairett/pytorch-sentiment-classification/master/data/SST2/dev.tsv",
    "sst2-test.tsv": RAW + "clairett/pytorch-sentiment-classification/master/data/SST2/test.tsv",
    "ag_train.csv": RAW + "mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv",
    "ag_test.csv": RAW + "mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv",
}


def fetch(cache: Path, name: str) -> Path:
    path = cache / name
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SOURCES[name], timeout=120) as response:
            path.write_bytes(response.read())
    return path


def read_sst(path: Path) -> tuple[list[str], np.ndarray]:
    rows = [line.rsplit("\t", 1) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [text for text, _ in rows], np.array([int(label) for _, label in rows])


def read_news(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    return [f"{title}. {body}".replace("\\", " ") for _, title, body in rows], np.array([int(r[0]) - 1 for r in rows])


def fit(texts: list[str], y: np.ndarray, c: float, min_df: int, limit: int | None, labels: list[str]) -> LinearModel:
    vectoriser = TfidfVectorizer(analyzer=features, sublinear_tf=True, min_df=min_df, max_features=limit)
    x = vectoriser.fit_transform(texts)
    classifier = LogisticRegression(alpha=1 / c, max_iter=400).fit(x, y)
    weights, bias = classifier.coef_, classifier.intercept_
    if len(labels) == 2:  # scikit-learn stores one row for two classes
        weights, bias = np.vstack([-weights, weights]) / 2, np.concatenate([-bias, bias]) / 2
    names = vectoriser.get_feature_names_out()
    return LinearModel(labels, {str(n): i for i, n in enumerate(names)}, vectoriser.idf_, weights, bias)


def score(model: LinearModel, texts: list[str], y: np.ndarray) -> tuple[float, float, np.ndarray]:
    predicted = np.array([int(model.predict(text).argmax()) for text in texts])
    return float(accuracy_score(y, predicted)), float(f1_score(y, predicted, average="macro")), predicted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/nlp"))
    args = parser.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)

    train, dev, test = (read_sst(fetch(args.data, f"sst2-{part}.tsv")) for part in ("train", "dev", "test"))
    names = ["negative", "positive"]
    trials = {c: score(fit(*train, c, 1, None, names), *dev)[0] for c in (1, 3, 10, 30)}
    best = max(trials, key=trials.get)
    sentiment = fit(train[0] + dev[0], np.concatenate([train[1], dev[1]]), best, 1, None, names)
    accuracy, f1, _ = score(sentiment, *test)
    vader = SentimentIntensityAnalyzer()
    baseline = np.array([int(vader.polarity_scores(text)["compound"] >= 0) for text in test[0]])
    sentiment.save(ARTIFACTS / "sentiment.npz")
    report = {
        "sentiment": {
            "dataset": "SST-2 sentences (7,792 for training, 1,821 for testing)",
            "test_accuracy": accuracy,
            "test_macro_f1": f1,
            "vader_baseline_accuracy": float((baseline == test[1]).mean()),
            "chosen_c": best,
        }
    }
    print(json.dumps(report), flush=True)

    texts, y = read_news(fetch(args.data, "ag_train.csv"))
    news_test = read_news(fetch(args.data, "ag_test.csv"))
    topics = ["world", "sports", "business", "science and technology"]
    part, held, y_part, y_held = train_test_split(texts, y, test_size=0.1, random_state=7, stratify=y)
    trials = {c: score(fit(part, y_part, c, 3, 60_000, topics), held, y_held)[0] for c in (3, 10)}
    best = max(trials, key=trials.get)
    model = fit(texts, y, best, 3, 60_000, topics)
    accuracy, f1, predicted = score(model, *news_test)
    model.save(ARTIFACTS / "topics.npz")
    report["topics"] = {
        "dataset": "AG News (120,000 articles for training, 7,600 for testing)",
        "test_accuracy": accuracy,
        "test_macro_f1": f1,
        "chosen_c": best,
        "labels": topics,
        "confusion_matrix": confusion_matrix(news_test[1], predicted).tolist(),
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["topics"]))


if __name__ == "__main__":
    main()
