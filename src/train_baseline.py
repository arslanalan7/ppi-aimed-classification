"""Train and evaluate a TF-IDF + Logistic Regression baseline on AIMed."""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

BASE_URL = (
    "https://raw.githubusercontent.com/BNLNLP/PPI-Relation-Extraction/"
    "main/datasets/PPI/original/AImed/"
)
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "aimed"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def ensure_fold(fold: int) -> tuple[Path, Path]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    paths = (DATA_DIR / f"train_{fold}.json", DATA_DIR / f"test_{fold}.json")
    for path in paths:
        if not path.exists():
            urlretrieve(BASE_URL + path.name, path)
    return paths


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def unpack(rows: list[dict]) -> tuple[list[str], list[int]]:
    texts, labels = [], []
    for row in rows:
        relations = row["relation"]
        if len(relations) != 1:
            raise ValueError(f"Expected one target pair per record, got {len(relations)}: {row['id']}")
        texts.append(row["text_with_entity_marker"])
        labels.append(int(relations[0]["relation_type"] == "positive"))
    return texts, labels


def run(fold: int) -> dict:
    train_path, test_path = ensure_fold(fold)
    train_rows, test_rows = read_jsonl(train_path), read_jsonl(test_path)
    x_train, y_train = unpack(train_rows)
    x_test, y_test = unpack(test_rows)
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42),
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    report = classification_report(
        y_test, predictions, labels=[0, 1], target_names=["negative", "positive"],
        output_dict=True, zero_division=0,
    )
    result = {
        "dataset": "AIMed unified benchmark",
        "fold": fold,
        "train_size": len(train_rows),
        "test_size": len(test_rows),
        "train_label_counts": {"negative": y_train.count(0), "positive": y_train.count(1)},
        "test_label_counts": {"negative": y_test.count(0), "positive": y_test.count(1)},
        "accuracy": accuracy_score(y_test, predictions),
        "macro_f1": f1_score(y_test, predictions, average="macro"),
        "confusion_matrix_labels_negative_positive": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
        "classification_report": report,
        "model": {
            "features": "TF-IDF word n-grams (1, 2), min_df=2, sublinear_tf=True",
            "classifier": "LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42)",
        },
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    output = RESULTS_DIR / f"baseline_fold{fold}.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nSaved: {output}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0, choices=range(10))
    run(parser.parse_args().fold)
