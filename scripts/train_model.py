
import json
import math
from pathlib import Path
from datetime import datetime, timezone

import joblib
import pandas as pd
import sklearn

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


ROOT = Path(__file__).resolve().parent.parent

DATASET_FILE = ROOT / "dataset" / "og_token_dataset.csv"
LABEL_FILE = ROOT / "dataset" / "labels.csv"

MODEL_DIR = ROOT / "models"
MODEL_FILE = MODEL_DIR / "og_token_model.joblib"
METADATA_FILE = MODEL_DIR / "model_metadata.json"

RANDOM_STATE = 42


def load_data():

    data = pd.read_csv(DATASET_FILE)
    labels = pd.read_csv(LABEL_FILE)

    required = {"token", "context", "label", "source"}

    if not required.issubset(data.columns):
        raise ValueError("Dataset is missing required columns.")

    if not {"label_name", "status"}.issubset(labels.columns):
        raise ValueError("Label registry is missing required columns.")

    data = data.dropna(subset=["token", "context", "label"])

    for column in ["token", "context", "label"]:
        data[column] = data[column].astype(str).str.strip()

    active_labels = set(
        labels.loc[
            labels["status"].astype(str).str.strip().str.lower() == "active",
            "label_name"
        ].astype(str).str.strip()
    )

    if len(active_labels) < 2:
        raise ValueError("At least two active labels are required.")

    if data.empty:
        raise ValueError("Training dataset is empty.")

    unknown = set(data["label"].unique()) - active_labels

    if unknown:
        raise ValueError(
            f"Dataset contains unregistered or inactive labels: {unknown}"
        )

    # One primary label per token example.
    data = data.drop_duplicates(
        subset=["token", "context", "label"]
    )

    if data["label"].nunique() < 2:
        raise ValueError("Dataset needs at least two represented labels.")

    return data, sorted(active_labels)


def prepare_text(data):

    # Preserve the token and its surrounding context.
    return (
        "TOKEN " + data["token"] +
        " CONTEXT " + data["context"]
    )


def create_model():

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                analyzer="word",
                sublinear_tf=True,
                max_features=30000
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            )
        )
    ])


def main():

    print("\n========== OG ML TRAINER ==========\n")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    data, active_labels = load_data()

    X = prepare_text(data)
    y = data["label"]

    print("Training examples:", len(data))
    print("Active labels:", len(active_labels))

    # Evaluate only when each represented class has enough examples.
    counts = y.value_counts()
    represented_classes = len(counts)

    can_evaluate = (
        counts.min() >= 2
        and len(data) >= 2 * represented_classes
    )

    metrics = {
        "evaluation_method": "not_available",
        "accuracy": None,
        "classification_report": None
    }

    if can_evaluate:

        test_count = max(
            represented_classes,
            math.ceil(len(data) * 0.20)
        )

        # Ensure at least one training example per class.
        test_count = min(
            test_count,
            len(data) - represented_classes
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_count,
            random_state=RANDOM_STATE,
            stratify=y
        )

        evaluation_model = create_model()

        evaluation_model.fit(X_train, y_train)

        predictions = evaluation_model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        report = classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        )

        metrics = {
            "evaluation_method": "stratified_holdout",
            "accuracy": round(float(accuracy), 4),
            "classification_report": report
        }

        print("\nEvaluation accuracy:", round(accuracy * 100, 2), "%")

    else:
        print(
            "\nWARNING: Not enough examples for reliable "
            "holdout evaluation."
        )

    # Train the final model using all available data.
    final_model = create_model()
    final_model.fit(X, y)

    joblib.dump(final_model, MODEL_FILE)

    metadata = {
        "model_name": "OG Token Classifier",
        "model_version": 1,
        "algorithm": "TF-IDF + Logistic Regression",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_file": str(MODEL_FILE.relative_to(ROOT)),
        "sklearn_version": sklearn.__version__,
        "training_examples": int(len(data)),
        "active_labels": active_labels,
        "trained_labels": sorted(y.unique().tolist()),
        "label_mapping": {
            label: index
            for index, label in enumerate(
                final_model.named_steps["classifier"].classes_
            )
        },
        "evaluation": metrics
    }

    # Increment the version if metadata already exists.
    if METADATA_FILE.exists():
        try:
            old_metadata = json.loads(
                METADATA_FILE.read_text(encoding="utf-8")
            )
            metadata["model_version"] = (
                int(old_metadata.get("model_version", 0)) + 1
            )
        except (ValueError, TypeError):
            pass

    METADATA_FILE.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    print("\nModel saved:", MODEL_FILE)
    print("Metadata saved:", METADATA_FILE)
    print("Model version:", metadata["model_version"])

    print("\n========== TRAINING COMPLETE ==========")


if __name__ == "__main__":
    main()
