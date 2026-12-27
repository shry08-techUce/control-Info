import argparse
import hashlib
import json
import os
import platform
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

if __package__:
    from .dataset_validation import (
        example_fingerprint,
        text_fingerprint,
        validate_dataset,
    )
    from .label_taxonomy import MIN_EXAMPLES_PER_LABEL
    from .text_preprocessing import PREPROCESSING_VERSION, build_feature_document
else:
    from dataset_validation import (
        example_fingerprint,
        text_fingerprint,
        validate_dataset,
    )
    from label_taxonomy import MIN_EXAMPLES_PER_LABEL
    from text_preprocessing import PREPROCESSING_VERSION, build_feature_document


ROOT = Path(__file__).resolve().parent.parent
DATASET_FILE = ROOT / "dataset" / "og_token_dataset.csv"
LABEL_FILE = ROOT / "dataset" / "labels.csv"
MODEL_DIR = ROOT / "models"
MODEL_FILE = MODEL_DIR / "og_token_model.candidate.joblib"
METADATA_FILE = MODEL_DIR / "candidate_model_metadata.json"
RANDOM_STATE = 42

ALGORITHMS = ("logistic_regression", "linear_svm", "random_forest")


def load_data(dataset_path=DATASET_FILE, label_path=LABEL_FILE):
    """Load only rows that pass the shared dataset and registry validation."""
    validation = validate_dataset(
        Path(dataset_path),
        Path(label_path),
        training_only=True,
    )
    if not validation.is_valid:
        details = "\n".join(f"- {error}" for error in validation.errors)
        raise ValueError(f"Training dataset validation failed:\n{details}")
    return pd.DataFrame(validation.rows), validation.active_labels


def prepare_text(data):
    return [
        build_feature_document(str(token), str(context))
        for token, context in zip(data["token"], data["context"])
    ]


def create_model(algorithm="logistic_regression"):
    """Create an explicitly selected candidate classifier and shared TF-IDF pipeline."""
    if algorithm == "logistic_regression":
        classifier = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
    elif algorithm == "linear_svm":
        classifier = CalibratedClassifierCV(
            estimator=LinearSVC(
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            method="sigmoid",
            cv=3,
        )
    elif algorithm == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        raise ValueError(
            f"Unsupported algorithm '{algorithm}'. Choose from: {ALGORITHMS}"
        )

    return Pipeline(
        [
            (
                "tfidf",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                lowercase=False,
                                ngram_range=(1, 3),
                                analyzer="word",
                                token_pattern=r"(?u)\b\w+\b",
                                sublinear_tf=True,
                                max_features=30000,
                            ),
                        ),
                        (
                            "character",
                            TfidfVectorizer(
                                lowercase=False,
                                ngram_range=(2, 5),
                                analyzer="char_wb",
                                sublinear_tf=True,
                                max_features=50000,
                            ),
                        ),
                    ]
                ),
            ),
            ("classifier", classifier),
        ]
    )


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _next_candidate_version(metadata_path):
    if not metadata_path.exists():
        return 1
    try:
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Cannot read existing candidate metadata at {metadata_path}: {error}"
        ) from error
    version = previous.get("model_version")
    if not isinstance(version, int) or version < 1:
        raise ValueError("Existing candidate metadata has an invalid model_version")
    return version + 1


def _write_json_atomically(path, value):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(value, temporary, indent=2, sort_keys=True)
            temporary.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def train_model(
    dataset_path=DATASET_FILE,
    label_path=LABEL_FILE,
    model_path=MODEL_FILE,
    metadata_path=METADATA_FILE,
    algorithm="logistic_regression",
    model_version=None,
    dataset_version=None,
):
    dataset_path = Path(dataset_path)
    label_path = Path(label_path)
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)

    validation = validate_dataset(
        dataset_path,
        label_path,
        training_only=True,
    )
    if not validation.is_valid:
        details = "\n".join(f"- {error}" for error in validation.errors)
        raise ValueError(f"Training dataset validation failed:\n{details}")
    if algorithm not in ALGORITHMS:
        raise ValueError(
            f"Unsupported algorithm '{algorithm}'. Choose from: {ALGORITHMS}"
        )
    if model_version is not None and (
        isinstance(model_version, bool)
        or not isinstance(model_version, int)
        or model_version < 1
    ):
        raise ValueError("model_version must be a positive integer.")

    data = pd.DataFrame(validation.rows)
    features = prepare_text(data)
    targets = data["label"]
    model = create_model(algorithm)
    model.fit(features, targets)
    model.preprocessing_version = PREPROCESSING_VERSION

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_model_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=model_path.parent,
            prefix=f".{model_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_model_path = Path(temporary.name)
        joblib.dump(model, temporary_model_path)
        artifact_hash = _sha256_file(temporary_model_path)
        resolved_model_version = (
            model_version
            if model_version is not None
            else _next_candidate_version(metadata_path)
        )
        resolved_dataset_version = dataset_version
        version_metadata_path = dataset_path.parent / "metadata.json"
        if resolved_dataset_version is None and version_metadata_path.is_file():
            try:
                version_metadata = json.loads(
                    version_metadata_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"Cannot read dataset version metadata at "
                    f"{version_metadata_path}: {error}"
                ) from error
            resolved_dataset_version = version_metadata.get("dataset_version")

        trained_labels = sorted(str(label) for label in model.classes_)
        has_explicit_splits = bool(validation.split_counts)
        insufficient_labels = {
            label: count
            for label, count in validation.class_counts.items()
            if count < MIN_EXAMPLES_PER_LABEL
        }
        metadata = {
            "model_schema_version": 1,
            "model_name": "OG Token Classifier",
            "model_version": resolved_model_version,
            "release_channel": "candidate",
            "approved": False,
            "algorithm": algorithm,
            "algorithm_display_name": {
                "logistic_regression": "TF-IDF + Logistic Regression",
                "linear_svm": "TF-IDF + calibrated Linear SVM",
                "random_forest": "TF-IDF + Random Forest (experimental)",
            }[algorithm],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model_file": model_path.relative_to(ROOT).as_posix()
            if model_path.is_relative_to(ROOT)
            else model_path.name,
            "artifact_sha256": artifact_hash,
            "sklearn_version": sklearn.__version__,
            "python_version": platform.python_version(),
            "training_examples": int(len(data)),
            "training_split": (
                "train" if has_explicit_splits else "all_validated_dataset_rows"
            ),
            "test_examples_used_for_training": 0,
            "test_examples_in_dataset": validation.split_counts.get("test", 0),
            "validation_examples_in_dataset": validation.split_counts.get(
                "validation", 0
            ),
            "validation_examples_used_for_training": 0,
            "training_dataset_file": dataset_path.relative_to(ROOT).as_posix()
            if dataset_path.is_relative_to(ROOT)
            else dataset_path.name,
            "dataset_version": resolved_dataset_version,
            "dataset_version_sha256": _sha256_file(dataset_path),
            "training_example_fingerprints": sorted(
                example_fingerprint(row["token"], row["context"])
                for row in validation.rows
            ),
            "training_token_fingerprints": sorted(
                text_fingerprint(row["token"]) for row in validation.rows
            ),
            "training_context_fingerprints": sorted(
                text_fingerprint(row["context"]) for row in validation.rows
            ),
            "preprocessing_version": PREPROCESSING_VERSION,
            "feature_configuration": {
                "word_analyzer": "word",
                "word_ngram_range": [1, 3],
                "character_analyzer": "char_wb",
                "character_ngram_range": [2, 5],
            },
            "model_configuration": {
                "algorithm": algorithm,
                "random_state": RANDOM_STATE,
                "confidence_threshold": 0.55,
                "parameters": {
                    "logistic_regression": {
                        "max_iter": 1000,
                        "class_weight": "balanced",
                    },
                    "linear_svm": {
                        "class_weight": "balanced",
                        "calibration": "sigmoid",
                        "calibration_cv": 3,
                    },
                    "random_forest": {
                        "n_estimators": 300,
                        "class_weight": "balanced_subsample",
                    },
                }[algorithm],
            },
            "supported_labels": validation.active_labels,
            "active_labels": validation.active_labels,
            "trained_labels": trained_labels,
            "class_distribution": validation.class_counts,
            "labels_without_examples": [
                label
                for label, count in validation.class_counts.items()
                if count == 0
            ],
            "insufficiently_represented_labels": insufficient_labels,
            "label_mapping": {
                label: index
                for index, label in enumerate(trained_labels)
            },
            "evaluation": {
                "status": "not_run",
                "accuracy": None,
                "reason": (
                    "Task 03 training data has no independent test split; "
                    "evaluation is reserved for Task 04."
                ),
            },
            "dataset_warnings": validation.warnings,
        }

        os.replace(temporary_model_path, model_path)
        temporary_model_path = None
        _write_json_atomically(metadata_path, metadata)
        return metadata
    finally:
        if temporary_model_path is not None and temporary_model_path.exists():
            temporary_model_path.unlink()


def main():
    parser = argparse.ArgumentParser(description="Train an OG classifier candidate.")
    parser.add_argument(
        "--algorithm",
        choices=ALGORITHMS,
        default="logistic_regression",
        help="Candidate algorithm; Logistic Regression is the baseline.",
    )
    parser.add_argument("--dataset", type=Path, default=DATASET_FILE)
    parser.add_argument("--labels", type=Path, default=LABEL_FILE)
    parser.add_argument("--model-output", type=Path, default=MODEL_FILE)
    parser.add_argument("--metadata-output", type=Path, default=METADATA_FILE)
    args = parser.parse_args()

    metadata = train_model(
        dataset_path=args.dataset,
        label_path=args.labels,
        model_path=args.model_output,
        metadata_path=args.metadata_output,
        algorithm=args.algorithm,
    )
    print("Candidate model saved:", args.model_output)
    print("Candidate metadata saved:", args.metadata_output)
    print("Trained labels:", ", ".join(metadata["trained_labels"]))
    print(
        "Labels without examples:",
        ", ".join(metadata["labels_without_examples"]) or "none",
    )
    print("Evaluation: not run (independent evaluation is Task 04)")
    for warning in metadata["dataset_warnings"]:
        print("WARNING:", warning)


if __name__ == "__main__":
    main()
