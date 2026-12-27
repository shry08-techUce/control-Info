import argparse
import hashlib
import json
import math
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn
from sklearn.pipeline import Pipeline

if __package__:
    from .feedback_manager import (
        FeedbackStorageError,
        FeedbackStore,
        FeedbackValidationError,
    )
    from .label_taxonomy import UNKNOWN_LABEL, load_registered_labels
    from .prediction_protocol import (
        ProtocolError,
        TokenRequestError,
        error_response,
        parse_json_line,
        parse_prediction_request,
        serialize_response,
    )
    from .text_preprocessing import model_input
else:
    from feedback_manager import (
        FeedbackStorageError,
        FeedbackStore,
        FeedbackValidationError,
    )
    from label_taxonomy import UNKNOWN_LABEL, load_registered_labels
    from prediction_protocol import (
        ProtocolError,
        TokenRequestError,
        error_response,
        parse_json_line,
        parse_prediction_request,
        serialize_response,
    )
    from text_preprocessing import model_input


ROOT = Path(__file__).resolve().parent.parent
LABEL_FILE = ROOT / "dataset" / "labels.csv"
MODEL_DIR = ROOT / "models"
APPROVED_MODEL_FILE = MODEL_DIR / "og_token_model.joblib"
APPROVED_METADATA_FILE = MODEL_DIR / "model_metadata.json"
CANDIDATE_MODEL_FILE = MODEL_DIR / "og_token_model.candidate.joblib"
CANDIDATE_METADATA_FILE = MODEL_DIR / "candidate_model_metadata.json"
REVIEW_LOG_FILE = ROOT / "reports" / "low_confidence_predictions.jsonl"
DEFAULT_CONFIDENCE_THRESHOLD = 0.55
MAX_ALTERNATIVES = 3


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _feedback_error(request_id, model_version, code, message):
    error = {"code": code, "message": message}
    return {
        "request_id": request_id,
        "model_version": model_version,
        "status": "error",
        "feedback_id": None,
        "feedback_status": None,
        "duplicate": False,
        "conflict": False,
        "training_eligible": False,
        "errors": [error],
        "error": error,
    }


def _metadata_and_paths(model_choice, metadata_path=None):
    if model_choice not in ("approved", "candidate"):
        raise ValueError("Model choice must be 'approved' or 'candidate'.")
    if metadata_path is None:
        metadata_path = (
            APPROVED_METADATA_FILE
            if model_choice == "approved"
            else CANDIDATE_METADATA_FILE
        )
    metadata_path = Path(metadata_path)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Model metadata not found: {metadata_path}")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid model metadata JSON: {error}") from error
    if not isinstance(metadata, dict):
        raise ValueError("Model metadata must be a JSON object.")

    model_file = metadata.get("model_file")
    if not isinstance(model_file, str) or not model_file.strip():
        raise ValueError("Model metadata has no valid model_file.")
    relative_path = Path(model_file.replace("\\", "/"))
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError("Model metadata model_file must be a safe relative path.")

    # The original approved metadata stores paths relative to the repository root.
    if relative_path.parts and relative_path.parts[0].casefold() == "models":
        artifact_root = MODEL_DIR.resolve()
        artifact_path = ROOT.joinpath(relative_path).resolve()
    else:
        artifact_root = metadata_path.parent.resolve()
        artifact_path = metadata_path.parent.joinpath(relative_path).resolve()
    try:
        artifact_path.relative_to(artifact_root)
    except ValueError as error:
        raise ValueError("Model artifact must remain inside its model directory.") from error
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")

    return metadata, artifact_path


def _validate_metadata(metadata, model_choice):
    version = metadata.get("model_version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError("Model metadata has an invalid model_version.")

    metadata_labels = metadata.get("supported_labels", metadata.get("active_labels"))
    registered_labels = set(load_registered_labels(LABEL_FILE))
    if (
        not isinstance(metadata_labels, list)
        or not all(isinstance(label, str) for label in metadata_labels)
        or len(metadata_labels) != len(set(metadata_labels))
        or not set(metadata_labels).issubset(registered_labels)
    ):
        raise ValueError("Model metadata contains labels outside the active registry.")

    trained_labels = metadata.get("trained_labels")
    if (
        not isinstance(trained_labels, list)
        or not trained_labels
        or not all(isinstance(label, str) for label in trained_labels)
        or len(trained_labels) != len(set(trained_labels))
        or not set(trained_labels).issubset(set(metadata_labels))
    ):
        raise ValueError("Model metadata has invalid trained_labels.")

    stored_sklearn = metadata.get("sklearn_version")
    if not isinstance(stored_sklearn, str):
        raise ValueError("Model metadata has no sklearn_version.")
    stored_compatibility = ".".join(stored_sklearn.split(".")[:2])
    running_compatibility = ".".join(sklearn.__version__.split(".")[:2])
    if stored_compatibility != running_compatibility:
        raise RuntimeError(
            "Model sklearn version is incompatible: "
            f"artifact uses {stored_sklearn}, runtime uses {sklearn.__version__}."
        )

    if model_choice == "candidate":
        if (
            metadata.get("release_channel") != "candidate"
            or metadata.get("approved") is not False
            or metadata.get("model_schema_version") != 1
        ):
            raise ValueError("Candidate metadata has invalid approval or schema state.")
        dataset_hash = metadata.get("dataset_version_sha256")
        if (
            not isinstance(dataset_hash, str)
            or len(dataset_hash) != 64
            or any(character not in "0123456789abcdef" for character in dataset_hash)
        ):
            raise ValueError("Candidate metadata has no valid dataset SHA-256.")
        model_configuration = metadata.get("model_configuration")
        if (
            not isinstance(model_configuration, dict)
            or model_configuration.get("algorithm") != metadata.get("algorithm")
        ):
            raise ValueError("Candidate metadata has invalid model configuration.")
        artifact_hash = metadata.get("artifact_sha256")
        if (
            not isinstance(artifact_hash, str)
            or len(artifact_hash) != 64
            or any(character not in "0123456789abcdef" for character in artifact_hash)
        ):
            raise ValueError("Candidate metadata has no valid artifact SHA-256.")
    elif (
        metadata.get("release_channel") not in (None, "approved")
        or metadata.get("approved") is False
    ):
        raise ValueError("Selected model metadata does not identify an approved model.")


def load_model(model_choice="approved", metadata_path=None):
    metadata, artifact_path = _metadata_and_paths(model_choice, metadata_path)
    _validate_metadata(metadata, model_choice)

    expected_hash = metadata.get("artifact_sha256")
    if expected_hash is not None and _sha256_file(artifact_path) != expected_hash:
        raise ValueError("Model artifact SHA-256 does not match its metadata.")
    if model_choice == "candidate" and expected_hash is None:
        raise ValueError("Candidate model integrity hash is required.")

    try:
        model = joblib.load(artifact_path)
    except (
        AttributeError,
        EOFError,
        ImportError,
        ModuleNotFoundError,
        pickle.UnpicklingError,
        TypeError,
        ValueError,
    ) as error:
        raise RuntimeError(f"Unable to deserialize model artifact: {error}") from error

    if not isinstance(model, Pipeline):
        raise ValueError("Model artifact is not a supported scikit-learn Pipeline.")
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError("Model pipeline does not support probability estimates.")
    classes = getattr(model, "classes_", None)
    if classes is None or set(str(label) for label in classes) != set(
        metadata["trained_labels"]
    ):
        raise ValueError("Model classes do not match metadata trained_labels.")
    if getattr(model, "preprocessing_version", None) != metadata.get(
        "preprocessing_version"
    ):
        raise ValueError("Model preprocessing version does not match metadata.")
    label_mapping = metadata.get("label_mapping")
    if label_mapping is not None and label_mapping != {
        str(label): index for index, label in enumerate(model.classes_)
    }:
        raise ValueError("Model classes do not match metadata label_mapping.")

    metadata["integrity_status"] = (
        "sha256_verified" if expected_hash else "legacy_approved_without_hash"
    )
    return model, metadata


def _validated_threshold(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Confidence threshold must be a number between 0 and 1.")
    threshold = float(value)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Confidence threshold must be between 0 and 1.")
    return threshold


def _versions_match(requested, actual):
    if str(requested) == str(actual):
        return True
    if not isinstance(requested, str) or isinstance(actual, bool):
        return False
    components = requested.split(".")
    if not components or not all(component.isdecimal() for component in components):
        return False
    numeric_components = [int(component) for component in components]
    while len(numeric_components) > 1 and numeric_components[-1] == 0:
        numeric_components.pop()
    return len(numeric_components) == 1 and numeric_components[0] == actual


def _normalize_batch_item(item, context):
    if isinstance(item, str):
        token = item
        token_context = context
    elif isinstance(item, dict):
        token = item.get("text", item.get("token"))
        token_context = item.get("context", context)
        if not isinstance(token, str):
            raise ValueError("Each token object must contain a string token.")
        if not isinstance(token_context, str):
            raise ValueError("Each token context must be a string.")
    else:
        raise ValueError("Each token must be a string or token/context object.")
    return token, token_context


def _classify_one(model, metadata, token, context, threshold):
    if not token.strip():
        return (
            {
                "token": token,
                "label": UNKNOWN_LABEL,
                "suggested_label": UNKNOWN_LABEL,
                "confidence": 0.0,
                "alternatives": [],
            },
            None,
        )

    text = model_input(token, context, metadata, model)
    probabilities = model.predict_proba([text])[0]
    classes = [str(label) for label in model.classes_]
    if len(probabilities) != len(classes):
        raise ValueError("Model returned a probability count inconsistent with classes.")
    probabilities = [float(probability) for probability in probabilities]
    if (
        any(
            not math.isfinite(probability) or not 0.0 <= probability <= 1.0
            for probability in probabilities
        )
        or not math.isclose(sum(probabilities), 1.0, rel_tol=1e-5, abs_tol=1e-5)
    ):
        raise ValueError("Model returned an invalid probability distribution.")
    ranked_indices = sorted(
        range(len(probabilities)),
        key=lambda index: probabilities[index],
        reverse=True,
    )
    best_index = ranked_indices[0]
    predicted_label = classes[best_index]
    confidence = probabilities[best_index]
    final_label = predicted_label if confidence >= threshold else UNKNOWN_LABEL
    alternatives = [
        {
            "label": classes[index],
            "confidence": round(probabilities[index], 4),
        }
        for index in ranked_indices[:MAX_ALTERNATIVES]
    ]
    result = {
        "token": token,
        "label": final_label,
        "suggested_label": predicted_label,
        "confidence": round(confidence, 4),
        "alternatives": alternatives,
    }
    review_record = None
    if confidence < threshold:
        review_record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": metadata["model_version"],
            "token": token,
            "context": context,
            "suggested_label": predicted_label,
            "confidence": round(confidence, 4),
            "threshold": threshold,
        }
    return result, review_record


def _append_review_records(path, records):
    if not records:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("a", encoding="utf-8", newline="\n") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as error:
        raise OSError(f"Unable to write low-confidence review log {path}: {error}") from error


def classify_tokens(
    model,
    metadata,
    tokens,
    context="",
    confidence_threshold=None,
    review_log_path=REVIEW_LOG_FILE,
):
    if not isinstance(context, str):
        raise ValueError("Context must be a string.")
    if not isinstance(tokens, (list, tuple)):
        raise ValueError("Tokens must be an array.")
    if confidence_threshold is None:
        model_configuration = metadata.get("model_configuration", {})
        if not isinstance(model_configuration, dict):
            raise ValueError("Model metadata has invalid model_configuration.")
        confidence_threshold = model_configuration.get(
            "confidence_threshold",
            DEFAULT_CONFIDENCE_THRESHOLD,
        )
    threshold = _validated_threshold(confidence_threshold)
    results = []
    review_records = []

    for item in tokens:
        token, token_context = _normalize_batch_item(item, context)
        result, review_record = _classify_one(
            model,
            metadata,
            token,
            token_context,
            threshold,
        )
        results.append(result)
        if review_record is not None:
            review_records.append(review_record)

    _append_review_records(review_log_path, review_records)
    return {
        "model_version": metadata["model_version"],
        "confidence_threshold": threshold,
        "results": results,
    }


class PredictionService:
    """Persistent model owner and JSON request processor."""

    def __init__(
        self,
        model_choice="approved",
        confidence_threshold=None,
        review_log_path=REVIEW_LOG_FILE,
        metadata_path=None,
        feedback_store=None,
    ):
        self.model = None
        self.metadata = None
        self.model_choice = model_choice
        self.confidence_threshold = confidence_threshold
        self.review_log_path = Path(review_log_path)
        self._initial_metadata_path = metadata_path
        self.feedback_store = feedback_store or FeedbackStore()
        self.startup_error = None
        try:
            self._load_model(model_choice, metadata_path)
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            self.startup_error = str(error)

    @property
    def model_version(self):
        return self.metadata.get("model_version") if self.metadata else None

    def _threshold_for(self, metadata):
        threshold = self.confidence_threshold
        if threshold is None:
            model_configuration = metadata.get("model_configuration", {})
            if not isinstance(model_configuration, dict):
                raise ValueError("Model metadata has invalid model_configuration.")
            threshold = model_configuration.get(
                "confidence_threshold",
                DEFAULT_CONFIDENCE_THRESHOLD,
            )
        return _validated_threshold(threshold)

    def _load_model(self, model_choice, metadata_path=None):
        model, metadata = load_model(model_choice, metadata_path=metadata_path)
        threshold = self._threshold_for(metadata)
        self.model = model
        self.metadata = metadata
        self.model_choice = model_choice
        self.effective_threshold = threshold
        self.startup_error = None

    def reload_model(self, model_choice, expected_version=None):
        if model_choice not in ("approved", "candidate"):
            raise ValueError("Model choice must be 'approved' or 'candidate'.")
        metadata_path = (
            self._initial_metadata_path
            if model_choice == self.model_choice
            else None
        )
        model, metadata = load_model(model_choice, metadata_path=metadata_path)
        threshold = self._threshold_for(metadata)
        actual_version = metadata["model_version"]
        if (
            expected_version is not None
            and not _versions_match(expected_version, actual_version)
        ):
            raise ValueError(
                "Reloaded model version does not match expected_model_version."
            )

        self.model = model
        self.metadata = metadata
        self.model_choice = model_choice
        self.effective_threshold = threshold
        self.startup_error = None
        return actual_version

    def _handle_reload(self, request):
        request_id = request.get("request_id")
        if request_id is not None and (
            not isinstance(request_id, str) or not request_id.strip()
        ):
            return error_response(
                None,
                self.model_version,
                "invalid_request_id",
                "request_id must be a non-empty string when provided.",
            )
        model_choice = request.get("model", self.model_choice)
        expected_version = request.get("expected_model_version")
        if expected_version is not None and (
            isinstance(expected_version, bool)
            or not isinstance(expected_version, (str, int))
        ):
            return error_response(
                request_id,
                self.model_version,
                "invalid_model_version",
                "expected_model_version must be a string or integer.",
            )
        try:
            version = self.reload_model(model_choice, expected_version)
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            return error_response(
                request_id,
                self.model_version,
                "model_reload_failed",
                str(error),
            )
        return {
            "request_id": request_id,
            "model_version": version,
            "status": "success",
            "message": f"Loaded {model_choice} model.",
            "predictions": [],
            "results": [],
            "errors": [],
        }

    def _handle_feedback(self, request):
        request_id = request.get("request_id")
        if not isinstance(request_id, str) or not request_id.strip():
            return _feedback_error(
                None,
                self.model_version,
                "invalid_request_id",
                "Feedback requests require a non-empty request_id.",
            )
        if self.model_version is None:
            return _feedback_error(
                request_id,
                None,
                "model_unavailable",
                self.startup_error or "No compatible model is loaded.",
            )
        model_version = request.get("model_version")
        if (
            isinstance(model_version, bool)
            or not isinstance(model_version, int)
            or model_version < 1
        ):
            return _feedback_error(
                request_id,
                self.model_version,
                "invalid_model_version",
                "model_version must be a positive integer.",
            )
        if model_version != self.model_version:
            return _feedback_error(
                request_id,
                self.model_version,
                "model_version_mismatch",
                "Feedback model_version does not match the model that made the prediction.",
            )
        try:
            result = self.feedback_store.submit(
                token=request.get("token"),
                context=request.get("context", ""),
                predicted_label=request.get("predicted_label"),
                corrected_label=request.get("corrected_label"),
                confidence=request.get("confidence"),
                model_version=model_version,
                is_correct=request.get("is_correct"),
                corrected_token=request.get("corrected_token"),
                label_definition=request.get("label_definition"),
                source="rust_prediction_service",
                feedback_id=request.get("feedback_id"),
            )
        except FeedbackValidationError as error:
            return _feedback_error(
                request_id,
                self.model_version,
                "invalid_feedback",
                str(error),
            )
        except (FeedbackStorageError, OSError, TimeoutError) as error:
            return _feedback_error(
                request_id,
                self.model_version,
                "feedback_storage_failed",
                str(error),
            )

        record = result["record"]
        return {
            "request_id": request_id,
            "model_version": self.model_version,
            "status": "success",
            "feedback_id": record["feedback_id"],
            "feedback_status": record["feedback_status"],
            "duplicate": result["duplicate"],
            "conflict": result["conflict"],
            "training_eligible": record.get("training_eligible", False),
            "errors": [],
        }

    def handle_request(self, request):
        if not isinstance(request, dict):
            return error_response(
                None,
                self.model_version,
                "invalid_request",
                "Request must be a JSON object.",
            )
        if request.get("control") is not None:
            if request.get("control") == "reload_model":
                return self._handle_reload(request)
            return error_response(
                request.get("request_id")
                if isinstance(request.get("request_id"), str)
                else None,
                self.model_version,
                "unsupported_control",
                "Unsupported control request.",
            )
        if request.get("action") is not None:
            if request.get("action") == "submit_feedback":
                return self._handle_feedback(request)
            return _feedback_error(
                request.get("request_id")
                if isinstance(request.get("request_id"), str)
                else None,
                self.model_version,
                "unsupported_action",
                "Unsupported prediction service action.",
            )

        try:
            parsed = parse_prediction_request(request)
        except ProtocolError as error:
            return error_response(
                error.request_id,
                self.model_version,
                error.code,
                str(error),
            )

        if self.model is None or self.metadata is None:
            return error_response(
                parsed.request_id,
                None,
                "model_unavailable",
                self.startup_error or "No compatible model is loaded.",
            )
        if (
            parsed.model_version is not None
            and not _versions_match(parsed.model_version, self.model_version)
        ):
            return error_response(
                parsed.request_id,
                self.model_version,
                "model_version_mismatch",
                "Requested model version does not match the loaded model.",
            )

        predictions = []
        errors = []
        review_records = []
        for index, token in enumerate(parsed.tokens):
            if isinstance(token, TokenRequestError):
                errors.append(
                    {
                        "index": token.index,
                        "code": token.code,
                        "message": token.message,
                    }
                )
                predictions.append(
                    {
                        "token": (
                            token.token_info.get(
                                "original",
                                token.token_info.get(
                                    "text",
                                    token.token_info.get("token"),
                                ),
                            )
                            if isinstance(token.token_info, dict)
                            else token.token_info
                        ),
                        "token_info": token.token_info,
                        "position": (
                            token.token_info.get("position", index)
                            if isinstance(token.token_info, dict)
                            else index
                        ),
                        "status": "error",
                        "error": {"code": token.code, "message": token.message},
                    }
                )
                continue
            try:
                result, review_record = _classify_one(
                    self.model,
                    self.metadata,
                    token.text,
                    token.context,
                    self.effective_threshold,
                )
            except (
                ArithmeticError,
                AttributeError,
                IndexError,
                KeyError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as error:
                message = f"Unable to classify token: {error}"
                errors.append(
                    {
                        "index": index,
                        "code": "prediction_failed",
                        "message": message,
                    }
                )
                predictions.append(
                    {
                        "token": token.original,
                        "text": token.text,
                        "original": token.original,
                        "position": token.position,
                        "token_info": token.token_info,
                        "status": "error",
                        "error": {"code": "prediction_failed", "message": message},
                    }
                )
                continue
            result.update(
                {
                    "text": token.text,
                    "original": token.original,
                    "position": token.position,
                    "token_info": token.token_info,
                    "status": "success",
                }
            )
            predictions.append(result)
            if review_record is not None:
                review_records.append(review_record)

        if review_records:
            try:
                _append_review_records(self.review_log_path, review_records)
            except OSError as error:
                errors.append(
                    {
                        "code": "review_log_failed",
                        "message": str(error),
                    }
                )
        response = {
            "request_id": parsed.request_id,
            "model_version": self.model_version,
            "status": "partial_success" if errors else "success",
            "confidence_threshold": self.effective_threshold,
            "predictions": predictions,
            "results": predictions,
            "errors": errors,
        }
        return response

    def handle_line(self, line):
        try:
            request = parse_json_line(line)
        except ProtocolError as error:
            return error_response(
                error.request_id,
                self.model_version,
                error.code,
                str(error),
            )
        return self.handle_request(request)


def main():
    parser = argparse.ArgumentParser(description="Classify tokens with an OG model.")
    parser.add_argument(
        "--model",
        choices=("approved", "candidate"),
        default="approved",
        help="Select the approved model or an unevaluated candidate.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        help="Override the confidence threshold stored in model metadata.",
    )
    parser.add_argument(
        "--review-log",
        type=Path,
        default=REVIEW_LOG_FILE,
        help="JSONL path for predictions below the confidence threshold.",
    )
    args = parser.parse_args()

    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="strict")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="strict")

    service = PredictionService(
        model_choice=args.model,
        confidence_threshold=args.threshold,
        review_log_path=args.review_log,
    )
    if service.startup_error:
        print(
            f"Prediction model unavailable: {service.startup_error}",
            file=sys.stderr,
        )

    for line in sys.stdin:
        response = service.handle_line(line)
        try:
            serialized = serialize_response(response)
        except (TypeError, ValueError) as error:
            print(f"Unable to serialize prediction response: {error}", file=sys.stderr)
            serialized = serialize_response(
                error_response(
                    response.get("request_id")
                    if isinstance(response.get("request_id"), str)
                    else None,
                    response.get("model_version")
                    if isinstance(response.get("model_version"), int)
                    else None,
                    "serialization_error",
                    "Unable to serialize prediction response.",
                )
            )
        try:
            sys.stdout.write(serialized)
            sys.stdout.write("\n")
            sys.stdout.flush()
        except OSError as error:
            print(f"Unable to write prediction response: {error}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
