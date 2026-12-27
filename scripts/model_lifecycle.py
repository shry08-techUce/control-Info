from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .atomic_io import atomic_write_bytes, atomic_write_json, exclusive_file_lock
    from .dataset_manager import DatasetManager, DatasetVersionError, _sha256_file
    from .dataset_validation import validate_dataset
    from .evaluate_model import (
        DEFAULT_ACCEPTANCE_CRITERIA,
        load_criteria,
        run_evaluation,
    )
    from .predict_model import _metadata_and_paths, load_model
    from .train_model import ALGORITHMS, train_model
else:
    from atomic_io import atomic_write_bytes, atomic_write_json, exclusive_file_lock
    from dataset_manager import DatasetManager, DatasetVersionError, _sha256_file
    from dataset_validation import validate_dataset
    from evaluate_model import DEFAULT_ACCEPTANCE_CRITERIA, load_criteria, run_evaluation
    from predict_model import _metadata_and_paths, load_model
    from train_model import ALGORITHMS, train_model


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
VERSIONS_DIR = MODEL_DIR / "versions"
REPORT_DIR = ROOT / "reports"
APPROVED_METADATA = MODEL_DIR / "model_metadata.json"
CANDIDATE_METADATA = MODEL_DIR / "candidate_model_metadata.json"
DEPLOYMENT_HISTORY = REPORT_DIR / "deployment_history.json"
RETRAINING_REPORT = REPORT_DIR / "retraining_report.json"
VERSION_NAME_WIDTH = 3


class ModelLifecycleError(RuntimeError):
    pass


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ModelLifecycleError(f"Unable to read JSON file {path}: {error}") from error
    if not isinstance(value, dict):
        raise ModelLifecycleError(f"Expected a JSON object in {path}.")
    return value


def _write_report(report, path=RETRAINING_REPORT):
    atomic_write_json(path, report)
    return report


def _version_directories(model_dir: Path = MODEL_DIR):
    versions_dir = Path(model_dir) / "versions"
    if not versions_dir.exists():
        return []
    result = []
    for path in versions_dir.iterdir():
        if path.is_dir() and path.name.startswith("v") and path.name[1:].isdigit():
            result.append(path)
    return sorted(result, key=lambda path: int(path.name[1:]))


def _model_version(metadata):
    version = metadata.get("model_version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ModelLifecycleError("Model metadata has an invalid model_version.")
    return version


def _next_model_version(model_dir: Path = MODEL_DIR):
    model_dir = Path(model_dir)
    versions = []
    for path in [
        model_dir / "model_metadata.json",
        model_dir / "candidate_model_metadata.json",
    ]:
        if path.is_file():
            try:
                versions.append(_model_version(_read_json(path)))
            except ModelLifecycleError:
                raise
    for directory in _version_directories(model_dir):
        for name in ("candidate_metadata.json", "approved_metadata.json"):
            path = directory / name
            if path.is_file():
                versions.append(_model_version(_read_json(path)))
    return max(versions, default=0) + 1


def _trained_dataset_version(metadata):
    version = metadata.get("dataset_version")
    if isinstance(version, str) and version.startswith("v") and version[1:].isdigit():
        return version
    return "v000"


def _feedback_since(version: str, latest_version: str, dataset_versions_dir):
    start_number = int(version[1:])
    latest_number = int(latest_version[1:])
    feedback = {}
    changed_examples = 0
    dataset_versions_dir = Path(dataset_versions_dir)
    directories = sorted(
        (
            path
            for path in dataset_versions_dir.iterdir()
            if path.is_dir() and path.name.startswith("v") and path.name[1:].isdigit()
        ),
        key=lambda path: int(path.name[1:]),
    ) if dataset_versions_dir.exists() else []
    for directory in directories:
        number = int(directory.name[1:])
        if number <= start_number or number > latest_number:
            continue
        try:
            metadata = _read_json(directory / "metadata.json")
        except ModelLifecycleError:
            raise
        changes = {}
        for key in ("added_examples", "removed_examples", "modified_examples"):
            value = metadata.get(key, [])
            if not isinstance(value, list) or any(
                not isinstance(example, dict) for example in value
            ):
                raise ModelLifecycleError(
                    f"Dataset version {directory.name} has invalid {key} metadata."
                )
            changes[key] = value
        for example in changes["added_examples"]:
            feedback_id = example.get("feedback_id")
            if isinstance(feedback_id, str) and feedback_id:
                feedback[feedback_id] = example
        changed_examples += sum(
            len(changes[key])
            for key in ("added_examples", "removed_examples", "modified_examples")
        )
    return list(feedback.values()), changed_examples


def _atomic_copy(source: Path, target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            with Path(source).open("rb") as original:
                shutil.copyfileobj(original, temporary)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, target)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _candidate_location(version: int, model_dir: Path = MODEL_DIR):
    directory = Path(model_dir) / "versions" / f"v{version:0{VERSION_NAME_WIDTH}d}"
    return directory, directory / "candidate_model.joblib", directory / "candidate_metadata.json"


def _load_deployment_history():
    if not DEPLOYMENT_HISTORY.exists():
        return []
    try:
        history = json.loads(DEPLOYMENT_HISTORY.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ModelLifecycleError(
            f"Deployment history is corrupted: {error}"
        ) from error
    if not isinstance(history, list) or any(not isinstance(item, dict) for item in history):
        raise ModelLifecycleError("Deployment history must be a JSON array of events.")
    return history


def _record_deployment_event_locked(event):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    history = _load_deployment_history()
    history.append(event)
    atomic_write_json(DEPLOYMENT_HISTORY, history)


def _training_trigger(
    latest,
    *,
    model_dir: Path = MODEL_DIR,
    dataset_versions_dir,
    minimum_approved_examples: int,
    minimum_per_label: int,
    force: bool,
):
    base_metadata = {}
    model_dir = Path(model_dir)
    candidate_metadata_path = model_dir / "candidate_model_metadata.json"
    approved_metadata_path = model_dir / "model_metadata.json"
    if candidate_metadata_path.is_file():
        base_metadata = _read_json(candidate_metadata_path)
    elif approved_metadata_path.is_file():
        base_metadata = _read_json(approved_metadata_path)
    base_version = _trained_dataset_version(base_metadata)
    examples, changed_examples = _feedback_since(
        base_version,
        latest["metadata"]["dataset_version"],
        dataset_versions_dir,
    )
    actual_dataset_hash = _sha256_file(latest["dataset_path"])
    prior_hash = base_metadata.get("dataset_version_sha256")
    if base_metadata.get("dataset_version") == latest["metadata"]["dataset_version"]:
        unchanged = True
    elif prior_hash == actual_dataset_hash:
        unchanged = True
    else:
        unchanged = not examples and changed_examples == 0

    counts = {}
    for example in examples:
        label = example.get("label")
        if isinstance(label, str):
            counts[label] = counts.get(label, 0) + 1
    failures = []
    if unchanged:
        failures.append("dataset_unchanged")
    if not force and len(examples) < minimum_approved_examples:
        failures.append("insufficient_approved_examples")
    if not force and minimum_per_label:
        insufficient = {
            label: count
            for label, count in counts.items()
            if count < minimum_per_label
        }
        if insufficient:
            failures.append("insufficient_examples_per_label")
    if not examples and changed_examples == 0:
        failures.append("no_meaningful_dataset_changes")
    return {
        "triggered": not failures,
        "force": force,
        "base_dataset_version": base_version,
        "dataset_version": latest["metadata"]["dataset_version"],
        "approved_examples_since_training": len(examples),
        "examples_per_label": dict(sorted(counts.items())),
        "changed_example_count": changed_examples,
        "dataset_sha256": actual_dataset_hash,
        "minimum_approved_examples": minimum_approved_examples,
        "minimum_per_label": minimum_per_label,
        "failures": sorted(set(failures)),
    }


def retrain_candidate(
    *,
    minimum_approved_examples=5,
    minimum_per_label=0,
    force=False,
    algorithm="logistic_regression",
    criteria_path=None,
    dataset_manager=None,
    model_dir: Path = MODEL_DIR,
    report_path: Path | None = None,
):
    dataset_manager = dataset_manager or DatasetManager()
    model_dir = Path(model_dir).resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(report_path) if report_path else model_dir.parent / "reports" / "retraining_report.json"
    report = {
        "report_schema_version": 1,
        "started_at": _utc_now(),
        "status": "not_started",
        "candidate": None,
        "training_trigger": None,
        "dataset_validation": None,
        "evaluation": None,
        "deployment_action": "none",
        "errors": [],
    }
    try:
        if isinstance(minimum_approved_examples, bool) or minimum_approved_examples < 1:
            raise ModelLifecycleError("minimum_approved_examples must be positive.")
        if isinstance(minimum_per_label, bool) or minimum_per_label < 0:
            raise ModelLifecycleError("minimum_per_label cannot be negative.")
        if algorithm not in ALGORITHMS:
            raise ModelLifecycleError(f"Unsupported algorithm: {algorithm}")
        update = dataset_manager.create_next_version()
        latest = dataset_manager.latest_version()
        if latest is None:
            raise ModelLifecycleError("No versioned training dataset is available.")
        trigger = _training_trigger(
            latest,
            model_dir=model_dir,
            dataset_versions_dir=dataset_manager.versions_dir,
            minimum_approved_examples=minimum_approved_examples,
            minimum_per_label=minimum_per_label,
            force=force,
        )
        report["training_trigger"] = trigger
        report["dataset_update"] = update
        if not trigger["triggered"]:
            report["status"] = (
                "dataset_unchanged"
                if "dataset_unchanged" in trigger["failures"]
                else "insufficient_new_examples"
            )
            report["finished_at"] = _utc_now()
            return _write_report(report, report_path)

        validation = validate_dataset(
            latest["dataset_path"],
            dataset_manager.label_path,
            training_only=True,
        )
        report["dataset_validation"] = {
            "passed": validation.is_valid,
            "training_examples": len(validation.rows),
            "class_distribution": validation.class_counts,
            "warnings": validation.warnings,
            "errors": validation.errors,
        }
        if not validation.is_valid:
            report["status"] = "dataset_validation_failed"
            report["errors"] = validation.errors
            report["finished_at"] = _utc_now()
            return _write_report(report, report_path)

        version = _next_model_version(model_dir)
        version_dir, model_path, metadata_path = _candidate_location(version, model_dir)
        if version_dir.exists():
            raise ModelLifecycleError(
                f"Model version directory already exists: {version_dir}"
            )
        version_dir.mkdir(parents=True)
        try:
            metadata = train_model(
                dataset_path=latest["dataset_path"],
                label_path=dataset_manager.label_path,
                model_path=model_path,
                metadata_path=metadata_path,
                algorithm=algorithm,
                model_version=version,
                dataset_version=latest["metadata"]["dataset_version"],
            )
        except (OSError, RuntimeError, TypeError, ValueError):
            shutil.rmtree(version_dir)
            raise

        candidate_metadata_alias = model_dir / "candidate_model_metadata.json"
        atomic_write_json(candidate_metadata_alias, metadata)
        criteria = load_criteria(criteria_path) if criteria_path else dict(
            DEFAULT_ACCEPTANCE_CRITERIA
        )
        evaluation = run_evaluation(
            dataset_path=latest["dataset_path"],
            label_path=dataset_manager.label_path,
            candidate_metadata_path=metadata_path,
            approved_metadata_path=model_dir / "model_metadata.json",
            unknown_dataset_path=dataset_manager.dataset_dir / "unknown_evaluation.csv",
            reports_dir=dataset_manager.report_dir,
            criteria=criteria,
        )
        metadata = _read_json(metadata_path)
        metadata["evaluation"] = {
            "status": evaluation["acceptance"]["status"],
            "comparison_status": evaluation["comparison"]["status"],
            "summary_file": str(
                dataset_manager.report_dir / "evaluation_summary.json"
            ),
            "metrics": evaluation["evaluation"]["candidate"]["metrics"],
            "failed_gates": evaluation["acceptance"]["failed_gates"],
        }
        metadata["deployment_status"] = "not_deployed"
        atomic_write_json(metadata_path, metadata)
        atomic_write_json(candidate_metadata_alias, metadata)
        report["candidate"] = {
            "model_version": version,
            "algorithm": algorithm,
            "artifact": str(model_path),
            "metadata": str(metadata_path),
            "artifact_sha256": metadata["artifact_sha256"],
            "trained_labels": metadata["trained_labels"],
            "labels_without_examples": metadata["labels_without_examples"],
            "dataset_version": latest["metadata"]["dataset_version"],
        }
        report["evaluation"] = {
            "status": evaluation["acceptance"]["status"],
            "failed_gates": evaluation["acceptance"]["failed_gates"],
            "comparison_status": evaluation["comparison"]["status"],
            "summary": str(dataset_manager.report_dir / "evaluation_summary.json"),
            "model_comparison": str(dataset_manager.report_dir / "model_comparison.json"),
            "metrics": evaluation["evaluation"]["candidate"]["metrics"],
        }
        report["status"] = "evaluated"
        report["finished_at"] = _utc_now()
        return _write_report(report, report_path)
    except (
        DatasetVersionError,
        ModelLifecycleError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        report["status"] = "failed"
        report["errors"] = [str(error)]
        report["finished_at"] = _utc_now()
        return _write_report(report, report_path)


def _validated_evaluation(candidate_metadata, evaluation_path):
    summary = _read_json(evaluation_path)
    acceptance = summary.get("acceptance")
    comparison = summary.get("comparison")
    models = summary.get("models")
    candidate = models.get("candidate") if isinstance(models, dict) else None
    dataset = summary.get("dataset")
    dataset_hash = dataset.get("sha256") if isinstance(dataset, dict) else None
    if not isinstance(acceptance, dict) or acceptance.get("status") != "eligible_for_manual_review":
        raise ModelLifecycleError(
            "Candidate has not passed every configured evaluation acceptance gate."
        )
    if acceptance.get("automatic_deployment") is not False:
        raise ModelLifecycleError("Evaluation report has an invalid deployment policy.")
    if acceptance.get("failed_gates"):
        raise ModelLifecycleError("Evaluation report contains failed acceptance gates.")
    if not isinstance(comparison, dict) or comparison.get("status") != "evaluated":
        raise ModelLifecycleError(
            "Candidate was not compared with the approved model on the same test set."
        )
    independence = (
        candidate.get("data_independence")
        if isinstance(candidate, dict)
        else None
    )
    if (
        not isinstance(candidate, dict)
        or candidate.get("status") != "loaded"
        or isinstance(candidate.get("model_version"), bool)
        or candidate.get("model_version") != candidate_metadata.get("model_version")
        or candidate.get("artifact_sha256") != candidate_metadata.get("artifact_sha256")
        or candidate.get("integrity_status") != "sha256_verified"
        or not isinstance(independence, dict)
        or independence.get("status") != "verified"
        or dataset_hash != candidate_metadata.get("dataset_version_sha256")
    ):
        raise ModelLifecycleError(
            "Evaluation report does not verify this candidate artifact and dataset."
        )
    evaluation = summary.get("evaluation")
    candidate_evaluation = (
        evaluation.get("candidate") if isinstance(evaluation, dict) else None
    )
    metrics = (
        candidate_evaluation.get("metrics")
        if isinstance(candidate_evaluation, dict)
        else None
    )
    if (
        not isinstance(candidate_evaluation, dict)
        or candidate_evaluation.get("status") != "evaluated"
        or not isinstance(metrics, dict)
        or isinstance(metrics.get("accuracy"), bool)
        or not isinstance(metrics.get("accuracy"), (int, float))
        or not math.isfinite(metrics["accuracy"])
        or not 0.0 <= metrics["accuracy"] <= 1.0
    ):
        raise ModelLifecycleError("Candidate has no completed measured evaluation.")
    return summary


def _verify_candidate(candidate_metadata_path: Path):
    candidate, metadata = load_model("candidate", candidate_metadata_path)
    _, artifact_path = _metadata_and_paths("candidate", candidate_metadata_path)
    if _sha256_file(artifact_path) != metadata.get("artifact_sha256"):
        raise ModelLifecycleError("Candidate artifact checksum verification failed.")
    return candidate, metadata, artifact_path


def deploy_candidate(
    candidate_metadata_path: Path,
    evaluation_path: Path,
    *,
    reviewer: str,
    reason: str,
):
    candidate_metadata_path = Path(candidate_metadata_path).resolve()
    evaluation_path = Path(evaluation_path).resolve()
    if not reviewer.strip() or not reason.strip():
        raise ModelLifecycleError("Deployment requires reviewer and reason.")
    with exclusive_file_lock(MODEL_DIR / ".deployment.lock"):
        event = {
            "event_id": f"deploy-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}",
            "event": "deploy",
            "started_at": _utc_now(),
            "reviewer": reviewer,
            "reason": reason,
            "status": "failed",
        }
        approved_artifact = None
        approved_metadata_path = None
        active_reference_updated = False
        try:
            try:
                candidate_metadata_path.relative_to(VERSIONS_DIR.resolve())
            except ValueError as error:
                raise ModelLifecycleError(
                    "Candidate metadata must be stored under models/versions/."
                ) from error
            candidate_model, metadata, candidate_artifact = _verify_candidate(
                candidate_metadata_path
            )
            if candidate_model is None:
                raise ModelLifecycleError("Candidate model unexpectedly failed to load.")
            evaluation = _validated_evaluation(metadata, evaluation_path)
            version = _model_version(metadata)
            version_dir = VERSIONS_DIR / f"v{version:0{VERSION_NAME_WIDTH}d}"
            if not candidate_artifact.resolve().is_relative_to(MODEL_DIR.resolve()):
                raise ModelLifecycleError("Candidate artifact is outside models/.")
            approved_artifact = version_dir / "approved_model.joblib"
            approved_metadata_path = version_dir / "approved_metadata.json"
            if approved_metadata_path.exists():
                raise ModelLifecycleError(
                    f"Model version {version} has already been deployed."
                )

            active_metadata = _read_json(APPROVED_METADATA) if APPROVED_METADATA.is_file() else None
            if APPROVED_METADATA.is_file():
                load_model("approved")
                _, active_artifact = _metadata_and_paths("approved", APPROVED_METADATA)
                active_snapshot = dict(active_metadata)
                active_snapshot["artifact_sha256"] = _sha256_file(active_artifact)
                active_snapshot["release_channel"] = "approved"
                active_snapshot["approved"] = True
                previous_metadata_path = version_dir / "previous_model_metadata.json"
                if previous_metadata_path.exists():
                    if previous_metadata_path.read_bytes() != (
                        json.dumps(
                            active_snapshot,
                            indent=2,
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                        + "\n"
                    ).encode("utf-8"):
                        raise ModelLifecycleError(
                            "Refusing to replace an existing previous-model snapshot."
                        )
                else:
                    atomic_write_json(previous_metadata_path, active_snapshot)
                event["previous_model_version"] = active_metadata.get("model_version")
                event["previous_metadata_backup"] = str(
                    previous_metadata_path.relative_to(ROOT).as_posix()
                )
                event["previous_model_file"] = active_metadata.get("model_file")

            version_dir.mkdir(parents=True, exist_ok=True)
            _atomic_copy(candidate_artifact, approved_artifact)
            candidate_hash = _sha256_file(candidate_artifact)
            if _sha256_file(approved_artifact) != candidate_hash:
                raise ModelLifecycleError("Copied candidate artifact failed checksum verification.")

            approved_metadata = dict(metadata)
            approved_metadata.update(
                {
                    "model_file": approved_artifact.relative_to(ROOT).as_posix(),
                    "artifact_sha256": candidate_hash,
                    "release_channel": "approved",
                    "approved": True,
                    "deployment_status": "active",
                    "deployed_at": _utc_now(),
                    "approved_by": reviewer,
                    "deployment_reason": reason,
                }
            )
            atomic_write_json(approved_metadata_path, approved_metadata)
            load_model("approved", approved_metadata_path)

            active_metadata_bytes = APPROVED_METADATA.read_bytes() if APPROVED_METADATA.exists() else None
            try:
                atomic_write_json(APPROVED_METADATA, approved_metadata)
                load_model("approved")
                active_reference_updated = True
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                if active_metadata_bytes is not None:
                    atomic_write_bytes(APPROVED_METADATA, active_metadata_bytes)
                elif APPROVED_METADATA.exists():
                    APPROVED_METADATA.unlink()
                raise ModelLifecycleError(
                    f"Active model reference failed verification and was restored: {error}"
                ) from error

            event.update(
                {
                    "status": "deployed",
                    "completed_at": _utc_now(),
                    "model_version": version,
                    "artifact_sha256": candidate_hash,
                    "evaluation_summary": str(evaluation_path),
                    "metrics": evaluation["evaluation"]["candidate"]["metrics"],
                }
            )
        except (
            FileNotFoundError,
            ModelLifecycleError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            cleanup_errors = []
            if not active_reference_updated:
                for staged_path in (approved_metadata_path, approved_artifact):
                    if staged_path is not None and staged_path.is_file():
                        try:
                            staged_path.unlink()
                        except OSError as cleanup_error:
                            cleanup_errors.append(
                                f"{staged_path}: {cleanup_error}"
                            )
            event["error"] = str(error)
            if cleanup_errors:
                event["cleanup_errors"] = cleanup_errors
            event["completed_at"] = _utc_now()
            _record_deployment_event_locked(event)
            raise
        _record_deployment_event_locked(event)
        return event


def _find_approved_metadata(version: int):
    direct = VERSIONS_DIR / f"v{version:0{VERSION_NAME_WIDTH}d}" / "approved_metadata.json"
    if direct.is_file():
        return direct
    for directory in reversed(_version_directories()):
        snapshot = directory / "previous_model_metadata.json"
        if snapshot.is_file():
            metadata = _read_json(snapshot)
            if metadata.get("model_version") == version:
                return snapshot
    raise ModelLifecycleError(f"No retained approved model metadata for version {version}.")


def rollback_model(
    *,
    version: int | None = None,
    reviewer: str,
    reason: str,
):
    if not reviewer.strip() or not reason.strip():
        raise ModelLifecycleError("Model rollback requires reviewer and reason.")
    with exclusive_file_lock(MODEL_DIR / ".deployment.lock"):
        event = {
            "event_id": f"rollback-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}",
            "event": "rollback",
            "started_at": _utc_now(),
            "reviewer": reviewer,
            "reason": reason,
            "status": "failed",
        }
        try:
            current_metadata = _read_json(APPROVED_METADATA)
            current_version = _model_version(current_metadata)
            history = _load_deployment_history()
            if version is None:
                previous = next(
                    (
                        item
                        for item in reversed(history)
                        if item.get("status") == "deployed"
                        and item.get("model_version") != current_version
                    ),
                    None,
                )
                if previous is None:
                    raise ModelLifecycleError(
                        "No prior deployed model is available for rollback."
                    )
                version = previous.get("model_version")
            if isinstance(version, bool) or not isinstance(version, int) or version < 1:
                raise ModelLifecycleError("Rollback version must be a positive integer.")
            target_path = _find_approved_metadata(version)
            target_metadata = _read_json(target_path)
            _, target_artifact = _metadata_and_paths("approved", target_path)
            if _sha256_file(target_artifact) != target_metadata.get("artifact_sha256"):
                raise ModelLifecycleError("Rollback artifact checksum verification failed.")
            load_model("approved", target_path)

            previous_bytes = APPROVED_METADATA.read_bytes()
            active_metadata = dict(target_metadata)
            active_metadata.update(
                {
                    "release_channel": "approved",
                    "approved": True,
                    "deployment_status": "active",
                    "rolled_back_at": _utc_now(),
                    "rollback_reviewer": reviewer,
                    "rollback_reason": reason,
                    "rollback_from_version": current_version,
                }
            )
            try:
                atomic_write_json(APPROVED_METADATA, active_metadata)
                load_model("approved")
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                atomic_write_bytes(APPROVED_METADATA, previous_bytes)
                raise ModelLifecycleError(
                    f"Rollback failed verification; previous active reference restored: {error}"
                ) from error
            event.update(
                {
                    "status": "rolled_back",
                    "completed_at": _utc_now(),
                    "from_model_version": current_version,
                    "model_version": version,
                    "artifact_sha256": active_metadata.get("artifact_sha256"),
                    "metadata_source": str(target_path.relative_to(ROOT).as_posix()),
                }
            )
        except (
            FileNotFoundError,
            ModelLifecycleError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            event["error"] = str(error)
            event["completed_at"] = _utc_now()
            _record_deployment_event_locked(event)
            raise
        _record_deployment_event_locked(event)
        return event


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train, evaluate, promote, and roll back OG model versions."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    retrain = commands.add_parser("retrain")
    retrain.add_argument("--algorithm", choices=ALGORITHMS, default="logistic_regression")
    retrain.add_argument(
        "--minimum-approved-examples",
        type=int,
        default=int(os.environ.get("OG_RETRAIN_MIN_APPROVED_EXAMPLES", "5")),
    )
    retrain.add_argument(
        "--minimum-per-label",
        type=int,
        default=int(os.environ.get("OG_RETRAIN_MIN_PER_LABEL", "0")),
    )
    retrain.add_argument("--force", action="store_true")
    retrain.add_argument("--criteria", type=Path)

    deploy = commands.add_parser("deploy")
    deploy.add_argument("--version", type=int, required=True)
    deploy.add_argument("--reviewer", required=True)
    deploy.add_argument("--reason", required=True)
    deploy.add_argument(
        "--evaluation",
        type=Path,
        default=REPORT_DIR / "evaluation_summary.json",
    )

    rollback = commands.add_parser("rollback")
    rollback.add_argument("--version", type=int)
    rollback.add_argument("--reviewer", required=True)
    rollback.add_argument("--reason", required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "retrain":
            report = retrain_candidate(
                minimum_approved_examples=args.minimum_approved_examples,
                minimum_per_label=args.minimum_per_label,
                force=args.force,
                algorithm=args.algorithm,
                criteria_path=args.criteria,
            )
        elif args.command == "deploy":
            candidate_metadata = (
                VERSIONS_DIR
                / f"v{args.version:0{VERSION_NAME_WIDTH}d}"
                / "candidate_metadata.json"
            )
            report = deploy_candidate(
                candidate_metadata,
                args.evaluation,
                reviewer=args.reviewer,
                reason=args.reason,
            )
        else:
            report = rollback_model(
                version=args.version,
                reviewer=args.reviewer,
                reason=args.reason,
            )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except (DatasetVersionError, ModelLifecycleError, OSError, TimeoutError, ValueError) as error:
        print(f"Model lifecycle operation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
