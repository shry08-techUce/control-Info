from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .atomic_io import (
        append_jsonl,
        atomic_write_bytes,
        atomic_write_json,
        exclusive_file_lock,
    )
    from .dataset_validation import example_fingerprint
    from .label_taxonomy import CORE_SUPPORTED_LABELS, UNKNOWN_LABEL
else:
    from atomic_io import append_jsonl, atomic_write_bytes, atomic_write_json, exclusive_file_lock
    from dataset_validation import example_fingerprint
    from label_taxonomy import CORE_SUPPORTED_LABELS, UNKNOWN_LABEL


ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
DEFAULT_FEEDBACK_DIR = DATASET_DIR / "feedback"
LABEL_FILE = DATASET_DIR / "labels.csv"
REPORT_DIR = ROOT / "reports"
LABEL_NAME_PATTERN = re.compile(r"^[A-Z][A-Za-z0-9]{0,63}$")
FEEDBACK_STATUSES = {"pending", "approved", "rejected", "unsupported_label"}
STATUS_FILES = {
    "pending": "pending_feedback.jsonl",
    "approved": "approved_feedback.jsonl",
    "rejected": "rejected_feedback.jsonl",
    "unsupported_label": "pending_feedback.jsonl",
}
LABEL_REGISTRY_COLUMNS = ("label_id", "label_name", "description", "status")


class FeedbackValidationError(ValueError):
    pass


class FeedbackStorageError(RuntimeError):
    pass


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _reject_json_constant(value: str):
    raise ValueError(f"non-standard JSON constant {value}")


def _text_field(value, field, *, required=True, max_length=10000):
    if value is None and not required:
        return None
    if not isinstance(value, str):
        raise FeedbackValidationError(f"{field} must be a string.")
    if required and not value.strip():
        raise FeedbackValidationError(f"{field} cannot be empty.")
    if len(value) > max_length:
        raise FeedbackValidationError(f"{field} exceeds {max_length} characters.")
    if any(ord(character) < 32 and character not in "\t\r\n" for character in value):
        raise FeedbackValidationError(f"{field} contains a control character.")
    return value


def _read_registry(path: Path) -> tuple[list[dict[str, str]], set[str]]:
    path = Path(path)
    if not path.is_file():
        raise FeedbackStorageError(f"Label registry not found: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames or not set(LABEL_REGISTRY_COLUMNS).issubset(
                reader.fieldnames
            ):
                raise FeedbackStorageError(
                    f"Label registry is missing required columns: {path}"
                )
            rows = list(reader)
    except OSError as error:
        raise FeedbackStorageError(f"Unable to read label registry {path}: {error}") from error

    active = set()
    ids = set()
    names = set()
    for line, row in enumerate(rows, start=2):
        label_id = (row.get("label_id") or "").strip()
        name = (row.get("label_name") or "").strip()
        status = (row.get("status") or "").strip().casefold()
        if not label_id or not name or not status:
            raise FeedbackStorageError(
                f"Label registry row {line} is missing an id, name, or status."
            )
        if label_id in ids or name.casefold() in names:
            raise FeedbackStorageError(
                f"Label registry row {line} duplicates an id or label name."
            )
        ids.add(label_id)
        names.add(name.casefold())
        if status == "active":
            active.add(name)

    missing_core = set(CORE_SUPPORTED_LABELS) - active
    if missing_core:
        raise FeedbackStorageError(
            f"Label registry is missing core labels: {sorted(missing_core)}"
        )
    return rows, active


class FeedbackStore:
    """Append-only feedback event store with materialized status histories."""

    def __init__(
        self,
        feedback_dir: Path | None = None,
        *,
        label_path: Path = LABEL_FILE,
        training_dataset_path: Path = DATASET_DIR / "og_token_dataset.csv",
        lock_timeout: float = 10.0,
    ):
        configured_dir = os.environ.get("OG_FEEDBACK_DIR")
        self.feedback_dir = Path(
            feedback_dir or configured_dir or DEFAULT_FEEDBACK_DIR
        ).resolve()
        self.label_path = Path(label_path).resolve()
        self.training_dataset_path = Path(training_dataset_path).resolve()
        self.lock_timeout = lock_timeout
        self.pending_path = self.feedback_dir / "pending_feedback.jsonl"
        self.approved_path = self.feedback_dir / "approved_feedback.jsonl"
        self.rejected_path = self.feedback_dir / "rejected_feedback.jsonl"
        self.label_proposals_path = self.feedback_dir / "label_proposals.jsonl"
        self.review_events_path = self.feedback_dir / "review_events.jsonl"
        self.lock_path = self.feedback_dir / ".feedback.lock"

    def _read_jsonl(self, path: Path, *, strict: bool):
        records = []
        corruptions = []
        if not path.exists():
            return records, corruptions
        try:
            with path.open("r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    if not line.strip():
                        continue
                    try:
                        value = json.loads(line, parse_constant=_reject_json_constant)
                        if not isinstance(value, dict):
                            raise ValueError("record must be a JSON object")
                        records.append(value)
                    except (json.JSONDecodeError, ValueError) as error:
                        corruptions.append(
                            {
                                "file": path.name,
                                "line": line_number,
                                "error": str(error),
                            }
                        )
        except OSError as error:
            raise FeedbackStorageError(f"Unable to read {path}: {error}") from error
        if strict and corruptions:
            first = corruptions[0]
            raise FeedbackStorageError(
                f"Corrupted feedback record in {first['file']} line "
                f"{first['line']}: {first['error']}"
            )
        return records, corruptions

    def _latest_records(self, *, strict=True):
        latest = {}
        corruptions = []
        for name in (
            "pending_feedback.jsonl",
            "approved_feedback.jsonl",
            "rejected_feedback.jsonl",
        ):
            records, errors = self._read_jsonl(self.feedback_dir / name, strict=strict)
            corruptions.extend(errors)
            for record in records:
                feedback_id = record.get("feedback_id")
                revision = record.get("revision")
                if (
                    not isinstance(feedback_id, str)
                    or not feedback_id
                    or isinstance(revision, bool)
                    or not isinstance(revision, int)
                    or revision < 1
                    or record.get("feedback_status") not in FEEDBACK_STATUSES
                ):
                    error = {
                        "file": name,
                        "line": None,
                        "error": "record has an invalid id, revision, or status",
                    }
                    if strict:
                        raise FeedbackStorageError(
                            f"Corrupted feedback record in {name}: {error['error']}."
                        )
                    corruptions.append(error)
                    continue
                required_fields_valid = (
                    isinstance(record.get("token"), str)
                    and isinstance(record.get("context"), str)
                    and isinstance(record.get("predicted_label"), str)
                    and isinstance(record.get("corrected_label"), str)
                    and isinstance(record.get("model_version"), int)
                    and not isinstance(record.get("model_version"), bool)
                    and record.get("model_version") > 0
                    and isinstance(record.get("is_correct"), bool)
                    and isinstance(record.get("confidence"), (int, float))
                    and not isinstance(record.get("confidence"), bool)
                    and math.isfinite(record.get("confidence"))
                    and 0.0 <= record.get("confidence") <= 1.0
                )
                if not required_fields_valid:
                    error = {
                        "file": name,
                        "line": None,
                        "error": "record is missing validated feedback fields",
                    }
                    if strict:
                        raise FeedbackStorageError(
                            f"Corrupted feedback record in {name}: {error['error']}."
                        )
                    corruptions.append(error)
                    continue
                previous = latest.get(feedback_id)
                if previous is None or revision > previous["revision"]:
                    latest[feedback_id] = record
                elif revision == previous["revision"] and record != previous:
                    error = {
                        "file": name,
                        "line": None,
                        "error": f"conflicting revision {revision} for {feedback_id}",
                    }
                    if strict:
                        raise FeedbackStorageError(
                            f"Conflicting feedback revision for {feedback_id}."
                        )
                    corruptions.append(error)
        return latest, corruptions

    def _latest_proposals(self, *, strict=True):
        records, corruptions = self._read_jsonl(
            self.label_proposals_path,
            strict=strict,
        )
        latest = {}
        for record in records:
            proposal_id = record.get("proposal_id")
            revision = record.get("revision")
            if (
                not isinstance(proposal_id, str)
                or not proposal_id
                or isinstance(revision, bool)
                or not isinstance(revision, int)
                or revision < 1
            ):
                if strict:
                    raise FeedbackStorageError("Corrupted label proposal record.")
                corruptions.append(
                    {
                        "file": self.label_proposals_path.name,
                        "line": None,
                        "error": "record has an invalid id or revision",
                    }
                )
                continue
            previous = latest.get(proposal_id)
            if previous is None or revision > previous["revision"]:
                latest[proposal_id] = record
        return latest, corruptions

    def _append_feedback_event(self, record: dict) -> None:
        filename = STATUS_FILES[record["feedback_status"]]
        append_jsonl(self.feedback_dir / filename, record)

    def _training_duplicate(self, token: str, context: str) -> bool:
        if not self.training_dataset_path.is_file():
            return False
        try:
            with self.training_dataset_path.open(
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as file:
                reader = csv.DictReader(file)
                if not reader.fieldnames or not {"token", "context"}.issubset(
                    reader.fieldnames
                ):
                    raise FeedbackStorageError(
                        f"Training dataset has no token/context columns: "
                        f"{self.training_dataset_path}"
                    )
                fingerprint = example_fingerprint(token, context)
                return any(
                    example_fingerprint(row.get("token") or "", row.get("context") or "")
                    == fingerprint
                    for row in reader
                )
        except OSError as error:
            raise FeedbackStorageError(
                f"Unable to inspect training dataset {self.training_dataset_path}: {error}"
            ) from error

    def submit(
        self,
        *,
        token: str,
        context: str,
        predicted_label: str,
        corrected_label: str | None,
        confidence: float,
        model_version: int,
        is_correct: bool,
        corrected_token: str | None = None,
        label_definition: str | None = None,
        source: str = "rust_prediction_service",
        feedback_id: str | None = None,
    ) -> dict:
        token = _text_field(token, "token", max_length=2048)
        context = _text_field(context, "context", required=False, max_length=20000) or ""
        predicted_label = _text_field(
            predicted_label,
            "predicted_label",
            max_length=64,
        )
        corrected_token = _text_field(
            corrected_token,
            "corrected_token",
            required=False,
            max_length=2048,
        )
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise FeedbackValidationError("confidence must be a number between 0 and 1.")
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise FeedbackValidationError("confidence must be between 0 and 1.")
        if isinstance(model_version, bool) or not isinstance(model_version, int) or model_version < 1:
            raise FeedbackValidationError("model_version must be a positive integer.")
        if not isinstance(is_correct, bool):
            raise FeedbackValidationError("is_correct must be a boolean.")
        if predicted_label != UNKNOWN_LABEL and predicted_label not in _read_registry(
            self.label_path
        )[1]:
            raise FeedbackValidationError(
                f"predicted_label is not present in the active label registry: "
                f"{predicted_label}"
            )
        if is_correct:
            if corrected_label is None:
                corrected_label = predicted_label
            if corrected_label != predicted_label:
                raise FeedbackValidationError(
                    "A correct prediction cannot have a different corrected_label."
                )
        elif corrected_label is None:
            raise FeedbackValidationError(
                "corrected_label is required when is_correct is false."
            )
        corrected_label = _text_field(
            corrected_label,
            "corrected_label",
            max_length=64,
        )
        label_definition = _text_field(
            label_definition,
            "label_definition",
            required=False,
            max_length=1000,
        )
        source = _text_field(source, "source", max_length=128)
        registered_labels = _read_registry(self.label_path)[1]
        unsupported_label = (
            corrected_label != UNKNOWN_LABEL and corrected_label not in registered_labels
        )
        identifier = feedback_id or f"fb-{uuid.uuid4().hex}"
        if not isinstance(identifier, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}",
            identifier,
        ):
            raise FeedbackValidationError("feedback_id has an invalid format.")

        with exclusive_file_lock(self.lock_path, self.lock_timeout):
            latest, _ = self._latest_records(strict=True)
            if identifier in latest:
                existing = latest[identifier]
                if (
                    existing.get("token") == token
                    and existing.get("context") == context
                    and existing.get("predicted_label") == predicted_label
                    and existing.get("corrected_label") == corrected_label
                    and existing.get("model_version") == model_version
                    and existing.get("is_correct") == is_correct
                ):
                    return {
                        "record": existing,
                        "duplicate": True,
                        "conflict": bool(existing.get("conflict")),
                    }
                raise FeedbackValidationError(
                    f"feedback_id already exists with different content: {identifier}"
                )
            duplicate_key = (
                example_fingerprint(token, context),
                predicted_label,
                corrected_label,
                model_version,
                is_correct,
                corrected_token,
            )
            for current in latest.values():
                current_key = (
                    example_fingerprint(current["token"], current.get("context", "")),
                    current["predicted_label"],
                    current["corrected_label"],
                    current["model_version"],
                    current["is_correct"],
                    current.get("corrected_token"),
                )
                if current_key == duplicate_key:
                    return {
                        "record": current,
                        "duplicate": True,
                        "conflict": bool(current.get("conflict")),
                    }
            same_example = [
                record
                for record in latest.values()
                if example_fingerprint(record["token"], record.get("context", ""))
                == example_fingerprint(token, context)
                and record["feedback_status"] not in {"rejected"}
            ]
            conflicting_ids = [
                record["feedback_id"]
                for record in same_example
                if record.get("corrected_label") != corrected_label
                and record.get("corrected_label") != UNKNOWN_LABEL
                and corrected_label != UNKNOWN_LABEL
            ]

            record = {
                "feedback_id": identifier,
                "revision": 1,
                "token": token,
                "corrected_token": corrected_token,
                "context": context,
                "predicted_label": predicted_label,
                "corrected_label": corrected_label,
                "confidence": float(confidence),
                "model_version": model_version,
                "is_correct": is_correct,
                "feedback_status": (
                    "unsupported_label" if unsupported_label else "pending"
                ),
                "created_at": _timestamp(),
                "updated_at": _timestamp(),
                "source": source,
                "training_duplicate": self._training_duplicate(
                    corrected_token or token,
                    context,
                ),
                "training_eligible": False,
                "conflict": bool(conflicting_ids),
                "conflict_with": sorted(conflicting_ids),
                "conflict_resolved": False,
                "label_definition": label_definition,
                "review_history": [],
            }
            for existing_id in conflicting_ids:
                existing = latest[existing_id]
                revised = dict(existing)
                revised["revision"] += 1
                revised["updated_at"] = record["updated_at"]
                revised["conflict"] = True
                revised["conflict_resolved"] = False
                revised["conflict_with"] = sorted(
                    set(revised.get("conflict_with", [])) | {identifier}
                )
                if revised["feedback_status"] == "approved":
                    revised["feedback_status"] = "pending"
                    revised["review_history"] = list(
                        revised.get("review_history", [])
                    ) + [
                        {
                            "decision": "reopened_for_conflict",
                            "reviewer": "system",
                            "explanation": "A conflicting correction was submitted.",
                            "reviewed_at": _timestamp(),
                        }
                    ]
                self._append_feedback_event(revised)
            self._append_feedback_event(record)
            if unsupported_label:
                proposals, _ = self._latest_proposals(strict=True)
                if identifier not in proposals:
                    append_jsonl(
                        self.label_proposals_path,
                        {
                            "proposal_id": identifier,
                            "revision": 1,
                            "label_name": corrected_label,
                            "definition": label_definition,
                            "feedback_id": identifier,
                            "proposal_status": "pending",
                            "created_at": record["created_at"],
                            "review_history": [],
                        },
                    )
            return {
                "record": record,
                "duplicate": False,
                "conflict": bool(conflicting_ids),
            }

    def review_feedback(
        self,
        feedback_id: str,
        *,
        decision: str,
        reviewer: str,
        corrected_label: str | None = None,
        explanation: str | None = None,
    ) -> dict:
        feedback_id = _text_field(feedback_id, "feedback_id", max_length=128)
        reviewer = _text_field(reviewer, "reviewer", max_length=256)
        explanation = _text_field(
            explanation,
            "explanation",
            required=False,
            max_length=4000,
        )
        if decision not in {"approve", "reject"}:
            raise FeedbackValidationError("decision must be 'approve' or 'reject'.")
        if corrected_label is not None:
            corrected_label = _text_field(
                corrected_label,
                "corrected_label",
                max_length=64,
            )

        with exclusive_file_lock(self.lock_path, self.lock_timeout):
            latest, _ = self._latest_records(strict=True)
            record = latest.get(feedback_id)
            if record is None:
                raise FeedbackValidationError(f"Unknown feedback_id: {feedback_id}")
            registered_labels = _read_registry(self.label_path)[1]
            chosen_label = corrected_label or record.get("corrected_label")
            if decision == "approve":
                if chosen_label != UNKNOWN_LABEL and chosen_label not in registered_labels:
                    raise FeedbackValidationError(
                        f"Feedback corrected label is unsupported or unregistered: "
                        f"{chosen_label}"
                    )
                if record.get("conflict") and not explanation:
                    raise FeedbackValidationError(
                        "Resolving conflicting feedback requires an explanation."
                    )

            revised = dict(record)
            revised["revision"] += 1
            revised["corrected_label"] = chosen_label
            revised["feedback_status"] = (
                "approved" if decision == "approve" else "rejected"
            )
            revised["updated_at"] = _timestamp()
            revised["reviewer"] = reviewer
            revised["training_eligible"] = (
                decision == "approve"
                and chosen_label != UNKNOWN_LABEL
                and not record.get("training_duplicate", False)
            )
            revised["conflict_resolved"] = bool(
                decision == "approve" and record.get("conflict") and explanation
            )
            event = {
                "decision": decision,
                "reviewer": reviewer,
                "corrected_label": chosen_label,
                "explanation": explanation,
                "reviewed_at": revised["updated_at"],
            }
            revised["review_history"] = list(record.get("review_history", [])) + [
                event
            ]
            self._append_feedback_event(revised)
            append_jsonl(
                self.review_events_path,
                {"feedback_id": feedback_id, **event},
            )
            return revised

    def review_label_proposal(
        self,
        proposal_id: str,
        *,
        decision: str,
        reviewer: str,
        definition: str | None = None,
        explanation: str | None = None,
    ) -> dict:
        proposal_id = _text_field(proposal_id, "proposal_id", max_length=128)
        reviewer = _text_field(reviewer, "reviewer", max_length=256)
        if decision not in {"approve", "reject"}:
            raise FeedbackValidationError("decision must be 'approve' or 'reject'.")
        definition = _text_field(
            definition,
            "definition",
            required=decision == "approve",
            max_length=1000,
        )
        explanation = _text_field(
            explanation,
            "explanation",
            required=False,
            max_length=4000,
        )
        with exclusive_file_lock(self.lock_path, self.lock_timeout):
            latest, _ = self._latest_proposals(strict=True)
            proposal = latest.get(proposal_id)
            if proposal is None:
                raise FeedbackValidationError(f"Unknown label proposal: {proposal_id}")
            label_name = proposal["label_name"]
            if decision == "approve":
                if not LABEL_NAME_PATTERN.fullmatch(label_name):
                    raise FeedbackValidationError(
                        "Proposed label must be a PascalCase identifier of at most "
                        "64 ASCII letters or digits."
                    )
                if len(definition.strip()) < 8:
                    raise FeedbackValidationError(
                        "Approved label definitions must contain at least 8 characters."
                    )
                self._register_label(label_name, definition)

            revised = dict(proposal)
            revised["revision"] += 1
            revised["definition"] = definition or proposal.get("definition")
            revised["proposal_status"] = (
                "approved" if decision == "approve" else "rejected"
            )
            revised["review_history"] = list(proposal.get("review_history", [])) + [
                {
                    "decision": decision,
                    "reviewer": reviewer,
                    "explanation": explanation,
                    "reviewed_at": _timestamp(),
                }
            ]
            revised["updated_at"] = _timestamp()
            append_jsonl(self.label_proposals_path, revised)
            append_jsonl(
                self.review_events_path,
                {
                    "proposal_id": proposal_id,
                    "label_name": label_name,
                    "decision": decision,
                    "reviewer": reviewer,
                    "explanation": explanation,
                    "reviewed_at": revised["updated_at"],
                },
            )
            return revised

    def _register_label(self, label_name: str, definition: str) -> None:
        rows, active_labels = _read_registry(self.label_path)
        if label_name in active_labels:
            return
        if not LABEL_NAME_PATTERN.fullmatch(label_name):
            raise FeedbackValidationError("Proposed label name is invalid.")
        try:
            numeric_ids = [int(row["label_id"]) for row in rows]
        except (KeyError, TypeError, ValueError) as error:
            raise FeedbackStorageError(
                "Label registry contains a non-numeric label_id."
            ) from error
        new_id = max(numeric_ids, default=0) + 1
        output = io.StringIO(newline="")
        writer = csv.DictWriter(
            output,
            fieldnames=LABEL_REGISTRY_COLUMNS,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(
            {
                column: row.get(column, "")
                for column in LABEL_REGISTRY_COLUMNS
            }
            for row in rows
        )
        writer.writerow(
            {
                "label_id": new_id,
                "label_name": label_name,
                "description": definition,
                "status": "active",
            }
        )
        backup_dir = self.feedback_dir / "label_registry_backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        current_bytes = self.label_path.read_bytes()
        digest = hashlib.sha256(current_bytes).hexdigest()[:12]
        backup = backup_dir / f"labels-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{digest}.csv"
        if not backup.exists():
            atomic_write_bytes(backup, current_bytes)
        atomic_write_bytes(self.label_path, output.getvalue().encode("utf-8"))

    def summary(self) -> dict:
        with exclusive_file_lock(self.lock_path, self.lock_timeout):
            latest, corruptions = self._latest_records(strict=False)
            records = list(latest.values())
            proposals, proposal_corruptions = self._latest_proposals(strict=False)
        statuses = Counter(record.get("feedback_status") for record in records)
        corrections = Counter()
        tokens = Counter()
        conflict_fingerprints = set()
        for record in records:
            if not record.get("is_correct") and record.get("corrected_label"):
                corrections[record["corrected_label"]] += 1
                tokens[record["token"].casefold()] += 1
            if record.get("conflict") and not record.get("conflict_resolved"):
                conflict_fingerprints.add(
                    example_fingerprint(record["token"], record.get("context", ""))
                )
        return {
            "report_schema_version": 1,
            "generated_at": _timestamp(),
            "total_feedback_records": len(records),
            "correct_predictions": sum(bool(record.get("is_correct")) for record in records),
            "incorrect_predictions": sum(
                not bool(record.get("is_correct")) for record in records
            ),
            "approved_feedback": statuses["approved"],
            "rejected_feedback": statuses["rejected"],
            "pending_feedback": statuses["pending"]
            + statuses["unsupported_label"],
            "unsupported_label_feedback": statuses["unsupported_label"],
            "approved_training_eligible": sum(
                record.get("feedback_status") == "approved"
                and bool(record.get("training_eligible"))
                and (
                    not record.get("conflict")
                    or bool(record.get("conflict_resolved"))
                )
                for record in records
            ),
            "pending_label_proposals": sum(
                proposal.get("proposal_status") == "pending"
                for proposal in proposals.values()
            ),
            "conflicting_correction_groups": len(conflict_fingerprints),
            "most_frequently_corrected_labels": [
                {"label": label, "count": count}
                for label, count in corrections.most_common(10)
            ],
            "most_frequently_misclassified_tokens": [
                {"token": token, "count": count}
                for token, count in tokens.most_common(10)
            ],
            "corrupted_records": corruptions + proposal_corruptions,
        }

    def approved_training_examples(self) -> list[dict]:
        with exclusive_file_lock(self.lock_path, self.lock_timeout):
            latest, _ = self._latest_records(strict=True)
        return [
            record
            for record in latest.values()
            if record.get("feedback_status") == "approved"
            and record.get("training_eligible")
            and (
                not record.get("conflict")
                or record.get("conflict_resolved")
            )
            and record.get("corrected_label") != UNKNOWN_LABEL
        ]

    def write_summary(self, report_path: Path = REPORT_DIR / "feedback_summary.json"):
        report = self.summary()
        atomic_write_json(Path(report_path), report)
        return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Review stored prediction feedback and label proposals."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    review = commands.add_parser("review-feedback")
    review.add_argument("--feedback-id", required=True)
    review.add_argument("--decision", choices=("approve", "reject"), required=True)
    review.add_argument("--reviewer", required=True)
    review.add_argument("--corrected-label")
    review.add_argument("--explanation")

    label = commands.add_parser("review-label")
    label.add_argument("--proposal-id", required=True)
    label.add_argument("--decision", choices=("approve", "reject"), required=True)
    label.add_argument("--reviewer", required=True)
    label.add_argument("--definition")
    label.add_argument("--explanation")

    report = commands.add_parser("report")
    report.add_argument("--output", type=Path, default=REPORT_DIR / "feedback_summary.json")

    args = parser.parse_args(argv)
    store = FeedbackStore()
    try:
        if args.command == "review-feedback":
            result = store.review_feedback(
                args.feedback_id,
                decision=args.decision,
                reviewer=args.reviewer,
                corrected_label=args.corrected_label,
                explanation=args.explanation,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.command == "review-label":
            result = store.review_label_proposal(
                args.proposal_id,
                decision=args.decision,
                reviewer=args.reviewer,
                definition=args.definition,
                explanation=args.explanation,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            result = store.write_summary(args.output)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (FeedbackStorageError, FeedbackValidationError, OSError, TimeoutError) as error:
        print(f"Feedback operation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
