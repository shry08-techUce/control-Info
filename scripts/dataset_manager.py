from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .atomic_io import atomic_write_json, exclusive_file_lock
    from .dataset_validation import example_fingerprint, validate_dataset
    from .feedback_manager import FeedbackStore
    from .evaluation_core import create_splits
else:
    from atomic_io import atomic_write_json, exclusive_file_lock
    from dataset_validation import example_fingerprint, validate_dataset
    from feedback_manager import FeedbackStore
    from evaluation_core import create_splits


ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
SOURCE_DATASET = DATASET_DIR / "og_token_dataset.csv"
LABEL_FILE = DATASET_DIR / "labels.csv"
VERSIONS_DIR = DATASET_DIR / "versions"
REPORT_DIR = ROOT / "reports"
VERSION_PATTERN = re.compile(r"^v([0-9]{3,})$")
REQUIRED_COLUMNS = ("token", "context", "label", "source")


class DatasetVersionError(RuntimeError):
    pass


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_dataset(path: Path):
    if not path.is_file():
        raise DatasetVersionError(f"Dataset version file not found: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames or not set(REQUIRED_COLUMNS).issubset(
                reader.fieldnames
            ):
                raise DatasetVersionError(
                    f"Dataset is missing required columns: {path}"
                )
            fieldnames = list(reader.fieldnames)
            rows = [
                {field: (row.get(field) or "").strip() for field in fieldnames}
                for row in reader
            ]
    except OSError as error:
        raise DatasetVersionError(f"Unable to read dataset {path}: {error}") from error
    return fieldnames, rows


def _write_dataset(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
        file.flush()
        os.fsync(file.fileno())


def _version_number(directory: Path) -> int:
    match = VERSION_PATTERN.fullmatch(directory.name)
    return int(match.group(1)) if match else -1


class DatasetManager:
    """Creates immutable, hash-verified dataset snapshots."""

    def __init__(
        self,
        root: Path = ROOT,
        *,
        feedback_store: FeedbackStore | None = None,
    ):
        self.root = Path(root).resolve()
        self.dataset_dir = self.root / "dataset"
        self.source_dataset = self.dataset_dir / "og_token_dataset.csv"
        self.label_path = self.dataset_dir / "labels.csv"
        self.versions_dir = self.dataset_dir / "versions"
        self.report_dir = self.root / "reports"
        self.lock_path = self.dataset_dir / ".dataset-versions.lock"
        self.feedback_store = feedback_store or FeedbackStore(
            self.dataset_dir / "feedback",
            label_path=self.label_path,
            training_dataset_path=self.source_dataset,
        )

    def _version_directories(self):
        if not self.versions_dir.exists():
            return []
        directories = [
            path
            for path in self.versions_dir.iterdir()
            if path.is_dir() and VERSION_PATTERN.fullmatch(path.name)
        ]
        return sorted(directories, key=_version_number)

    def _load_version(self, directory: Path):
        metadata_path = directory / "metadata.json"
        dataset_path = directory / "og_token_dataset.csv"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise DatasetVersionError(
                f"Unable to read dataset version metadata {metadata_path}: {error}"
            ) from error
        if not isinstance(metadata, dict) or metadata.get("dataset_version") != directory.name:
            raise DatasetVersionError(
                f"Dataset version metadata does not match directory {directory.name}."
            )
        expected_hash = metadata.get("dataset_sha256")
        if (
            not isinstance(expected_hash, str)
            or _sha256_file(dataset_path) != expected_hash
        ):
            raise DatasetVersionError(
                f"Dataset version checksum mismatch: {directory.name}."
            )
        return dataset_path, metadata

    def _publish(self, version: str, fieldnames: list[str], rows: list[dict], metadata):
        target = self.versions_dir / version
        if target.exists():
            raise DatasetVersionError(f"Dataset version already exists: {version}")
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        temporary_dir = Path(
            tempfile.mkdtemp(prefix=f".{version}.", dir=self.versions_dir)
        )
        try:
            dataset_path = temporary_dir / "og_token_dataset.csv"
            _write_dataset(dataset_path, fieldnames, rows)
            validation = validate_dataset(dataset_path, self.label_path)
            if not validation.is_valid:
                raise DatasetVersionError(
                    f"Dataset version failed validation before publication: "
                    + "; ".join(validation.errors)
                )
            metadata["dataset_sha256"] = _sha256_file(dataset_path)
            atomic_write_json(temporary_dir / "metadata.json", metadata)
            os.replace(temporary_dir, target)
        except OSError as error:
            raise DatasetVersionError(
                f"Unable to publish immutable dataset version {version}: {error}"
            ) from error
        finally:
            if temporary_dir.exists():
                shutil.rmtree(temporary_dir)
        return target

    def _make_baseline(self):
        fieldnames, rows = _read_dataset(self.source_dataset)
        validation = validate_dataset(self.source_dataset, self.label_path)
        if not validation.is_valid:
            raise DatasetVersionError(
                "Cannot create a baseline from an invalid dataset: "
                + "; ".join(validation.errors)
            )

        split_info = {
            "status": "explicit" if "split" in fieldnames else "not_created",
            "method": "existing_split_column" if "split" in fieldnames else None,
            "reasons": [],
        }
        if "split" not in fieldnames:
            split_data, split_info = create_splits(validation.rows)
            if split_data is not None and split_info["status"] == "ready":
                fieldnames = [*fieldnames, "split"]
                assigned = {}
                for split_name, split_rows in split_data.items():
                    for row in split_rows:
                        assigned[
                            example_fingerprint(row["token"], row["context"])
                        ] = split_name
                for row in rows:
                    row["split"] = assigned[
                        example_fingerprint(row["token"], row["context"])
                    ]
            else:
                split_info = {
                    **split_info,
                    "status": "unavailable",
                }

        metadata = {
            "schema_version": 1,
            "dataset_version": "v000",
            "previous_version": None,
            "created_at": _utc_now(),
            "source": "immutable_copy_of_original_dataset",
            "source_dataset_sha256": _sha256_file(self.source_dataset),
            "added_examples": [],
            "removed_examples": [],
            "modified_examples": [],
            "feedback_ids": [],
            "row_count": len(rows),
            "label_distribution": dict(
                sorted(Counter(row["label"] for row in rows).items())
            ),
            "split_status": split_info,
        }
        return self._publish("v000", fieldnames, rows, metadata)

    def latest_version(self):
        directories = self._version_directories()
        if not directories:
            return None
        dataset_path, metadata = self._load_version(directories[-1])
        return {
            "dataset_path": dataset_path,
            "metadata": metadata,
            "directory": directories[-1],
        }

    def create_next_version(self):
        with exclusive_file_lock(self.lock_path):
            directories = self._version_directories()
            if not directories:
                self._make_baseline()
                directories = self._version_directories()
            latest_dir = directories[-1]
            latest_path, latest_metadata = self._load_version(latest_dir)
            fieldnames, rows = _read_dataset(latest_path)
            validation = validate_dataset(latest_path, self.label_path)
            if not validation.is_valid:
                raise DatasetVersionError(
                    "Current dataset version is invalid: "
                    + "; ".join(validation.errors)
                )

            existing_feedback_ids = {
                row.get("source", "").removeprefix("feedback:")
                for row in rows
                if row.get("source", "").startswith("feedback:")
            }
            approved = self.feedback_store.approved_training_examples()
            pending = [
                record
                for record in approved
                if record["feedback_id"] not in existing_feedback_ids
            ]
            existing_examples = {
                example_fingerprint(row["token"], row["context"]): row
                for row in rows
            }
            added = []
            duplicates = []
            conflicts = []
            active_labels = set(validation.active_labels)
            for record in pending:
                token = record.get("corrected_token") or record["token"]
                context = record["context"]
                label = record["corrected_label"]
                if label not in active_labels:
                    conflicts.append(
                        {
                            "feedback_id": record["feedback_id"],
                            "reason": f"label is not active: {label}",
                        }
                    )
                    continue
                fingerprint = example_fingerprint(token, context)
                existing = existing_examples.get(fingerprint)
                if existing:
                    item = {
                        "feedback_id": record["feedback_id"],
                        "token": token,
                        "context": context,
                        "existing_label": existing["label"],
                        "feedback_label": label,
                    }
                    if existing["label"] == label:
                        duplicates.append(item)
                    else:
                        conflicts.append(item)
                    continue
                new_row = {column: "" for column in fieldnames}
                new_row.update(
                    {
                        "token": token,
                        "context": context,
                        "label": label,
                        "source": f"feedback:{record['feedback_id']}",
                    }
                )
                if "split" in fieldnames:
                    new_row["split"] = "train"
                rows.append(new_row)
                existing_examples[fingerprint] = new_row
                added.append(
                    {
                        "feedback_id": record["feedback_id"],
                        "token": token,
                        "context": context,
                        "label": label,
                        "source": record.get("source"),
                    }
                )

            if not added:
                report = {
                    "report_schema_version": 1,
                    "generated_at": _utc_now(),
                    "status": "no_changes",
                    "previous_version": latest_dir.name,
                    "dataset_version": latest_dir.name,
                    "added_examples": [],
                    "duplicate_examples": duplicates,
                    "conflicting_examples": conflicts,
                    "reason": (
                        "No new, non-conflicting approved examples are eligible "
                        "for this dataset version."
                    ),
                }
                atomic_write_json(self.report_dir / "dataset_update_report.json", report)
                return report

            next_number = _version_number(latest_dir) + 1
            version = f"v{next_number:03d}"
            metadata = {
                "schema_version": 1,
                "dataset_version": version,
                "previous_version": latest_dir.name,
                "created_at": _utc_now(),
                "source": "approved_feedback",
                "source_dataset_sha256": latest_metadata["dataset_sha256"],
                "added_examples": added,
                "removed_examples": [],
                "modified_examples": [],
                "duplicate_examples": duplicates,
                "conflicting_examples": conflicts,
                "feedback_ids": [item["feedback_id"] for item in added],
                "row_count": len(rows),
                "label_distribution": dict(
                    sorted(Counter(row["label"] for row in rows).items())
                ),
                "split_status": latest_metadata.get("split_status", {}),
            }
            target = self._publish(version, fieldnames, rows, metadata)
            final_validation = validate_dataset(
                target / "og_token_dataset.csv",
                self.label_path,
            )
            if not final_validation.is_valid:
                raise DatasetVersionError(
                    f"New version {version} failed validation: "
                    + "; ".join(final_validation.errors)
                )
            report = {
                "report_schema_version": 1,
                "generated_at": _utc_now(),
                "status": "created",
                "previous_version": latest_dir.name,
                "dataset_version": version,
                "dataset_path": str(target / "og_token_dataset.csv"),
                "dataset_sha256": metadata["dataset_sha256"],
                "added_examples": added,
                "duplicate_examples": duplicates,
                "conflicting_examples": conflicts,
                "row_count": len(rows),
                "label_distribution": metadata["label_distribution"],
                "validation": {
                    "passed": final_validation.is_valid,
                    "warnings": final_validation.warnings,
                },
            }
            atomic_write_json(self.report_dir / "dataset_update_report.json", report)
            atomic_write_json(
                self.report_dir / "dataset_distribution.json",
                {
                    "dataset_version": version,
                    "generated_at": report["generated_at"],
                    "row_count": len(rows),
                    "label_distribution": metadata["label_distribution"],
                    "training_feedback_examples": sum(
                        row.get("source", "").startswith("feedback:")
                        for row in rows
                    ),
                },
            )
            return report

    def rollback_to_version(
        self,
        target_version: str,
        *,
        reviewer: str,
        reason: str,
    ):
        if not VERSION_PATTERN.fullmatch(target_version):
            raise DatasetVersionError("Dataset version must have the form vNNN.")
        if not reviewer.strip() or not reason.strip():
            raise DatasetVersionError("Dataset rollback requires reviewer and reason.")
        with exclusive_file_lock(self.lock_path):
            directories = self._version_directories()
            latest_dir = directories[-1] if directories else None
            target_dir = self.versions_dir / target_version
            if not target_dir.is_dir():
                raise DatasetVersionError(f"Dataset version not found: {target_version}")
            target_path, target_metadata = self._load_version(target_dir)
            fieldnames, rows = _read_dataset(target_path)
            previous_rows = []
            if latest_dir:
                previous_path, _ = self._load_version(latest_dir)
                _, previous_rows = _read_dataset(previous_path)
            next_number = _version_number(latest_dir) + 1 if latest_dir else 1
            version = f"v{next_number:03d}"
            target_keys = {
                example_fingerprint(row["token"], row["context"]): row
                for row in rows
            }
            previous_keys = {
                example_fingerprint(row["token"], row["context"]): row
                for row in previous_rows
            }
            removed = [
                {"token": row["token"], "context": row["context"], "label": row["label"]}
                for key, row in previous_keys.items()
                if key not in target_keys
            ]
            added = [
                {"token": row["token"], "context": row["context"], "label": row["label"]}
                for key, row in target_keys.items()
                if key not in previous_keys
            ]
            modified = [
                {
                    "token": target_keys[key]["token"],
                    "context": target_keys[key]["context"],
                    "previous_label": previous_keys[key]["label"],
                    "restored_label": target_keys[key]["label"],
                }
                for key in target_keys.keys() & previous_keys.keys()
                if target_keys[key]["label"] != previous_keys[key]["label"]
            ]
            metadata = {
                "schema_version": 1,
                "dataset_version": version,
                "previous_version": latest_dir.name if latest_dir else None,
                "created_at": _utc_now(),
                "source": "reviewed_rollback",
                "rollback_of": target_version,
                "reviewer": reviewer,
                "reason": reason,
                "source_dataset_sha256": target_metadata["dataset_sha256"],
                "added_examples": added,
                "removed_examples": removed,
                "modified_examples": modified,
                "feedback_ids": [],
                "row_count": len(rows),
                "label_distribution": dict(
                    sorted(Counter(row["label"] for row in rows).items())
                ),
                "split_status": target_metadata.get("split_status", {}),
            }
            target = self._publish(version, fieldnames, rows, metadata)
            validation = validate_dataset(target / "og_token_dataset.csv", self.label_path)
            if not validation.is_valid:
                raise DatasetVersionError(
                    f"Restored version failed validation: " + "; ".join(validation.errors)
                )
            report = {
                "report_schema_version": 1,
                "generated_at": metadata["created_at"],
                "status": "rolled_back",
                "dataset_version": version,
                "rollback_of": target_version,
                "previous_version": metadata["previous_version"],
                "reviewer": reviewer,
                "reason": reason,
                "added_examples": added,
                "removed_examples": removed,
                "modified_examples": modified,
                "dataset_sha256": metadata["dataset_sha256"],
                "row_count": len(rows),
            }
            atomic_write_json(self.report_dir / "dataset_update_report.json", report)
            atomic_write_json(
                self.report_dir / "dataset_distribution.json",
                {
                    "dataset_version": version,
                    "generated_at": report["generated_at"],
                    "row_count": len(rows),
                    "label_distribution": metadata["label_distribution"],
                },
            )
            return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Create immutable training dataset versions."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("update")
    rollback = commands.add_parser("rollback")
    rollback.add_argument("--version", required=True)
    rollback.add_argument("--reviewer", required=True)
    rollback.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    manager = DatasetManager()
    try:
        if args.command == "update":
            report = manager.create_next_version()
        else:
            report = manager.rollback_to_version(
                args.version,
                reviewer=args.reviewer,
                reason=args.reason,
            )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except (DatasetVersionError, OSError, TimeoutError, ValueError) as error:
        print(f"Dataset operation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
