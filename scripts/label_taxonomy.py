from __future__ import annotations

import csv
import re
from pathlib import Path


CORE_SUPPORTED_LABELS = (
    "Action",
    "Application",
    "Browser",
    "WebsiteLink",
    "Domain",
    "File",
    "Folder",
    "FilePath",
    "SystemResource",
    "Location",
    "DateTime",
    "Number",
    "Person",
    "Connector",
    "ProgrammingLanguage",
    "EmailAddress",
    "Process",
)

UNKNOWN_LABEL = "Unknown"
MIN_EXAMPLES_PER_LABEL = 10
LABEL_NAME_PATTERN = re.compile(r"^[A-Z][A-Za-z0-9]{0,63}$")
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LABEL_FILE = ROOT / "dataset" / "labels.csv"


def load_registered_labels(label_path=DEFAULT_LABEL_FILE):
    """Return core labels plus active, explicitly registered extension labels."""
    path = Path(label_path)
    if not path.is_file():
        return CORE_SUPPORTED_LABELS
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames or not {
                "label_name",
                "status",
            }.issubset(reader.fieldnames):
                return CORE_SUPPORTED_LABELS
            registered = {
                (row.get("label_name") or "").strip()
                for row in reader
                if (row.get("status") or "").strip().casefold() == "active"
            }
    except OSError:
        return CORE_SUPPORTED_LABELS

    extensions = sorted(
        label
        for label in registered - set(CORE_SUPPORTED_LABELS) - {UNKNOWN_LABEL}
        if LABEL_NAME_PATTERN.fullmatch(label)
    )
    return (*CORE_SUPPORTED_LABELS, *extensions)


SUPPORTED_LABELS = load_registered_labels()
