from pathlib import Path

if __package__:
    from .dataset_validation import validate_dataset
else:
    from dataset_validation import validate_dataset


ROOT = Path(__file__).resolve().parent.parent
DATASET_FILE = ROOT / "dataset" / "og_token_dataset.csv"
LABEL_FILE = ROOT / "dataset" / "labels.csv"


def main():
    print("\n========== OG DATASET VALIDATOR ==========\n")

    validation = validate_dataset(DATASET_FILE, LABEL_FILE)
    print("Total valid examples:", len(validation.rows))
    print("Active labels:", len(validation.active_labels))
    print("Duplicate examples:", validation.duplicate_count)
    print("\n---------- LABEL DISTRIBUTION ----------")
    for label, count in validation.class_counts.items():
        print(f"{label:25} {count}")

    print("\n---------- WARNINGS ----------")
    if validation.warnings:
        for warning in validation.warnings:
            print("WARNING:", warning)
    else:
        print("No warnings.")

    print("\n---------- ERRORS ----------")
    if validation.errors:
        for error in validation.errors:
            print("ERROR:", error)
    else:
        print("No errors.")

    print("\n=========================================")
    if not validation.is_valid:
        print("DATASET VALIDATION FAILED")
        raise SystemExit(1)
    print("DATASET VALIDATION PASSED")


if __name__ == "__main__":
    main()
