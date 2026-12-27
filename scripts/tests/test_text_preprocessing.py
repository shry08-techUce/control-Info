import unittest
import csv
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

from scripts.dataset_validation import validate_dataset
from scripts.label_taxonomy import SUPPORTED_LABELS, UNKNOWN_LABEL
from scripts.predict_model import classify_tokens, load_model
from scripts.text_preprocessing import (
    build_feature_document,
    model_input,
    normalize_text,
    normalize_whitespace,
    tokenize_text,
)
from scripts.train_model import create_model, train_model


def write_training_fixtures(root):
    dataset_path = root / "dataset.csv"
    label_path = root / "labels.csv"
    with dataset_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=("token", "context", "label", "source")
        )
        writer.writeheader()
        for row in (
            ("open", "open the browser", "Action"),
            ("launch", "launch the browser", "Action"),
            ("chrome", "open chrome browser", "Browser"),
            ("firefox", "open firefox browser", "Browser"),
        ):
            writer.writerow(
                dict(zip(("token", "context", "label", "source"), (*row, "test")))
            )
    with label_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("label_id", "label_name", "description", "status"),
        )
        writer.writeheader()
        for label_id, name in enumerate(SUPPORTED_LABELS, start=1):
            writer.writerow(
                {
                    "label_id": label_id,
                    "label_name": name,
                    "description": name,
                    "status": "active",
                }
            )
    return dataset_path, label_path


class TextPreprocessingTests(unittest.TestCase):
    def test_taxonomy_matches_rust_and_existing_label_registry(self):
        root = Path(__file__).resolve().parents[2]
        validation = validate_dataset(
            root / "dataset" / "og_token_dataset.csv",
            root / "dataset" / "labels.csv",
        )
        self.assertTrue(validation.is_valid, validation.errors)
        self.assertEqual(set(validation.active_labels), set(SUPPORTED_LABELS))
        self.assertEqual(sum(validation.class_counts.values()), 6)

        rust_source = (root / "src" / "nlp" / "classify_label.rs").read_text(
            encoding="utf-8"
        )
        enum_body = re.search(
            r"pub enum TokenLabel\s*\{([^}]*)\}", rust_source, re.DOTALL
        )
        self.assertIsNotNone(enum_body)
        rust_labels = set(
            re.findall(r"^\s*(\w+)\s*,?\s*$", enum_body.group(1), re.MULTILINE)
        )
        self.assertEqual(rust_labels, set(SUPPORTED_LABELS) | {UNKNOWN_LABEL})

    def test_dataset_validation_rejects_missing_duplicate_and_unknown_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset_path = root / "dataset.csv"
            label_path = root / "labels.csv"
            with dataset_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(
                    file, fieldnames=("token", "context", "label", "source")
                )
                writer.writeheader()
                writer.writerow({
                    "token": "open",
                    "context": "open chrome browser",
                    "label": "Action",
                    "source": "test",
                })
                writer.writerow({
                    "token": "OPEN",
                    "context": "open chrome browser",
                    "label": "Browser",
                    "source": "test",
                })
                writer.writerow({
                    "token": "",
                    "context": "missing token",
                    "label": "Action",
                    "source": "test",
                })
                writer.writerow({
                    "token": "bad",
                    "context": "invalid label",
                    "label": "Unknown",
                    "source": "test",
                })

            with label_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=("label_id", "label_name", "description", "status"),
                )
                writer.writeheader()
                for label_id, name in enumerate(SUPPORTED_LABELS, start=1):
                    writer.writerow({
                        "label_id": label_id,
                        "label_name": name,
                        "description": name,
                        "status": "active",
                    })

            validation = validate_dataset(dataset_path, label_path)
            self.assertFalse(validation.is_valid)
            self.assertEqual(validation.duplicate_count, 1)
            errors = "\n".join(validation.errors)
            self.assertIn("duplicates token/context", errors)
            self.assertIn("missing values", errors)
            self.assertIn("unsupported label", errors)

    def test_normalizes_case_and_whitespace_without_losing_original_text(self):
        self.assertEqual(normalize_text("  ChRoMe\t猫  "), "  chrome\t猫  ")
        self.assertEqual(normalize_whitespace("  ChRoMe\t猫  "), "ChRoMe 猫")

        tokens = tokenize_text("  ChRoMe\t猫  ")
        self.assertEqual([token.original for token in tokens], ["ChRoMe", "猫"])
        self.assertEqual([token.normalized for token in tokens], ["chrome", "猫"])

    def test_preserves_unicode_character_and_utf8_byte_offsets(self):
        tokens = tokenize_text("猫 report.pdf")
        filename = tokens[1]
        self.assertEqual(filename.token_type, "FileName")
        self.assertEqual((filename.start_char, filename.end_char), (2, 12))
        self.assertEqual((filename.start_index, filename.end_index), (4, 14))

    def test_recognizes_entities_numbers_dates_and_quoted_phrases(self):
        text = (
            'Open https://example.com, email a@example.com, '
            r'check D:\Work\Report.PDF, value 3.5 on 2026-12-25 '
            'at 10:30, then open "AI Projects"'
        )
        tokens = tokenize_text(text)
        typed = {token.original: token.token_type for token in tokens}
        self.assertEqual(typed["https://example.com"], "Url")
        self.assertEqual(typed["a@example.com"], "EmailAddress")
        self.assertEqual(typed[r"D:\Work\Report.PDF"], "WindowsPath")
        self.assertEqual(typed["3.5"], "Number")
        self.assertEqual(typed["2026-12-25"], "DateTime")
        self.assertEqual(typed["10:30"], "DateTime")
        self.assertEqual(typed['"AI Projects"'], "QuotedPhrase")
        self.assertEqual(tokenize_text("!")[0].token_type, "Punctuation")
        self.assertEqual(tokenize_text("猫")[0].token_type, "Word")
        self.assertEqual(tokenize_text("🙂")[0].token_type, "SpecialCharacter")

        filename = tokenize_text("open Report.PDF")[1]
        self.assertEqual(filename.token_type, "FileName")

    def test_feature_document_keeps_context_and_case_sensitive_surface(self):
        context = "Open Chrome and visit github.com"
        document = build_feature_document("Chrome", context)
        for feature in (
            "TOKEN_UNIGRAM=chrome",
            "TOKEN_ORIGINAL=Chrome",
            "TOKEN_TYPE=Word",
            "CONTEXT_PREVIOUS=open",
            "CONTEXT_NEXT=and",
            "CONTEXT_POSITION=1/5",
            "CONTEXT_TRIGRAM=open|chrome|and",
            "QUOTED=false",
            "TOKEN_CHAR_2=ch",
            "TOKEN_CHAR_CASE_2=Ch",
            "PREFIX_NORMALIZED_1=c",
        ):
            self.assertIn(feature, document)

        quoted = build_feature_document('"AI Projects"', 'Create "AI Projects"')
        self.assertIn("QUOTED=true", quoted)
        self.assertIn('TOKEN_ORIGINAL="AI Projects"', quoted)

    def test_prediction_uses_legacy_or_versioned_training_preprocessing(self):
        token = "Chrome"
        context = "Open Chrome"
        self.assertEqual(
            model_input(token, context, {}),
            "TOKEN Chrome CONTEXT Open Chrome",
        )
        self.assertEqual(
            model_input(token, context, {"preprocessing_version": 2}),
            build_feature_document(token, context),
        )
        self.assertEqual(
            model_input(
                token,
                context,
                {},
                SimpleNamespace(preprocessing_version=2),
            ),
            build_feature_document(token, context),
        )

    def test_training_pipeline_serializes_word_and_character_tfidf_stages(self):
        model = create_model()
        vectorizers = dict(model.named_steps["tfidf"].transformer_list)
        self.assertEqual(vectorizers["word"].ngram_range, (1, 3))
        self.assertEqual(vectorizers["word"].lowercase, False)
        self.assertEqual(vectorizers["character"].analyzer, "char_wb")
        self.assertEqual(vectorizers["character"].ngram_range, (2, 5))
        self.assertFalse(vectorizers["character"].lowercase)

    def test_supported_algorithm_factories_are_explicit_and_probability_capable(self):
        self.assertEqual(
            type(create_model("logistic_regression").named_steps["classifier"]).__name__,
            "LogisticRegression",
        )
        self.assertEqual(
            type(create_model("linear_svm").named_steps["classifier"]).__name__,
            "CalibratedClassifierCV",
        )
        self.assertEqual(
            type(create_model("random_forest").named_steps["classifier"]).__name__,
            "RandomForestClassifier",
        )

    def test_candidate_training_and_prediction_preserve_model_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset_path, label_path = write_training_fixtures(root)
            model_dir = root / "models"
            model_path = model_dir / "candidate.joblib"
            metadata_path = model_dir / "candidate.json"
            review_path = root / "review" / "low-confidence.jsonl"

            metadata = train_model(
                dataset_path,
                label_path,
                model_path,
                metadata_path,
            )
            self.assertEqual(metadata["release_channel"], "candidate")
            self.assertFalse(metadata["approved"])
            self.assertEqual(metadata["training_examples"], 4)
            self.assertEqual(metadata["trained_labels"], ["Action", "Browser"])
            self.assertIn("Process", metadata["labels_without_examples"])
            self.assertIsNone(metadata["evaluation"]["accuracy"])

            model, loaded_metadata = load_model(
                "candidate", metadata_path=metadata_path
            )
            self.assertEqual(loaded_metadata["integrity_status"], "sha256_verified")
            response = classify_tokens(
                model,
                loaded_metadata,
                ["", {"token": "Chrome", "context": "Open Chrome"}],
                confidence_threshold=1.0,
                review_log_path=review_path,
            )
            self.assertEqual(response["results"][0]["label"], UNKNOWN_LABEL)
            self.assertEqual(response["results"][0]["confidence"], 0.0)
            self.assertIn("alternatives", response["results"][1])
            self.assertEqual(response["results"][1]["label"], UNKNOWN_LABEL)
            self.assertTrue(review_path.is_file())
            with self.assertRaisesRegex(ValueError, "between 0 and 1"):
                classify_tokens(
                    model,
                    loaded_metadata,
                    ["Chrome"],
                    confidence_threshold=1.1,
                    review_log_path=review_path,
                )

            model_path.write_bytes(model_path.read_bytes() + b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_model("candidate", metadata_path=metadata_path)

    def test_training_rejects_invalid_dataset_without_writing_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset_path, label_path = write_training_fixtures(root)
            with dataset_path.open("a", encoding="utf-8") as file:
                file.write("bad,,Unknown,test\n")
            model_path = root / "models" / "candidate.joblib"
            metadata_path = root / "models" / "candidate.json"
            with self.assertRaisesRegex(ValueError, "validation failed"):
                train_model(
                    dataset_path,
                    label_path,
                    model_path,
                    metadata_path,
                )
            self.assertFalse(model_path.exists())
            self.assertFalse(metadata_path.exists())

    def test_handles_empty_and_long_multiple_command_input_deterministically(self):
        self.assertEqual(tokenize_text(" \t\n"), [])
        commands = tokenize_text("Open Chrome and visit github.com, then open Calculator")
        originals = {token.original for token in commands}
        self.assertTrue({"Open", "Chrome", "visit", "github.com", "Calculator"} <= originals)
        context = " ".join(["open Chrome and visit github.com"] * 250)
        tokens = tokenize_text(context)
        self.assertEqual(len(tokens), 5 * 250)
        self.assertEqual(
            build_feature_document("github.com", context),
            build_feature_document("github.com", context),
        )


if __name__ == "__main__":
    unittest.main()
