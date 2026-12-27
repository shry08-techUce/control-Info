import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.label_taxonomy import SUPPORTED_LABELS, UNKNOWN_LABEL
from scripts.predict_model import PredictionService, load_model


ROOT = Path(__file__).resolve().parents[2]


class PredictionServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.review_log = Path(self.temp_dir.name) / "review.jsonl"
        self.service = PredictionService(
            model_choice="candidate",
            confidence_threshold=0.0,
            review_log_path=self.review_log,
        )
        self.assertIsNone(self.service.startup_error)

    def test_structured_prediction_preserves_original_token_context_and_position(self):
        request = {
            "request_id": "req-structured",
            "text": "Open Chrome and visit github.com",
            "model_version": "2.0",
            "tokens": [
                {
                    "text": "Chrome",
                    "original": "ChRoMe",
                    "position": 1,
                    "token_type": "Word",
                    "start_index": 5,
                    "end_index": 11,
                }
            ],
        }

        response = self.service.handle_request(request)

        self.assertEqual(response["request_id"], "req-structured")
        self.assertEqual(response["status"], "success")
        self.assertEqual(response["model_version"], 2)
        prediction = response["predictions"][0]
        self.assertEqual(prediction["token"], "Chrome")
        self.assertEqual(prediction["original"], "ChRoMe")
        self.assertEqual(prediction["position"], 1)
        self.assertEqual(prediction["token_info"], request["tokens"][0])
        self.assertIn(prediction["suggested_label"], SUPPORTED_LABELS)
        self.assertGreaterEqual(prediction["confidence"], 0.0)
        self.assertLessEqual(prediction["confidence"], 1.0)
        self.assertEqual(response["results"], response["predictions"])

    def test_invalid_token_does_not_abort_or_reorder_batch(self):
        response = self.service.handle_request(
            {
                "request_id": "req-batch",
                "text": "Open Chrome, then visit 猫.example",
                "tokens": [
                    {"text": "Chrome", "position": 1},
                    {"text": "invalid-position", "position": -1},
                    {"text": "猫.example", "position": 4},
                ],
            }
        )

        self.assertEqual(response["status"], "partial_success")
        self.assertEqual(len(response["predictions"]), 3)
        self.assertEqual(
            [prediction["position"] for prediction in response["predictions"]],
            [1, -1, 4],
        )
        self.assertEqual(response["predictions"][0]["status"], "success")
        self.assertEqual(response["predictions"][1]["status"], "error")
        self.assertEqual(response["predictions"][2]["status"], "success")
        self.assertEqual(response["errors"][0]["code"], "invalid_token")

    def test_legacy_rust_request_and_empty_batch_remain_supported(self):
        legacy = self.service.handle_request(
            {"context": "Open Chrome", "tokens": ["Open", "Chrome"]}
        )
        empty = self.service.handle_request({"text": "", "tokens": []})

        self.assertEqual(legacy["status"], "success")
        self.assertEqual([item["token"] for item in legacy["results"]], ["Open", "Chrome"])
        self.assertEqual(empty["status"], "success")
        self.assertEqual(empty["predictions"], [])
        self.assertEqual(empty["results"], [])

    def test_preserves_unicode_urls_emails_paths_numbers_and_empty_tokens(self):
        tokens = [
            "https://example.com",
            "user@example.com",
            r"D:\Work\report.PDF",
            "猫",
            "42",
            "",
        ]
        response = self.service.handle_request(
            {"text": "inspect entities", "tokens": tokens}
        )

        self.assertEqual(
            [result["original"] for result in response["predictions"]],
            tokens,
        )
        self.assertEqual(response["predictions"][-1]["label"], UNKNOWN_LABEL)
        self.assertEqual(response["predictions"][-1]["confidence"], 0.0)

    def test_prediction_failure_is_reported_for_just_that_token(self):
        class FailingModel:
            classes_ = ["Action"]

            def predict_proba(self, documents):
                if documents[0] == "bad":
                    raise ValueError("simulated model failure")
                return [[1.0]]

        self.service.model = FailingModel()
        with patch("scripts.predict_model.model_input", side_effect=lambda token, *_: token):
            response = self.service.handle_request(
                {"tokens": ["bad", "good"], "context": ""}
            )

        self.assertEqual(response["status"], "partial_success")
        self.assertEqual(response["predictions"][0]["status"], "error")
        self.assertEqual(response["predictions"][1]["status"], "success")
        self.assertEqual(response["errors"][0]["code"], "prediction_failed")

    def test_invalid_json_and_following_request_are_independent(self):
        invalid = self.service.handle_line('{"tokens": [}')
        valid = self.service.handle_line(
            json.dumps({"request_id": "after-invalid", "tokens": ["Chrome"]})
        )

        self.assertEqual(invalid["status"], "error")
        self.assertEqual(invalid["error"]["code"], "invalid_json")
        self.assertEqual(valid["request_id"], "after-invalid")
        self.assertEqual(valid["status"], "success")

    def test_model_version_mismatch_returns_structured_error(self):
        response = self.service.handle_request(
            {"request_id": "stale", "model_version": 999, "tokens": ["Chrome"]}
        )

        self.assertEqual(response["status"], "error")
        self.assertEqual(response["error"]["code"], "model_version_mismatch")

    def test_missing_or_incompatible_model_returns_structured_startup_error(self):
        missing = PredictionService(
            model_choice="candidate",
            metadata_path=Path(self.temp_dir.name) / "missing.json",
        )
        missing_response = missing.handle_request({"tokens": ["Chrome"]})
        self.assertEqual(missing_response["error"]["code"], "model_unavailable")

        metadata = json.loads(
            (ROOT / "models" / "candidate_model_metadata.json").read_text(
                encoding="utf-8"
            )
        )
        metadata["sklearn_version"] = "0.0"
        incompatible_path = Path(self.temp_dir.name) / "incompatible.json"
        incompatible_path.write_text(json.dumps(metadata), encoding="utf-8")
        incompatible = PredictionService(
            model_choice="candidate",
            metadata_path=incompatible_path,
        )
        incompatible_response = incompatible.handle_request({"tokens": ["Chrome"]})
        self.assertEqual(incompatible_response["error"]["code"], "model_unavailable")
        self.assertIn("incompatible", incompatible.startup_error)

    def test_controlled_reload_checks_version_before_replacing_model(self):
        failed = self.service.handle_request(
            {
                "control": "reload_model",
                "model": "approved",
                "expected_model_version": 999,
            }
        )
        self.assertEqual(failed["status"], "error")
        self.assertEqual(failed["error"]["code"], "model_reload_failed")
        self.assertEqual(self.service.model_choice, "candidate")
        self.assertEqual(self.service.model_version, 2)

        approved_metadata = json.loads(
            (ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8")
        )
        reloaded = self.service.handle_request(
            {
                "request_id": "reload",
                "control": "reload_model",
                "model": "approved",
                "expected_model_version": approved_metadata["model_version"],
            }
        )
        self.assertEqual(reloaded["status"], "success")
        self.assertEqual(reloaded["model_version"], approved_metadata["model_version"])
        self.assertEqual(self.service.model_choice, "approved")

    def test_model_is_loaded_once_for_multiple_requests(self):
        with patch("scripts.predict_model.load_model", wraps=load_model) as loader:
            service = PredictionService(
                model_choice="candidate",
                confidence_threshold=0.0,
                review_log_path=self.review_log,
            )
            service.handle_line('{"tokens":["Chrome"]}')
            service.handle_line('{"tokens":["Firefox"]}')

        self.assertEqual(loader.call_count, 1)

    def test_json_lines_cli_emits_one_response_per_line_and_keeps_running(self):
        requests = [
            json.dumps(
                {
                    "request_id": "cli-1",
                    "text": "Open Chrome",
                    "tokens": [{"text": "Chrome", "position": 1}],
                }
            ),
            "{invalid json",
            json.dumps({"context": "Open Chrome", "tokens": ["Open"]}),
        ]
        completed = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "predict_model.py"),
                "--model",
                "candidate",
                "--threshold",
                "0",
                "--review-log",
                str(self.review_log),
            ],
            input="\n".join(requests),
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=ROOT,
            check=False,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        responses = [
            json.loads(line)
            for line in completed.stdout.splitlines()
        ]
        self.assertEqual(len(responses), 3)
        self.assertEqual(responses[0]["request_id"], "cli-1")
        self.assertEqual(responses[1]["error"]["code"], "invalid_json")
        self.assertEqual(responses[2]["status"], "success")
        self.assertEqual(completed.stderr, "")


if __name__ == "__main__":
    unittest.main()
