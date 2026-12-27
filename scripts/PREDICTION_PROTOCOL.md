# Python prediction JSONL protocol

Run `python scripts/predict_model.py` from the repository root. The service loads
the selected model once, then reads one JSON request per stdin line and writes
one JSON response per line to stdout. Diagnostics go to stderr. A final request
without a trailing newline is also processed.

## Prediction request

The structured form accepts a request ID, sentence context, optional expected
model version, and ordered string or object tokens:

```json
{
  "request_id": "req-001",
  "text": "Open Chrome",
  "model_version": 2,
  "tokens": [
    {"text": "Open", "position": 0},
    {"text": "Chrome", "original": "CHROME", "position": 1}
  ]
}
```

Token objects may also include a per-token `context`; other token fields are
preserved in `token_info` in the response. If `original` is omitted, it defaults
to `text`. Missing positions default to the token's index in the input list.
The legacy Rust request shape, `{"context":"...", "tokens":["..."]}`, remains
supported.

## Prediction response

Each response includes `request_id`, `model_version`, `status`, `predictions`,
and `errors`. Each successful prediction includes the original token data,
predicted `label`, `suggested_label`, `confidence`, and ranked `alternatives`.
`Unknown` is returned when confidence is below the configured threshold.
`results` mirrors `predictions` for compatibility with the previous predictor
response. A malformed token produces an error for that item while preserving
the order and processing the rest of the batch. Invalid JSON and request-level
errors produce a structured error response and do not stop later JSONL lines.

The optional `model_version` request field rejects requests for a different
loaded version; integer model versions also accept equivalent dotted numeric
forms such as `"2.0"`. The model can be reloaded only with an explicit control
request, which selects one of the existing approved/candidate model choices:

```json
{"request_id":"reload-1","control":"reload_model","model":"candidate","expected_model_version":2}
```

The model is replaced only after loading, metadata validation, and the optional
version check all succeed. No request can provide an arbitrary artifact path.
Use `--model approved|candidate`, `--threshold 0..1`, and `--review-log PATH`
to configure the process. The candidate remains explicitly unapproved and is
never selected automatically.

## Rust process configuration

The Rust core starts one Python child lazily and reuses it for later requests.
`OG_PYTHON_EXECUTABLE` selects the executable path; otherwise Rust uses `PYTHON`
or `python` from `PATH`. `OG_PREDICTOR_SCRIPT` can override the script location;
the default is resolved from the Cargo project root. `OG_MODEL_CHOICE` selects
`approved` or `candidate` (default `approved`), and
`OG_PREDICTION_TIMEOUT_MS` configures the request deadline (default 60000 ms).
Rust reads the selected model version from its metadata and validates the
Python response against it.

Stdout carries only response JSONL; stderr is drained separately and retained
for diagnostics. A timeout, broken pipe, crash, or malformed response stops the
child. The failed request is reported and is not retried; the next request
starts a fresh child. NLP records a structured ML error and marks rule-based
fallback results distinctly from Python predictions.

## Prediction feedback and model lifecycle

The persistent service accepts a separate feedback action. Feedback is appended
to the pending review history; it is not used for training until an authorized
reviewer approves it:

```json
{
  "action": "submit_feedback",
  "request_id": "feedback-001",
  "token": "Chrome",
  "context": "Open Chrome",
  "predicted_label": "Browser",
  "corrected_label": "Application",
  "confidence": 0.78,
  "model_version": 2,
  "is_correct": false
}
```

Feedback responses include the matching request ID, loaded model version,
feedback ID, review status, and `training_eligible`. Stale model versions and
malformed feedback are rejected. Rust exposes this protocol through
`submit_feedback`; labels must be active in `dataset/labels.csv` at the time of
validation. Restart Rust and Python processes after an approved new label is
added to `dataset/labels.csv`, so both load the updated taxonomy consistently.

From the repository root, the reviewer and retraining workflow is:

```powershell
python scripts/feedback_manager.py report
python scripts/feedback_manager.py review-feedback --feedback-id <id> --decision approve --reviewer <name>
python scripts/feedback_manager.py review-label --proposal-id <id> --decision approve --reviewer <name> --definition "<definition>"
python scripts/dataset_manager.py update
python scripts/model_lifecycle.py retrain
```

`review-label` applies only to proposed taxonomy additions. A label proposal
must be approved before its feedback can be approved. Dataset updates publish
immutable snapshots under `dataset/versions/`; the source CSV remains intact.
Retraining has a configurable minimum of five newly approved examples by
default (`OG_RETRAIN_MIN_APPROVED_EXAMPLES`). `--force` bypasses that count only;
it does not bypass the requirement for meaningful dataset changes or dataset
validation. Retraining writes an unapproved candidate under
`models/versions/` and evaluates it; it never changes the active model.

Deployment is a separate, explicit action. It requires an evaluation report that
passed all configured gates, a reviewer, and a reason:

```powershell
python scripts/model_lifecycle.py deploy --version <version> --reviewer <name> --reason "<reason>"
python scripts/model_lifecycle.py rollback --reviewer <name> --reason "<reason>"
```

Evaluation reports are written under `reports/`. The active metadata reference
changes atomically only after artifact integrity and compatibility checks;
versioned artifacts and deployment history are retained. Rollback restores a
retained approved artifact and records an audited event. Neither a successful
retraining run nor a candidate evaluation automatically deploys a model.

The Rust timing probe can be run with:

```powershell
cargo test reports_python_model_startup_single_and_batch_latency -- --ignored --nocapture
```

It reports process-spawn time, cold and warm request latency, batch latency,
and the worker PID. For a live Windows working-set sample, set
`$env:OG_PREDICTION_PERF_HOLD_MS = "60000"` before running it, then query
`(Get-Process -Id <python_pid>).WorkingSet64` while the probe is paused.
