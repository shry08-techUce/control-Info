# OG — Local Windows AI Controller

OG is a local Rust-first Windows controller. Rust owns tokenization, NLU, task planning, security, orchestration, and execution state. Python supplies optional ML token classification. PowerShell is used only through allowlisted command templates.

## Requirements

- Windows 10 or 11
- Rust and Cargo
- PowerShell 5.1 or newer
- Python 3 for ML features (optional)
- The Python packages required by `scripts/` for ML prediction

The Rust rule-based fallback remains available when Python is missing or the model cannot load.

## Build and run

```powershell
cargo build
cargo run
```

Type `exit` to leave OG.

## Configuration

Environment variables:

- `OG_PYTHON_EXECUTABLE`: Python executable name or path
- `OG_PREDICTOR_SCRIPT`: Python predictor script
- `OG_MODEL_CHOICE`: `approved` or `candidate`
- `OG_PREDICTION_TIMEOUT_MS`: ML prediction timeout
- `OG_EXECUTION_TIMEOUT_MS`: PowerShell execution timeout
- `OG_CONTEXT_TIMEOUT_MS`: temporary context lifetime
- `OG_AUDIT_PATH`: JSONL task audit path
- `OG_OLLAMA_ENABLED`: enable local Ollama interpretation (`true`, `false`)
- `OG_OLLAMA_URL`: local Ollama base URL
- `OG_OLLAMA_MODEL`: Ollama model name
- `OG_OLLAMA_TIMEOUT_MS`: Ollama interpretation timeout

## Supported initial operations

- Open Notepad, Calculator, Paint, Chrome, Firefox, or Edge
- Show running processes
- Plan and clarify application, website, file, folder, process, and system requests
- Destructive operations require explicit approval

Unsupported operations are reported without execution.

## Approval and security

OG never executes arbitrary user or ML-generated text. Execution is restricted to predefined PowerShell templates, allowlisted applications, and validated targets. Destructive, privileged, and broad operations require approval or are rejected.

## Tests

```powershell
cargo fmt --check
cargo check
cargo test
python -m unittest discover -s scripts/tests -p "test_*.py"
```

## Audit

Execution decisions are appended to `reports/task_audit.jsonl` unless `OG_AUDIT_PATH` changes the location. Audit records contain task identifiers, state changes, security decisions, exit status, and timing—not credentials or unnecessary secrets.

## Troubleshooting

- If Python is unavailable, OG logs the ML error and uses Rust rules.
- If PowerShell is unavailable, execution reports a structured startup error.
- If a target is ambiguous or unsupported, OG requests clarification and does not execute.
- If Ollama is unavailable or malformed, OG uses Rust/Python fallbacks and does not execute uncertain operations.

## Local Ollama integration

The Ollama integration is opt-in:

```powershell
$env:OG_OLLAMA_ENABLED="true"
$env:OG_OLLAMA_URL="http://localhost:11434"
$env:OG_OLLAMA_MODEL="qwan:latest"
$env:OG_OLLAMA_TIMEOUT_MS="30000"
cargo run --release
```

The verified local model name is `qwan:latest` (Qwen2, 630M parameters). Ollama output is parsed as structured command interpretation only. Rust remains the authority for validation, planning, approval, and execution.
