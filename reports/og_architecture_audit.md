# OG Architecture Audit

## Assessment scope

Audited the repository source, configuration, datasets, model artifacts, Python modules, PowerShell modules, reports, and baseline test results on 2026-12-29.

Repository snapshot:

- Rust package: `contrl`
- Rust baseline: 62 passing tests, 1 ignored
- Python baseline: 51 passing tests
- Git worktree already contains modifications to `reports/low_confidence_predictions.jsonl` and `reports/task_audit.jsonl`

Older audit reports were checked against the current source and were not treated as proof of real execution.

## Current architecture

```text
CLI (Rust)
  -> Rust tokenizer
  -> Rust/Python token classification
  -> Rust NLU, entities, clauses, and relationships
  -> Rust task planner
  -> Rust security validation
  -> Rust task orchestrator
  -> fixed Rust-to-PowerShell allowlist templates
  -> Windows PowerShell
  -> task/audit result
```

Python is an optional token-classification service. Ollama/Qwen is not yet integrated into the Rust command-understanding pipeline.

## Fully implemented components

### Rust

- UTF-8-safe tokenizer with byte and character offsets.
- Rule-based token classification and token metadata.
- Persistent Python predictor process with JSONL protocol and timeout handling.
- NLU sentence and clause splitting, negation, intents, entities, relationships, and context references.
- Typed task and execution-plan structures.
- Task state transition validation.
- Security checks for allowlisted applications, invalid paths, destructive targets, and privileged operations.
- Timeout-aware PowerShell subprocess execution.
- Orchestrator with dependencies, partial failures, approval state, and JSONL audit events.
- CLI loop with temporary operational context.
- Fixed application, process, and read-only system-monitor templates.

### Python

- Dataset loading and validation.
- TF-IDF and logistic-regression token classification.
- Approved/candidate model lifecycle metadata.
- Structured JSONL prediction protocol.
- Snapshot, feedback, evaluation, and model-comparison modules.
- Unit coverage for prediction protocol and lifecycle behavior.

### PowerShell

- Application allowlist and conservative typo correction.
- Fixed templates for launch, close, process listing, CPU, memory, disk, network, and OS information.
- Command knowledge JSON discovery and validator checks.
- Windows build/setup/start/uninstall scripts.

## Partially implemented components

1. **Ollama integration**
   - No Rust Ollama HTTP client exists.
   - No strict command-interpreter prompt or structured Ollama response parser exists.
   - No unified Rust/Python/Ollama reconciliation structure exists.

2. **Unified command understanding**
   - Rust NLU and Python token classification are connected.
   - Ollama is disconnected.
   - Python intent classification is not a complete intent interface; it currently classifies tokens only.
   - Model disagreement resolution is limited to rule fallback for Python token labels.

3. **File and folder operations**
   - Create, open, search, copy, move, rename, and delete are represented in NLU and task types.
   - Concrete typed execution templates are missing for most operations.

4. **Browser operations**
   - Open, search, and navigation intents exist.
   - URL/browser execution is not implemented in the typed PowerShell path.

5. **System operations**
   - CPU, memory, disk, network, OS information, and process listing have templates.
   - Storage capacity and uptime are not represented as complete typed operations.
   - Lock, sleep, restart, and shutdown are not implemented.

6. **Application discovery**
   - The registry is static and does not discover installed or running applications dynamically.
   - `close`, `find`, `status`, and restart operations need broader coverage.

7. **Task approval**
   - One plan-level approval currently governs all approval-required tasks.
   - Approval must be task-specific and cannot authorize unrelated operations.

8. **Context**
   - Context is in-memory and limited to previous text and entities.
   - It is not exposed through a unified ContextManager in the main loop.
   - It does not robustly distinguish prior file/folder/application references.

## Disconnected or duplicated components

- `src/powershell/intent_mapper.rs` duplicates some intent recognition logic that is also in Rust NLU.
- `src/powershell/command_generator.rs` and `src/powershell/command_validator.rs` remain a separate task model layer.
- PowerShell CSV knowledge files are not integrated into task planning or execution; only JSON command discovery is used.
- `execute_command` is a raw-script compatibility API and is not used by the orchestrator, but it is easy to misuse.
- `ContextManager` exists but `main.rs` uses a separate `NLUContext` instead.
- Existing report files are not a replacement for source verification.

## Missing modules

- `src/ai/mod.rs`
- `src/ai/model_router.rs`
- `src/ai/ollama_client.rs`
- `src/ai/model_config.rs`
- `src/ai/prediction.rs`
- `src/ai/response_parser.rs`
- Typed file, folder, browser, process-detail, and system-control executors
- Task-specific approval representation and CLI approval loop
- Startup health checks and Ollama/Python/PowerShell capability reporting

## Security findings

- Strength: no arbitrary user or model text is passed to PowerShell on the current execution path.
- Strength: applications, command templates, destructive targets, and privileged operations have validation boundaries.
- Risk: the raw `execute_command` function can execute unrestricted scripts if called by future code.
- Risk: plan-level approval may authorize unrelated approval-required tasks.
- Risk: path validation currently accepts broad Windows paths and should add canonicalization and traversal checks at file-operation boundaries.
- Risk: application executable resolution relies on names such as `chrome.exe` rather than verified installed paths.
- Risk: URL validation does not yet exist.
- Risk: close operations use process names and broad force termination.

## ML and model findings

The approved model metadata reports only 6 training examples and no independent evaluation. The candidate metadata has 6 examples, 0 test examples used for training, and evaluation status `not_run`. These artifacts must remain fallback/classification data, not evidence of production-ready intent understanding.

Ollama inspection result:

- Installed model name: `qwan:latest`
- Family: Qwen2
- Parameter count: 630,167,424
- Quantization: Q4_0
- Context length: 32,768
- Capabilities: tools and completion

The model name in the master prompt (`qwen:latest`) does not match the installed name. Integration must use a configurable model and verify availability; the default should be `qwan:latest` unless reconfigured by the operator.

## Testing gaps

- No real Ollama integration tests.
- No Ollama malformed/timeout/unavailable model tests.
- No unified prediction disagreement tests.
- No complete file/folder/browser operations tests.
- No task-specific approval tests.
- No real Windows end-to-end safe application tests.
- No real Windows monitoring assertions.
- No URL, path traversal, canonical path, or installed application tests.
- Existing real OS execution tests are opt-in and limited.

## Test baseline

Verified by running the current commands:

```powershell
cargo test
python -m unittest discover -s scripts/tests -p "test_*.py"
```

Current baseline: Rust 62 passed / 1 ignored; Python 51 passed.

## Ollama implementation update

The repository now includes an opt-in local Ollama/Qwen interpretation module:

- Configurable model and timeout
- Ollama availability and model checks
- Structured JSON interpretation requests
- Strict JSON response parsing
- Known-intent and entity registries
- Rust fallback when Ollama is unavailable or malformed
- Unified predictions retained as diagnostics, never as direct execution authorization

The default installed model is `qwan:latest`. The module is disabled unless `OG_OLLAMA_ENABLED=true`.
