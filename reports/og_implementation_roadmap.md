# OG Implementation Roadmap

## Phase 0 - Audit and stabilization

Status: complete.

- Document existing architecture.
- Verify baseline Rust and Python tests.
- Inspect the installed Ollama model.
- Confirm that real Windows execution is not claimed from unit tests alone.

## Phase 1 - Ollama and unified interpretation

Add:

- `src/ai/mod.rs`
- `src/ai/model_router.rs`
- `src/ai/ollama_client.rs`
- `src/ai/model_config.rs`
- `src/ai/prediction.rs`
- `src/ai/response_parser.rs`

Implementation requirements:

- Configurable base URL, model name, timeout, and structured-output settings.
- Default model selection: `qwan:latest`, after availability verification.
- Startup checks for Ollama service and model availability.
- `/api/show` or equivalent model metadata inspection.
- Strict JSON-only command prompt.
- Strict deserialization and registry validation.
- Malformed JSON, unavailable model, timeout, and service-failure handling.
- Unified predictions that reconcile Ollama operations, Python token labels, and Rust rules.
- Never execute or trust model output directly.

Small testable deliverables:

- Ollama HTTP availability tests using mocks.
- Model show tests.
- Response parser tests for valid, malformed, extra, and conflicting JSON.
- Reconciliation tests for agreement and disagreement.

## Phase 2 - Intent and task completeness

Expand the intent registry and typed argument schemas for:

- Applications: launch, close, restart, find, status
- Processes: list, search, inspect, monitor, terminate
- Files: create, read, rename, copy, move, delete, search, metadata
- Folders: create, open, rename, copy, move, delete, search, list
- Browser: open, URL navigation, search, supported workflow
- System: CPU, memory, disk, network, uptime, OS information
- System control: lock, sleep, restart, shutdown

Rules:

- Typed Rust enums only.
- Fixed PowerShell templates only.
- Validated normalized arguments.
- Canonical Windows path checks.
- HTTPS-only or explicitly allowlisted URL validation.
- Task-specific approval and permission metadata.

## Phase 3 - Context and orchestration

- Route `main.rs` through `ContextManager`.
- Add prior file/folder/application references.
- Add bounded context expiration and context turn limits.
- Preserve operational-only memory, not conversational history.
- Improve multi-clause dependency inference.
- Replace plan-level approval with per-task approval decisions.
- Add task cancellation and safe timeout behavior.
- Record every approval decision and task state transition.

## Phase 4 - Windows execution coverage

Implement only after typed schemas, security validation, and tests exist:

1. Safe application management.
2. Read-only process monitoring.
3. Safe temporary-directory file/folder operations.
4. Browser open and validated URL navigation.
5. Real CPU, memory, disk, network, uptime, and OS reporting.
6. Lock and shutdown/sleep/restart behind explicit authorization.

Real Windows tests must use temporary directories and safe test applications. Destructive operations must remain mock-tested unless explicitly approved.

## Phase 5 - ML data quality

- Expand `dataset/og_token_dataset.csv`.
- Add application, folder, file, system-resource, process, domain, and website examples.
- Reserve independent validation and test sets.
- Run evaluation and model comparison before promotion.
- Keep candidate model artifacts unapproved until evidence is sufficient.
- Add intent-level datasets only after the intent and entity schema is stable.

## Phase 6 - Documentation and release verification

- Update `README.md` with Ollama health, model selection, and fallback behavior.
- Add exact Windows build/run commands.
- Generate and validate module documentation.
- Run `cargo fmt`, `cargo check`, `cargo test`, Python tests, and integration tests.
- Run safe real-Windows smoke tests.
- Publish remaining implementation tasks and evidence rather than marking untested features complete.

## Exit criteria

The implementation is complete only when:

- Ollama, Python, and Rust fallbacks are health-tested.
- Commands are parsed into validated typed tasks.
- Rust is the sole execution authority.
- PowerShell receives fixed validated templates.
- Approval is task-specific.
- Partial failures and dependencies report real task results.
- Offline operation is verified.
- Safe real-Windows operations are verified.
- Untested features are documented as remaining work.

## Exact Windows commands

Build and run:

```powershell
Set-Location D:\assistent\contrl
cargo fmt
cargo check
cargo test
python -m unittest discover -s scripts/tests -p "test_*.py"
cargo run --release
```

Setup script:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\install-windows.ps1
.\start-og.ps1
```

Check Ollama:

```powershell
Invoke-RestMethod -Method Get -Uri "http://localhost:11434/api/tags"
Invoke-RestMethod -Method Post -Uri "http://localhost:11434/api/show" -ContentType "application/json" -Body '{"name":"qwan:latest"}'
```
