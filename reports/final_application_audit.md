# OG Final Application Audit

## Assessment basis

Repository branch: `main`
Recorded commit: `3ef0bc9 v0.7.9`

## Verified

- `cargo fmt --check`: passed
- `cargo check`: passed
- `cargo test`: 44 passed, 0 failed, 1 manually ignored
- Python unittest suite: 51 passed, 0 failed
- PowerShell knowledge JSON loads successfully with BOM-safe parsing
- Application registry recognizes exact names and aliases.
- Conservative fuzzy matching maps `natepad` to `notepad`.
- Unknown and ambiguous application names are not auto-corrected.
- Task state transitions pass valid and invalid transition tests
- Security tests pass for destructive, privileged, broad-target, and invalid-path boundaries
- NLU, context, planner, response, and orchestrator modules compile together
- Close-app and system-monitor intent tests pass.
- CPU, memory, disk, network, OS information, process listing, and close-application PowerShell templates are wired.
- Normal CLI output now hides token/NLU diagnostics unless `OG_VERBOSE=true`.

## Fully implemented

- Rust tokenizer and structured token metadata
- Rust/Python token classification interface
- Rule fallback when Python is unavailable
- NLU intents, entities, relationships, negation, ambiguity, and arguments
- Typed task models and execution plans
- Valid task state transitions
- Central orchestration of plan validation and dependencies
- Security allowlists and approval checks
- Timeout-aware PowerShell subprocess handling
- Structured execution and task results
- JSONL task audit events
- Temporary context and reference resolution
- Structured response generation
- Interactive CLI loop
- PowerShell knowledge command-registry discovery
- README and Windows setup/start/uninstall scripts

## Implemented but not verified on a real Windows desktop

- Starting allowlisted applications
- Capturing real `powershell.exe` stdout/stderr and exit codes
- User approval in the interactive CLI
- Application launch and process information against installed Windows software
- Start script and installation script behavior

## Partially implemented

- Folder, file, browser, and website operations are represented by some NLU/planner structures but not all are wired to concrete command execution.
- System information is partially represented; only process listing has a concrete allowlisted executor.
- Conversation context is temporary and not persisted.
- Audit history can be appended and read as JSONL, but no history-inspection command exists.
- The approved/candidate model lifecycle is implemented, but production promotion evidence remains dataset-size and evaluation dependent.

## Not implemented or environment-blocked

- Graphical interface
- Real desktop approval UI
- Privileged operations
- Arbitrary settings changes
- Complete file/folder/copy/move/delete command execution
- Complete browser website navigation parameter integration
- Windows service installation or persistent startup integration
- Real Windows acceptance testing

## Security assessment

No arbitrary ML or user text is passed to PowerShell. Supported operations use fixed templates and typed targets. The executor revalidates permissions immediately before execution. Destructive operations require explicit approval and broad targets are rejected. Privileged operations are prohibited. Raw `execute_command` remains a legacy low-level compatibility function and is not used by the orchestrated task path.

## Readiness assessment

OG is a working tested CLI core and safe planning/execution framework, but it is **not yet ready to be represented as a complete, fully verified Windows desktop application**. The remaining release blocker is real Windows acceptance testing of approved execution, with complete file/browser/system operations integrated behind the same orchestrator.

## Start commands

```powershell
cargo run --release
```

Or:

```powershell
.\start-og.ps1
```
