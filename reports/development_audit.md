# OG Development Audit

## Repository status

The repository is a Rust-first Windows controller with an existing Python ML lifecycle and PowerShell module layer.

## Working implementations

- Rust tokenization preserves Unicode, byte offsets, character offsets, URLs, domains, email addresses, Windows paths, filenames, and punctuation.
- Python model prediction uses structured JSON requests over a persistent process channel.
- ML fallback to Rust rules is implemented when Python is unavailable or returns invalid data.
- Dataset validation, snapshots, feedback collection, candidate models, approval metadata, evaluation, and model lifecycle scripts are present.
- PowerShell launch/process operations and read-only process checks have basic allowlisted implementations.
- Tasks 09/10 NLU structures, sentence/clause analysis, intent detection, entity extraction, relationships, negation, and ambiguity are implemented.

## Audit findings

### Rust core

- The primary pipeline in `src/process.rs` now classifies tokens and creates NLU and task plans, but it does not execute approved operations.
- `src/main.rs` only accepts stdin and prints processing diagnostics.
- The previous NLU implementation included a working rule-backed base, but reference resolution did not create permanent memory.
- The task planner now maps intents into typed tasks and ordered dependencies.
- A conversation context module now supports short-lived entity references and expiration.

### Security

- Previous PowerShell command generation used fixed templates for allowlisted applications.
- The old executor accepted a raw script string and could not enforce a timeout.
- A timeout-aware executor has now been added.
- Raw script execution remains as a legacy compatibility function and must not be used by NLU or task planning.
- Destructive operations require explicit approval and narrow targets.
- Broad targets such as all files or the C:\ root are rejected.
- Privileged operations are not permitted.

### Python and ML

- Approved and candidate model artifacts are separated.
- Metadata validation verifies labels, versions, hashes, and candidate approval state.
- The approved model metadata indicates only a small training set and `evaluation_method: not_available`; promotion claims must remain limited.
- Python tests cover preprocessing, prediction protocol, feedback, lifecycle, dataset, and evaluation components.

### PowerShell knowledge

- `powershell/knowledge/` CSV files exist, but command discovery and parameter resolution are not yet connected into a typed task planner.
- `intent_mapper.rs`, `command_generator.rs`, and `command_validator.rs` remain basic and should use typed task targets rather than substring mapping.

## Baseline test status

- Rust baseline: 33 passed, 0 failed, 1 manually ignored.
- Python baseline: 51 passed, 0 failed.

## Incremental implementation status

- Added structured response states for understood, planned, approval, completed, failed, and clarification.
- Added typed task planning for application, website, file, folder, process, and system-monitor requests.
- Added context-aware CLI processing with explicit previous-text/entity state.
- Added folder name and location argument extraction for `Create a folder named ... in ...`.
- Added allowlist-only typed execution for Notepad, Calculator, Paint, Chrome, Firefox, Edge, and process listing.
- Real OS execution was not run; the integration requires an explicit approved call and remains timeout-bounded.

## Not yet complete

- Full application/path resolution against Windows installations.
- Complete task execution state transitions and audit persistence.
- Natural-language response formatting for every result state.
- Persistent structured execution audit log.
- PowerShell knowledge CSV integration.
- Broad end-to-end PowerShell execution tests; real execution should remain opt-in and approved.

## Security limitations

No delete, overwrite, install, uninstall, privilege escalation, or arbitrary command is enabled by the NLU pipeline. ML predictions are not authorization.
