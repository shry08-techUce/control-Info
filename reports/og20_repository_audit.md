# OG 2.0 Repository Audit

## Audit scope

Inspected the Rust entry points, core pipeline, NLU, Ollama integration, task planner/orchestrator, security, PowerShell executor, memory, Python scripts, application registry, GUI bridge, and existing audit reports.

## Repository architecture

```text
CLI / Slint GUI
  -> process_input_with_context
  -> tokenizer
  -> Python ML token classifier (optional)
  -> Rust NLU
  -> Ollama/Qwen interpretation (optional)
  -> task planner
  -> GUI/CLI approval boundary
  -> task orchestrator
  -> Rust security validation
  -> allowlisted PowerShell execution
  -> JSONL audit log
```

Rust remains the final authority. Qwen and Python predictions are inputs to planning, not authorization or execution instructions.

## Existing verified capabilities

- Rust CLI and `--gui` Slint entry points preserve both interfaces.
- Tokenization, mixed-case Unicode handling, ML rule fallback, NLU, intent/entities, ambiguity, and context references are implemented.
- Ollama health, model, chunked HTTP, chat response, and structured response parsing are implemented.
- Typed task planning and task-state transitions are implemented.
- Task orchestration handles dependencies, security checks, approvals, partial completion, cancellation, and JSONL audit events.
- PowerShell stdin EOF, timeout cleanup, stdout/stderr capture, application launch, missing executables, and child reaping are implemented.
- The application registry has exact/alias/conservative matching and Krita PATH/registry discovery.
- Chrome, Krita, and system-time launch/information tests have passed where explicitly enabled.
- The GUI has command input, status states, execution output, pending approval, approve, and cancel controls.
- The Python dataset, prediction, feedback, evaluation, and model-lifecycle modules exist and have tests.

## Missing or incomplete OG 2.0 capabilities

| Capability | Status | Evidence / limitation |
|---|---|---|
| Multi-step Ollama reasoning and typed planning | PARTIALLY IMPLEMENTED | Ollama returns supported operation JSON, but reconciliation, multi-operation dependencies, and postconditions are limited. |
| Bounded context persistence | PARTIALLY IMPLEMENTED | Temporary conversation context and entity resolution exist; persistent user/workflow storage does not. |
| Complex conditional and reference resolution | PARTIALLY IMPLEMENTED | Basic previous/folder/browser/file references exist; no first-result or search-result memory. |
| Retry, cancellation, and recovery | PARTIALLY IMPLEMENTED | Cancellation and state transitions exist; retry policies and postcondition verification are incomplete. |
| General application discovery | PARTIALLY IMPLEMENTED | Static allowlist plus Krita discovery; no Start Menu/App Paths/package/alias database discovery engine. |
| Chrome Proxy resolution | NOT IMPLEMENTED | No canonical Chrome Proxy identity, shortcut resolution, or browser adapter. |
| Xbox packaged-app launch | NOT IMPLEMENTED | No package identity discovery or Windows app activation. |
| Open-all-applications workflow | NOT IMPLEMENTED | No discovery list, exclusions, launch limit, or batched confirmation. |
| UI Automation / hybrid automation | NOT IMPLEMENTED | No accessibility/UIA or adapter framework. |
| Browser search automation | NOT IMPLEMENTED | Chrome launch is implemented, but navigation/search/result verification is not. |
| File/folder operations | PARTIALLY IMPLEMENTED | NLU/planner structures exist for several operations; concrete safe execution is incomplete. |
| Email OAuth and inbox operations | NOT IMPLEMENTED | No Gmail/Outlook OAuth, token storage, inbox, search, or send adapters. |
| Local email applications | NOT IMPLEMENTED | No local email discovery or application adapter. |
| Reminders and calendar | NOT IMPLEMENTED | No reminder store, notification integration, recurrence, or calendar adapter. |
| Learning feedback promotion | PARTIALLY IMPLEMENTED | Python feedback/lifecycle/evaluation scripts exist; candidate promotion is dataset/evaluation dependent and no GUI correction workflow exists. |
| Approval expiration | NOT IMPLEMENTED | GUI pending plans are in-memory and have no timestamp/expiration policy. |
| External communication security | NOT IMPLEMENTED | No untrusted-email/document prompt-injection boundary beyond general Rust validation. |
| System monitoring GUI | PARTIALLY IMPLEMENTED | Status and output exist; no dedicated system/task/application/security/console panels. |
| Resource measurements | NOT IMPLEMENTED | No measured startup, idle RAM, active RAM, CPU, Ollama memory, or task latency baseline. |

## Integration conflicts and implementation risks

1. `ApplicationEntry` is static despite requiring general discovery.
2. The application launch path is allowlist-oriented and does not expose package activation or running-window management.
3. `ContextManager` is not shared with the GUI bridge or persistent memory layer.
4. The Ollama reconciler only accepts Rust-recognized intents, which limits semantic reasoning but preserves safety.
5. The planner creates linear task dependencies. It does not yet model preconditions, postconditions, retries, or parallel bounded operations.
6. `TaskExecutionResult` is structured, but result verification is mostly executor-output based and not operation-specific.
7. The GUI bridge executes the same core pipeline; approval state is pending in memory and can outlive no session policy.

## Recommended implementation sequence

1. Add a shared typed context engine and persistent opt-in preferences.
2. Add application-discovery records and adapters for executable, shortcut, registry, App Path, and package identities.
3. Add browser adapter interfaces before implementing Chrome search automation.
4. Expand task planning into typed dependency graphs with preconditions, postconditions, retry, and verification.
5. Implement a Windows UI Automation adapter behind a permissioned automation interface.
6. Implement reminders and a notification store with explicit confirmation.
7. Implement OAuth integrations only after secure token storage and approval boundaries are available.
8. Complete GUI panels, approval expiration, and task/activity/console views.
9. Add real Windows acceptance tests and resource measurements.

## Test baseline

Latest verified result before this audit: `cargo test -- --test-threads=1` passed 89 tests with 1 ignored. Ollama live parsing, GUI bridge time, Chrome/Krita launch, and system-time tests were included or explicitly enabled where applicable.

## External blockers

- Gmail/Outlook OAuth credentials and tenant/app registration.
- Real browser automation package and browser profile assumptions.
- Installed application inventory may differ across machines.
- UI Automation success depends on target application accessibility support.
- Actual reminder, email, and resource metrics cannot be claimed without real Windows acceptance testing.
