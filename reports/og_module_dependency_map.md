# OG Module Dependency Map

## Target dependency architecture

```mermaid
flowchart TD
    CLI[CLI / main.rs] --> PROCESS[process.rs]
    CLI --> CONTEXT[ContextManager]
    CLI --> ORCH[Task Orchestrator]

    PROCESS --> TOKEN[Tokenizer]
    PROCESS --> PYTHON[Python ML Predictor]
    PROCESS --> NLU[Rust NLU]
    PROCESS --> ROUTER[AI Model Router]
    PROCESS --> PLAN[Task Planner]

    ROUTER --> OLLAMA[Ollama Client]
    ROUTER --> PYTHON
    ROUTER --> RULES[Rust Rules]

    OLLAMA --> API[(Local Ollama API)]
    PYTHON --> SCRIPT[Python Prediction Script]

    NLU --> VALIDATION[Unified Prediction Validation]
    ROUTER --> VALIDATION
    VALIDATION --> PLAN

    PLAN --> SECURITY[Rust Security Authority]
    SECURITY --> APPROVAL[Task-Specific Approval]
    APPROVAL --> ORCH

    ORCH --> PS[PowerShell Executor]
    PS --> TEMPLATES[Fixed Command Templates]
    PS --> REGISTRY[Application Registry]
    PS --> KNOWLEDGE[PowerShell Knowledge]

    TEMPLATES --> WINDOWS[(Windows APIs / Processes / Files)]
    ORCH --> AUDIT[JSONL Audit Log]
```

## Current implemented dependencies

```mermaid
flowchart TD
    MAIN[main.rs] --> PROCESS[process.rs]
    MAIN --> NLUCTX[NLUContext]
    MAIN --> ORCH[Orchestrator]

    PROCESS --> TOKEN[Tokenizer]
    PROCESS --> PYML[Python ML]
    PROCESS --> NLU[Rust NLU]
    PROCESS --> PLAN[Task Planner]

    PYML --> PYPROC[Python JSONL Predictor]
    PLAN --> SECURITY[Security Validation]
    SECURITY --> ORCH

    ORCH --> EXEC[Approved Task Execution]
    EXEC --> PS[PowerShell Executor]
    EXEC --> APP[Application Registry]
    EXEC --> KNOW[PowerShell Knowledge JSON]

    PS --> WIN[(Windows)]
    ORCH --> AUDIT[Task Audit JSONL]
```

## Authority boundaries

- `Qwen/Ollama`: produces untrusted command interpretation JSON only.
- `Python`: produces token classifications only.
- `Rust NLU/registry/router`: reconciles and validates predictions.
- `Rust planner`: creates typed tasks and dependencies.
- `Rust security`: is the final authority for authorization and validation.
- `PowerShell`: executes fixed templates only.
- `Audit`: records decisions and outcomes; it does not authorize execution.

## Module ownership

| Module | Responsibility | Status |
|---|---|---|
| `src/token/` | Tokenization and offsets | Implemented |
| `src/nlp/nlu.rs` | Rule NLU and context extraction | Implemented |
| `src/nlp/model_loader.rs` | Python process protocol | Implemented |
| `src/nlp/classifier.rs` | Classification reconciliation | Implemented |
| `src/task/planner.rs` | Typed plans and dependencies | Implemented |
| `src/task/orchestrator.rs` | Execution status and partial results | Implemented |
| `src/security/` | Security decisions | Implemented, needs task-specific approval improvements |
| `src/powershell/` | Allowlisted execution | Partially implemented |
| `src/memory/context_manager.rs` | Operational reference context | Implemented but disconnected from CLI |
| `src/ai/` | Ollama/Qwen integration | Missing |
| `scripts/` | Python ML and dataset lifecycle | Implemented |

## High-risk dependency rule

No module below the Rust security boundary may accept raw natural-language or model-generated text as executable code. PowerShell command strings must come from fixed templates and validated typed arguments.
