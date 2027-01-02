use crate::intelligence::context::ContextStore;
use crate::nlp::nlu::NLUContext;
use crate::process::process_input_with_context;
use crate::task::{ExecutionPlan, OrchestrationStatus, Orchestrator};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub struct CoreBridge {
    context: Mutex<NLUContext>,
    context_store: Mutex<ContextStore>,
    pending_plan: Mutex<Option<ExecutionPlan>>,
    pending_since: Mutex<Option<Instant>>,
    approval_timeout: Duration,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BridgeResult {
    pub status: OrchestrationStatus,
    pub message: String,
    pub stdout: Option<String>,
    pub stderr: Option<String>,
    pub approval_required: bool,
    pub approval_summary: Option<String>,
}

impl Default for CoreBridge {
    fn default() -> Self {
        Self {
            context: Mutex::new(NLUContext::default()),
            context_store: Mutex::new(ContextStore::open(
                PathBuf::from("reports").join("og_context.json"),
                Duration::from_secs(15 * 60),
            )),
            pending_plan: Mutex::new(None),
            pending_since: Mutex::new(None),
            approval_timeout: Duration::from_secs(5 * 60),
        }
    }
}

impl CoreBridge {
    pub fn submit(&self, text: &str) -> BridgeResult {
        let text = text.trim();
        if text.is_empty() {
            return BridgeResult {
                status: OrchestrationStatus::Failed,
                message: "Enter a command for OG.".into(),
                stdout: None,
                stderr: None,
                approval_required: false,
                approval_summary: None,
            };
        }

        let mut context = self
            .context
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let processed = match process_input_with_context(text, &context) {
            Ok(result) => result,
            Err(error) => {
                return BridgeResult {
                    status: OrchestrationStatus::Failed,
                    message: format!("OG could not process the command: {error}"),
                    stdout: None,
                    stderr: None,
                    approval_required: false,
                    approval_summary: None,
                };
            }
        };

        context.previous_text = Some(processed.nlu.original_text.clone());
        context.resolved_entities = processed.nlu.entities.clone();
        if let Ok(mut context_store) = self.context_store.lock() {
            context_store.update_from_nlu(&processed.nlu);
        }

        if let Some(plan) = processed.plan {
            if plan.requires_approval {
                let summary = format!(
                    "Approval required ({} step{}): {}",
                    plan.steps.len(),
                    if plan.steps.len() == 1 { "" } else { "s" },
                    plan.steps
                        .iter()
                        .map(|step| step.description.as_str())
                        .collect::<Vec<_>>()
                        .join("; ")
                );
                let mut pending = self
                    .pending_plan
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                *pending = Some(plan);
                *self
                    .pending_since
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(Instant::now());
                return BridgeResult {
                    status: OrchestrationStatus::AwaitingApproval,
                    message: "This plan contains an operation that requires explicit approval."
                        .into(),
                    stdout: None,
                    stderr: None,
                    approval_required: true,
                    approval_summary: Some(summary),
                };
            }

            {
                let mut pending = self
                    .pending_plan
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                *pending = None;
                *self
                    .pending_since
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
            }

            let audit_path = PathBuf::from("reports").join("task_audit.jsonl");
            let mut orchestrator = Orchestrator::new(audit_path);
            let result = orchestrator.execute_plan(plan, false);
            let task = result.task_results.first();
            BridgeResult {
                status: result.status,
                message: task
                    .map(|item| item.message.clone())
                    .unwrap_or_else(|| processed.response.message.clone()),
                stdout: task.and_then(|item| item.stdout.clone()),
                stderr: task.and_then(|item| item.stderr.clone()),
                approval_required: false,
                approval_summary: None,
            }
        } else {
            BridgeResult {
                status: OrchestrationStatus::Failed,
                message: processed.response.message,
                stdout: None,
                stderr: processed.plan_error.map(|error| error.message),
                approval_required: false,
                approval_summary: None,
            }
        }
    }

    pub fn approve_pending(&self) -> BridgeResult {
        let expired = self
            .pending_since
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_some_and(|started| started.elapsed() >= self.approval_timeout);
        if expired {
            let mut pending = self
                .pending_plan
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *pending = None;
            *self
                .pending_since
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
            return BridgeResult {
                status: OrchestrationStatus::Failed,
                message: "Approval expired. Submit the operation again.".into(),
                stdout: None,
                stderr: None,
                approval_required: false,
                approval_summary: None,
            };
        }
        let plan = {
            let mut pending = self
                .pending_plan
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            pending.take()
        };
        *self
            .pending_since
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;

        let Some(plan) = plan else {
            return BridgeResult {
                status: OrchestrationStatus::Failed,
                message: "No pending plan to approve.".into(),
                stdout: None,
                stderr: None,
                approval_required: false,
                approval_summary: None,
            };
        };

        let audit_path = PathBuf::from("reports").join("task_audit.jsonl");
        let mut orchestrator = Orchestrator::new(audit_path);
        let result = orchestrator.execute_plan(plan, true);
        let task = result.task_results.first();
        BridgeResult {
            status: result.status,
            message: task
                .map(|item| item.message.clone())
                .unwrap_or_else(|| "Approved plan finished.".into()),
            stdout: task.and_then(|item| item.stdout.clone()),
            stderr: task.and_then(|item| item.stderr.clone()),
            approval_required: false,
            approval_summary: None,
        }
    }

    pub fn cancel_pending(&self) -> BridgeResult {
        let mut pending = self
            .pending_plan
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let had_pending = pending.take().is_some();
        *self
            .pending_since
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
        BridgeResult {
            status: OrchestrationStatus::Cancelled,
            message: if had_pending {
                "Operation cancelled. No commands were executed.".into()
            } else {
                "No pending operation to cancel.".into()
            },
            stdout: None,
            stderr: None,
            approval_required: false,
            approval_summary: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bridge_rejects_empty_command() {
        let result = CoreBridge::default().submit("  ");
        assert_eq!(result.status, OrchestrationStatus::Failed);
        assert!(!result.message.is_empty());
    }

    #[test]
    fn bridge_returns_real_time_output() {
        let result = CoreBridge::default().submit("time");
        assert_eq!(result.status, OrchestrationStatus::Completed);
        assert!(result.stdout.is_some_and(|value| !value.trim().is_empty()));
    }

    #[test]
    fn bridge_handles_empty_pending_approval_safely() {
        let bridge = CoreBridge::default();
        let approve = bridge.approve_pending();
        assert_eq!(approve.status, OrchestrationStatus::Failed);
        let cancel = bridge.cancel_pending();
        assert_eq!(cancel.status, OrchestrationStatus::Cancelled);
        assert!(!cancel.approval_required);
    }
}
