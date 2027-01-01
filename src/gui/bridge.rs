use crate::nlp::nlu::NLUContext;
use crate::process::process_input_with_context;
use crate::task::{OrchestrationStatus, Orchestrator};
use std::path::PathBuf;
use std::sync::Mutex;

pub struct CoreBridge {
    context: Mutex<NLUContext>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BridgeResult {
    pub status: OrchestrationStatus,
    pub message: String,
    pub stdout: Option<String>,
    pub stderr: Option<String>,
    pub approval_required: bool,
}

impl Default for CoreBridge {
    fn default() -> Self {
        Self {
            context: Mutex::new(NLUContext::default()),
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
                };
            }
        };

        context.previous_text = Some(processed.nlu.original_text.clone());
        context.resolved_entities = processed.nlu.entities.clone();

        if let Some(plan) = processed.plan {
            if plan.requires_approval {
                return BridgeResult {
                    status: OrchestrationStatus::AwaitingApproval,
                    message: "This plan contains an operation that requires explicit approval."
                        .into(),
                    stdout: None,
                    stderr: None,
                    approval_required: true,
                };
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
            }
        } else {
            BridgeResult {
                status: OrchestrationStatus::Failed,
                message: processed.response.message,
                stdout: None,
                stderr: processed.plan_error.map(|error| error.message),
                approval_required: false,
            }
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
}
