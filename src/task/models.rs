use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskIntent {
    Open,
    Close,
    Launch,
    Create,
    Delete,
    Rename,
    Move,
    Copy,
    Search,
    Read,
    Write,
    Edit,
    Execute,
    Install,
    Uninstall,
    Download,
    Upload,
    Monitor,
    Analyze,
    Explain,
    Summarize,
    Calculate,
    Compare,
    Configure,
    Enable,
    Disable,
    Cancel,
    Confirm,
    Reject,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TaskTarget {
    Application(String),
    Reminder(String),
    Website(String),
    Folder(String),
    File(String),
    FilePath(String),
    SystemResource(String),
    Process,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionLevel {
    ReadOnly,
    LowRisk,
    Destructive,
    Privileged,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    Received,
    Understood,
    Planned,
    Validated,
    AwaitingApproval,
    Approved,
    Executing,
    Completed,
    Failed,
    Cancelled,
    Blocked,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskState {
    pub status: TaskStatus,
    pub error: Option<TaskError>,
    pub execution_result: Option<String>,
}

impl Default for TaskState {
    fn default() -> Self {
        Self {
            status: TaskStatus::Received,
            error: None,
            execution_result: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskError {
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Task {
    pub task_id: String,
    pub intent: TaskIntent,
    pub action: String,
    pub target: TaskTarget,
    pub entities: Vec<String>,
    pub parameters: BTreeMap<String, String>,
    pub dependencies: Vec<String>,
    pub confidence: f32,
    pub permission_level: PermissionLevel,
    pub confirmation_required: bool,
    pub state: TaskState,
    pub order: usize,
}

impl Task {
    pub fn transition_to(&mut self, next: TaskStatus) -> Result<(), TaskError> {
        let allowed = matches!(
            (self.state.status, next),
            (TaskStatus::Received, TaskStatus::Understood)
                | (TaskStatus::Understood, TaskStatus::Planned)
                | (TaskStatus::Understood, TaskStatus::AwaitingApproval)
                | (TaskStatus::Understood, TaskStatus::Blocked)
                | (TaskStatus::Planned, TaskStatus::AwaitingApproval)
                | (TaskStatus::Planned, TaskStatus::Validated)
                | (TaskStatus::Planned, TaskStatus::Blocked)
                | (TaskStatus::Validated, TaskStatus::Approved)
                | (TaskStatus::Validated, TaskStatus::Blocked)
                | (TaskStatus::AwaitingApproval, TaskStatus::Approved)
                | (TaskStatus::AwaitingApproval, TaskStatus::Cancelled)
                | (TaskStatus::AwaitingApproval, TaskStatus::Blocked)
                | (TaskStatus::Approved, TaskStatus::Executing)
                | (TaskStatus::Approved, TaskStatus::Cancelled)
                | (TaskStatus::Executing, TaskStatus::Completed)
                | (TaskStatus::Executing, TaskStatus::Failed)
                | (TaskStatus::Executing, TaskStatus::Cancelled)
        );
        if !allowed {
            return Err(TaskError {
                code: "invalid_task_transition".into(),
                message: format!(
                    "Cannot transition task from {:?} to {:?}",
                    self.state.status, next
                ),
            });
        }

        self.state.status = next;
        Ok(())
    }

    pub fn fail(&mut self, code: impl Into<String>, message: impl Into<String>) {
        self.state.error = Some(TaskError {
            code: code.into(),
            message: message.into(),
        });
        let _ = self.transition_to(TaskStatus::Failed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(status: TaskStatus) -> Task {
        Task {
            task_id: "T0001".into(),
            intent: TaskIntent::Open,
            action: "OpenApplication".into(),
            target: TaskTarget::Application("Notepad".into()),
            entities: Vec::new(),
            parameters: BTreeMap::new(),
            dependencies: Vec::new(),
            confidence: 0.9,
            permission_level: PermissionLevel::LowRisk,
            confirmation_required: false,
            state: TaskState {
                status,
                error: None,
                execution_result: None,
            },
            order: 0,
        }
    }

    #[test]
    fn valid_state_transitions_succeed() {
        let mut task = task(TaskStatus::Planned);
        task.transition_to(TaskStatus::Validated).unwrap();
        task.transition_to(TaskStatus::Approved).unwrap();
        task.transition_to(TaskStatus::Executing).unwrap();
        task.transition_to(TaskStatus::Completed).unwrap();
        assert_eq!(task.state.status, TaskStatus::Completed);
    }

    #[test]
    fn invalid_state_transition_is_rejected() {
        let mut task = task(TaskStatus::Received);
        assert_eq!(
            task.transition_to(TaskStatus::Completed).unwrap_err().code,
            "invalid_task_transition"
        );
    }
}
