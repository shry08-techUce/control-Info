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
    AwaitingApproval,
    Approved,
    Executing,
    Completed,
    Failed,
    Cancelled,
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
