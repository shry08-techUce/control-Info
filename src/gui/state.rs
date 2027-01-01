#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreStatus {
    Idle,
    Processing,
    Executing,
    WaitingForApproval,
    Completed,
    Failed,
    Offline,
}

impl CoreStatus {
    pub fn greeting(self) -> &'static str {
        match self {
            Self::Idle => "Hello",
            Self::Processing => "Understanding your command...",
            Self::Executing => "Executing task...",
            Self::WaitingForApproval => "Approval required",
            Self::Completed => "Task completed",
            Self::Failed => "Execution failed",
            Self::Offline => "OG is offline",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "IDLE",
            Self::Processing => "PROCESSING",
            Self::Executing => "EXECUTING",
            Self::WaitingForApproval => "WAITING_FOR_APPROVAL",
            Self::Completed => "COMPLETED",
            Self::Failed => "FAILED",
            Self::Offline => "OFFLINE",
        }
    }
}
