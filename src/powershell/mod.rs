pub mod command_generator;
pub mod command_validator;
pub mod executor;
pub mod intent_mapper;
pub mod knowledge;
pub mod models;
pub mod permission_checker;

use crate::security::validate_task;
use crate::task::Task as OgTask;
use crate::task::TaskTarget;
use executor::ExecutionResult;
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApprovedExecutionResult {
    pub accepted: bool,
    pub code: String,
    pub message: String,
    pub execution: Option<ExecutionResult>,
}

pub fn execute_approved_task(task: &OgTask, approved: bool) -> ApprovedExecutionResult {
    let decision = validate_task(task, approved);
    if !decision.allowed {
        return ApprovedExecutionResult {
            accepted: false,
            code: decision.code,
            message: decision.message,
            execution: None,
        };
    }

    let powershell_task = match &task.target {
        TaskTarget::Application(application) => {
            let application = application.to_lowercase();
            let application = if application.contains("notepad") {
                models::Application::Notepad
            } else if application.contains("calculator") || application.contains("calc") {
                models::Application::Calculator
            } else if application.contains("paint") {
                models::Application::Paint
            } else if application.contains("chrome") {
                models::Application::Chrome
            } else if application.contains("firefox") {
                models::Application::Firefox
            } else if application.contains("edge") {
                models::Application::Edge
            } else {
                return ApprovedExecutionResult {
                    accepted: false,
                    code: "application_not_allowlisted".into(),
                    message: "This application is not in the allowlist.".into(),
                    execution: None,
                };
            };
            models::Task::LaunchApplication(application)
        }
        TaskTarget::Process => models::Task::GetSystemProcesses,
        _ => {
            return ApprovedExecutionResult {
                accepted: false,
                code: "operation_not_supported".into(),
                message: "This task type has no approved PowerShell implementation.".into(),
                execution: None,
            };
        }
    };

    if let Err(error) = command_validator::validate_command(&powershell_task) {
        return ApprovedExecutionResult {
            accepted: false,
            code: "command_validation_failed".into(),
            message: error,
            execution: None,
        };
    }
    if let Err(error) = permission_checker::check_permission(&powershell_task) {
        return ApprovedExecutionResult {
            accepted: false,
            code: "permission_denied".into(),
            message: error,
            execution: None,
        };
    }

    let script = command_generator::generate_command(&powershell_task);
    let knowledge_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("powershell")
        .join("knowledge");
    let required_command = match &powershell_task {
        models::Task::LaunchApplication(_) => "Start-Process",
        models::Task::GetSystemProcesses => "Get-Process",
    };
    match knowledge::validate_discovered_command(&knowledge_root, required_command) {
        Ok(true) => {}
        Ok(false) => {
            return ApprovedExecutionResult {
                accepted: false,
                code: "command_not_in_knowledge".into(),
                message: format!(
                    "Required command {required_command} was not found in the PowerShell knowledge registry."
                ),
                execution: None,
            };
        }
        Err(error) => {
            return ApprovedExecutionResult {
                accepted: false,
                code: "knowledge_unavailable".into(),
                message: error,
                execution: None,
            };
        }
    }
    let execution = executor::execute_command_with_timeout(&script, Duration::from_secs(30));
    ApprovedExecutionResult {
        accepted: execution.success,
        code: if execution.success {
            "completed".into()
        } else {
            "execution_failed".into()
        },
        message: if execution.success {
            "PowerShell operation completed.".into()
        } else {
            execution.stderr.clone()
        },
        execution: Some(execution),
    }
}
