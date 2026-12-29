pub mod application_registry;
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
        TaskTarget::Application(application)
            if matches!(task.intent, crate::task::TaskIntent::Close) =>
        {
            let application = match application_registry::application_from_id(application) {
                Some(application) => application,
                None => {
                    return ApprovedExecutionResult {
                        accepted: false,
                        code: "application_not_allowlisted".into(),
                        message: "This application is not in the allowlist.".into(),
                        execution: None,
                    };
                }
            };
            models::Task::CloseApplication(application)
        }
        TaskTarget::Application(application) => {
            let application = match application_registry::application_from_id(application) {
                Some(application) => application,
                None => {
                    return ApprovedExecutionResult {
                        accepted: false,
                        code: "application_not_allowlisted".into(),
                        message: "This application is not in the allowlist.".into(),
                        execution: None,
                    };
                }
            };
            let launch_arguments = task
                .parameters
                .get("arguments")
                .map(|arguments| arguments.split_whitespace().collect::<Vec<_>>())
                .unwrap_or_default();
            if let Err(error) =
                application_registry::validate_launch_arguments(application.id(), &launch_arguments)
            {
                return ApprovedExecutionResult {
                    accepted: false,
                    code: "invalid_launch_argument".into(),
                    message: error,
                    execution: None,
                };
            }
            models::Task::LaunchApplication(application)
        }
        TaskTarget::Process => models::Task::GetSystemProcesses,
        TaskTarget::SystemResource(kind) if kind.to_lowercase().contains("cpu") => {
            models::Task::GetCpuUsage
        }
        TaskTarget::SystemResource(kind) if kind.to_lowercase().contains("memory") => {
            models::Task::GetMemoryUsage
        }
        TaskTarget::SystemResource(kind) if kind.to_lowercase().contains("disk") => {
            models::Task::GetDiskUsage
        }
        TaskTarget::SystemResource(kind) if kind.to_lowercase().contains("network") => {
            models::Task::GetNetworkInformation
        }
        TaskTarget::SystemResource(_) => models::Task::GetSystemInformation,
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

    let script = match &powershell_task {
        models::Task::LaunchApplication(application) => {
            let launch_arguments = task
                .parameters
                .get("arguments")
                .map(|arguments| arguments.split_whitespace().collect::<Vec<_>>())
                .unwrap_or_default();
            command_generator::generate_launch_command(application, &launch_arguments)
        }
        _ => command_generator::generate_command(&powershell_task),
    };
    let knowledge_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("powershell")
        .join("knowledge");
    let required_command = match &powershell_task {
        models::Task::LaunchApplication(_) => "Start-Process",
        models::Task::GetSystemProcesses => "Get-Process",
        models::Task::CloseApplication(_) => "Stop-Process",
        models::Task::GetSystemInformation
        | models::Task::GetCpuUsage
        | models::Task::GetMemoryUsage
        | models::Task::GetDiskUsage
        | models::Task::GetNetworkInformation => "Get-CimInstance",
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::task::models::{PermissionLevel, TaskIntent, TaskState, TaskStatus};
    use std::collections::BTreeMap;

    fn application_task(application: &str) -> OgTask {
        OgTask {
            task_id: "T0001".into(),
            intent: TaskIntent::Launch,
            action: "LaunchApplication".into(),
            target: TaskTarget::Application(application.into()),
            entities: Vec::new(),
            parameters: BTreeMap::new(),
            dependencies: Vec::new(),
            confidence: 1.0,
            permission_level: PermissionLevel::LowRisk,
            confirmation_required: false,
            state: TaskState {
                status: TaskStatus::Validated,
                error: None,
                execution_result: None,
            },
            order: 0,
        }
    }

    #[test]
    fn unsupported_executable_is_rejected_before_execution() {
        let task = application_task("malicious.exe");
        let result = execute_approved_task(&task, true);
        assert!(!result.accepted);
        assert_eq!(result.code, "application_not_allowlisted");
        assert!(result.execution.is_none());
    }

    #[test]
    fn launch_command_is_built_from_allowlisted_executable() {
        let command =
            command_generator::generate_launch_command(&models::Application::Notepad, &[]);
        assert_eq!(command, "Start-Process -FilePath 'notepad.exe'");
    }
}
