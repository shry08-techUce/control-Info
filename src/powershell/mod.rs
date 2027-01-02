pub mod application_registry;
pub mod command_generator;
pub mod command_validator;
pub mod executor;
pub mod intent_mapper;
pub mod knowledge;
pub mod models;
pub mod permission_checker;

use crate::security::validate_task;
use crate::system::application_discovery::{
    launch as launch_discovered, resolve as resolve_discovered,
};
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
            if application_registry::application_from_id(application).is_none() {
                let discovered = match resolve_discovered(application) {
                    Ok(Some(application)) => application,
                    Ok(None) => {
                        return ApprovedExecutionResult {
                            accepted: false,
                            code: "application_not_installed".into(),
                            message: format!(
                                "No installed application named '{application}' was found."
                            ),
                            execution: None,
                        };
                    }
                    Err(error) => {
                        return ApprovedExecutionResult {
                            accepted: false,
                            code: "application_discovery_failed".into(),
                            message: error,
                            execution: None,
                        };
                    }
                };
                let process_name = discovered.id.replace('\'', "''").replace('-', "");
                let script = format!(
                    "$processes=Get-Process -Name '{}' -ErrorAction SilentlyContinue; if(-not $processes) {{ throw 'Application is not running.' }}; $processes | Stop-Process -Force -ErrorAction Stop; Write-Output ('Closed {}')",
                    process_name,
                    discovered.display_name.replace('\'', "''")
                );
                return match executor::execute_command_with_timeout(
                    &script,
                    Duration::from_secs(30),
                ) {
                    output if output.success => ApprovedExecutionResult {
                        accepted: true,
                        code: "completed".into(),
                        message: output.stdout.trim().to_string(),
                        execution: Some(output),
                    },
                    output => ApprovedExecutionResult {
                        accepted: false,
                        code: "application_close_failed".into(),
                        message: if output.stderr.trim().is_empty() {
                            "Could not close the discovered application.".into()
                        } else {
                            output.stderr.clone()
                        },
                        execution: Some(output),
                    },
                };
            }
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
            if application_registry::application_from_id(application).is_none() {
                let discovered = match resolve_discovered(application) {
                    Ok(Some(application)) => application,
                    Ok(None) => {
                        return ApprovedExecutionResult {
                            accepted: false,
                            code: "application_not_installed".into(),
                            message: format!(
                                "No installed application named '{application}' was found."
                            ),
                            execution: None,
                        };
                    }
                    Err(error) => {
                        return ApprovedExecutionResult {
                            accepted: false,
                            code: "application_discovery_failed".into(),
                            message: error,
                            execution: None,
                        };
                    }
                };
                return match launch_discovered(&discovered) {
                    Ok(output) => ApprovedExecutionResult {
                        accepted: true,
                        code: "completed".into(),
                        message: output.trim().to_string(),
                        execution: Some(executor::ExecutionResult {
                            success: true,
                            stdout: output,
                            stderr: String::new(),
                            timed_out: false,
                            exit_code: Some(0),
                        }),
                    },
                    Err(error) => ApprovedExecutionResult {
                        accepted: false,
                        code: "application_launch_failed".into(),
                        message: error,
                        execution: None,
                    },
                };
            }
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
        TaskTarget::SystemResource(kind) if kind.to_lowercase().contains("time") => {
            models::Task::GetSystemTime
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
        models::Task::GetSystemTime => "Get-Date",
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
            if execution.stdout.trim().is_empty() {
                "PowerShell operation completed.".into()
            } else {
                execution.stdout.trim().to_string()
            }
        } else if !execution.stderr.trim().is_empty() {
            execution.stderr.clone()
        } else {
            format!(
                "PowerShell exited with code {:?} without stderr. stdout: {}",
                execution.exit_code,
                execution.stdout.trim()
            )
        },
        execution: Some(execution),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nlp::nlu::{NLUContext, process_nlu};
    use crate::task::models::{PermissionLevel, TaskIntent, TaskState, TaskStatus};
    use crate::task::{OrchestrationStatus, create_plan};
    use std::collections::BTreeMap;
    use std::time::{SystemTime, UNIX_EPOCH};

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
        assert!(
            matches!(
                result.code.as_str(),
                "application_not_allowlisted" | "application_not_installed"
            ),
            "{result:?}"
        );
        assert!(result.execution.is_none());
    }

    #[test]
    fn launch_command_is_built_from_allowlisted_executable() {
        let command =
            command_generator::generate_launch_command(&models::Application::Notepad, &[]);
        assert!(command.contains("Start-Process -FilePath 'notepad.exe'"));
        assert!(command.contains("-PassThru"));
        assert!(command.contains("Started notepad (PID"));
    }

    fn plan_for(text: &str) -> crate::task::ExecutionPlan {
        let nlu = process_nlu(
            text,
            crate::token::tokenize_text(text),
            &NLUContext::default(),
        );
        create_plan(text, &nlu.intents).expect("test command should produce a task plan")
    }

    fn audit_path(label: &str) -> std::path::PathBuf {
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        std::env::temp_dir().join(format!("og-{label}-{timestamp}.jsonl"))
    }

    #[cfg(windows)]
    #[test]
    fn system_time_runs_through_the_orchestrator_and_returns_local_time() {
        let path = audit_path("system-time");
        let mut orchestrator = crate::task::Orchestrator::new(&path);
        let result = orchestrator.execute_plan(plan_for("time"), false);
        let _ = std::fs::remove_file(path);
        assert_eq!(result.status, OrchestrationStatus::Completed);
        let task = result.task_results.first().expect("time task result");
        assert!(task.message.contains(':'));
        assert!(
            task.stdout
                .as_deref()
                .is_some_and(|value| !value.trim().is_empty())
        );
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn chrome_launch_can_be_verified_through_the_orchestrator() {
        if !std::env::var("OG_RUN_APP_INTEGRATION_TESTS")
            .is_ok_and(|value| matches!(value.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        {
            return;
        }
        let path = audit_path("chrome");
        let mut orchestrator = crate::task::Orchestrator::new(&path);
        let result = orchestrator.execute_plan(plan_for("open chrome"), false);
        let _ = std::fs::remove_file(path);
        assert_eq!(result.status, OrchestrationStatus::Completed, "{result:?}");
        assert!(
            result.task_results[0]
                .message
                .contains("Started chrome (PID")
        );
        assert!(
            result.task_results[0]
                .stdout
                .as_deref()
                .is_some_and(|value| value.contains("Started chrome (PID"))
        );
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn krita_launch_can_be_verified_through_the_orchestrator() {
        if !std::env::var("OG_RUN_APP_INTEGRATION_TESTS")
            .is_ok_and(|value| matches!(value.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        {
            return;
        }
        let path = audit_path("krita");
        let mut orchestrator = crate::task::Orchestrator::new(&path);
        let result = orchestrator.execute_plan(plan_for("open krita"), false);
        let _ = std::fs::remove_file(path);
        assert_eq!(result.status, OrchestrationStatus::Completed, "{result:?}");
        assert!(
            result.task_results[0]
                .message
                .contains("Started Krita (PID")
        );
        assert!(
            result.task_results[0]
                .stdout
                .as_deref()
                .is_some_and(|value| value.contains("Started Krita (PID"))
        );
    }
}
