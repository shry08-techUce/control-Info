use crate::integrations::adapters::BrowserAdapter;
use crate::integrations::adapters::ReminderAdapter;
use crate::integrations::browser::ControlledBrowserAdapter;
use crate::integrations::reminders::{LocalReminderAdapter, parse_due_ms};
use crate::powershell::execute_approved_task;
use crate::security::validate_task;
use crate::system::application_discovery::{
    bounded_batch, discover_installed, launch as launch_discovered,
};
use crate::task::{ExecutionPlan, TaskStatus};
use serde::{Deserialize, Serialize};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrchestrationStatus {
    Completed,
    Partial,
    Failed,
    AwaitingApproval,
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrchestrationResult {
    pub status: OrchestrationStatus,
    pub plan_id: String,
    pub task_results: Vec<TaskExecutionResult>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskExecutionResult {
    pub task_id: String,
    pub status: TaskStatus,
    pub code: String,
    pub message: String,
    pub stdout: Option<String>,
    pub stderr: Option<String>,
    pub timed_out: bool,
}

#[derive(Debug, Clone)]
pub struct Orchestrator {
    audit_path: PathBuf,
}

impl Orchestrator {
    pub fn new(audit_path: impl Into<PathBuf>) -> Self {
        Self {
            audit_path: audit_path.into(),
        }
    }

    pub fn execute_plan(&mut self, mut plan: ExecutionPlan, approved: bool) -> OrchestrationResult {
        let mut results: Vec<TaskExecutionResult> = Vec::new();
        let mut completed = 0;
        let mut failed = 0;
        let mut awaiting = 0;

        for task in &mut plan.tasks {
            let prior = task.dependencies.iter().any(|dependency| {
                results
                    .iter()
                    .find(|result| result.task_id == *dependency)
                    .is_none_or(|result| result.status != TaskStatus::Completed)
            });
            if prior {
                let _ = task.transition_to(TaskStatus::Blocked);
                failed += 1;
                let result = TaskExecutionResult {
                    task_id: task.task_id.clone(),
                    status: TaskStatus::Blocked,
                    code: "dependency_failed".into(),
                    message: "A required dependency did not complete.".into(),
                    stdout: None,
                    stderr: None,
                    timed_out: false,
                };
                self.record_event("task_blocked", &result);
                results.push(result);
                continue;
            }

            if task.confirmation_required && !approved {
                let _ = task.transition_to(TaskStatus::AwaitingApproval);
                awaiting += 1;
                let result = TaskExecutionResult {
                    task_id: task.task_id.clone(),
                    status: TaskStatus::AwaitingApproval,
                    code: "approval_required".into(),
                    message: "Explicit approval is required before this task may execute.".into(),
                    stdout: None,
                    stderr: None,
                    timed_out: false,
                };
                self.record_event("approval_required", &result);
                results.push(result);
                continue;
            }

            let decision = validate_task(task, approved);
            if !decision.allowed {
                let _ = task.transition_to(TaskStatus::Blocked);
                failed += 1;
                let result = TaskExecutionResult {
                    task_id: task.task_id.clone(),
                    status: TaskStatus::Blocked,
                    code: decision.code,
                    message: decision.message,
                    stdout: None,
                    stderr: None,
                    timed_out: false,
                };
                self.record_event("security_rejected", &result);
                results.push(result);
                continue;
            }

            if matches!(
                task.action.as_str(),
                "CreateReminder"
                    | "ListReminders"
                    | "DeleteReminder"
                    | "ListApplications"
                    | "LaunchAllApplications"
                    | "SearchWeb"
                    | "NavigateWebsite"
                    | "OpenWebsite"
            ) {
                let _ = task.transition_to(TaskStatus::Validated);
                let _ = task.transition_to(TaskStatus::Approved);
                let _ = task.transition_to(TaskStatus::Executing);
                let audit_dir = self.audit_path.parent().unwrap_or(Path::new("."));
                let reminder_path = audit_dir.join("og_reminders.json");
                let reminder_result: Result<(bool, String, Option<String>), String> =
                    match LocalReminderAdapter::open(&reminder_path) {
                        Ok(mut adapter) => match task.action.as_str() {
                            "CreateReminder" => {
                                let title = task
                                    .parameters
                                    .get("reminder")
                                    .cloned()
                                    .unwrap_or_else(|| "Reminder".into());
                                let due_text =
                                    task.parameters.get("due").cloned().unwrap_or_default();
                                match parse_due_ms(&due_text) {
                                    Some(due_ms) => adapter
                                        .create(&title, due_ms)
                                        .map(|id| (true, format!("Reminder created: {id}"), None)),
                                    None => Ok((
                                        false,
                                        "Ambiguous or unsupported reminder date and time.".into(),
                                        None,
                                    )),
                                }
                            }
                            "ListReminders" => adapter.list().map(|items| {
                                let message = if items.is_empty() {
                                    "No reminders saved.".into()
                                } else {
                                    items.join("\n")
                                };
                                (true, message, None)
                            }),
                            "DeleteReminder" => {
                                let id =
                                    task.parameters.get("reminder").cloned().unwrap_or_default();
                                adapter
                                    .delete(&id)
                                    .map(|_| (true, format!("Reminder {} deleted.", id), None))
                            }
                            "ListApplications" => match discover_installed(100) {
                                Ok(applications) => {
                                    let names = applications
                                        .iter()
                                        .map(|application| application.display_name.clone())
                                        .collect::<Vec<_>>();
                                    Ok((
                                        true,
                                        if names.is_empty() {
                                            "No installed applications were discovered.".into()
                                        } else {
                                            names.join("\n")
                                        },
                                        None,
                                    ))
                                }
                                Err(error) => Ok((false, error, None)),
                            },
                            "LaunchAllApplications" => match discover_installed(100) {
                                Ok(applications) => {
                                    let batch = bounded_batch(&applications, 10);
                                    let mut launched = Vec::new();
                                    let mut failures = Vec::new();
                                    for application in batch {
                                        match launch_discovered(application) {
                                            Ok(output) => launched.push(output),
                                            Err(error) => failures.push(format!(
                                                "{}: {}",
                                                application.display_name, error
                                            )),
                                        }
                                    }
                                    let mut message = format!(
                                        "Launched {} of {} discovered applications.",
                                        launched.len(),
                                        batch.len()
                                    );
                                    if !failures.is_empty() {
                                        message.push_str("\nFailures:\n");
                                        message.push_str(&failures.join("\n"));
                                    }
                                    Ok((!launched.is_empty() || batch.is_empty(), message, None))
                                }
                                Err(error) => Ok((false, error, None)),
                            },
                            "SearchWeb" => {
                                let query = task
                                    .parameters
                                    .get("search_query")
                                    .cloned()
                                    .unwrap_or_else(|| {
                                        task.parameters.values().next().cloned().unwrap_or_default()
                                    });
                                ControlledBrowserAdapter::default()
                                    .search(&query)
                                    .map(|output| (true, output, None))
                            }
                            "NavigateWebsite" | "OpenWebsite" => {
                                let target = match &task.target {
                                    crate::task::TaskTarget::Website(url) => url.clone(),
                                    _ => String::new(),
                                };
                                ControlledBrowserAdapter::default()
                                    .open(&target)
                                    .map(|output| (true, output, None))
                            }
                            _ => Ok((false, "Unsupported reminder operation.".into(), None)),
                        },
                        Err(error) => Ok((false, error, None)),
                    };
                let (success, message, _captured) =
                    reminder_result.unwrap_or((false, "Reminder operation failed.".into(), None));
                let status = if success {
                    let _ = task.transition_to(TaskStatus::Completed);
                    completed += 1;
                    TaskStatus::Completed
                } else {
                    let _ = task.transition_to(TaskStatus::Failed);
                    failed += 1;
                    TaskStatus::Failed
                };
                let result = TaskExecutionResult {
                    task_id: task.task_id.clone(),
                    status,
                    code: if success {
                        "completed".into()
                    } else {
                        "reminder_failed".into()
                    },
                    message,
                    stdout: None,
                    stderr: None,
                    timed_out: false,
                };
                self.record_event("task_result", &result);
                results.push(result);
                continue;
            }

            let _ = task.transition_to(TaskStatus::Validated);
            let _ = task.transition_to(TaskStatus::Approved);
            let _ = task.transition_to(TaskStatus::Executing);
            self.record_event(
                "task_executing",
                &TaskExecutionResult {
                    task_id: task.task_id.clone(),
                    status: TaskStatus::Executing,
                    code: "executing".into(),
                    message: "Approved task started.".into(),
                    stdout: None,
                    stderr: None,
                    timed_out: false,
                },
            );

            let mut execution = execute_approved_task(task, approved);
            if execution
                .execution
                .as_ref()
                .is_some_and(|output| output.timed_out)
            {
                let retry_allowed = matches!(
                    task.action.as_str(),
                    "LaunchApplication"
                        | "GetSystemTime"
                        | "GetSystemInformation"
                        | "GetSystemProcesses"
                        | "GetCpuUsage"
                        | "GetMemoryUsage"
                        | "GetDiskUsage"
                        | "GetNetworkInformation"
                );
                if retry_allowed {
                    execution = execute_approved_task(task, approved);
                }
            }
            let task_result = match execution.execution {
                Some(output) => {
                    if execution.accepted {
                        let _ = task.transition_to(TaskStatus::Completed);
                        completed += 1;
                        TaskExecutionResult {
                            task_id: task.task_id.clone(),
                            status: TaskStatus::Completed,
                            code: "completed".into(),
                            message: if execution.message.trim().is_empty() {
                                "The operation completed successfully.".into()
                            } else {
                                execution.message.clone()
                            },
                            stdout: Some(output.stdout),
                            stderr: Some(output.stderr),
                            timed_out: output.timed_out,
                        }
                    } else {
                        let _ = task.transition_to(TaskStatus::Failed);
                        failed += 1;
                        TaskExecutionResult {
                            task_id: task.task_id.clone(),
                            status: TaskStatus::Failed,
                            code: execution.code,
                            message: execution.message,
                            stdout: Some(output.stdout),
                            stderr: Some(output.stderr),
                            timed_out: output.timed_out,
                        }
                    }
                }
                None => {
                    let _ = task.transition_to(TaskStatus::Failed);
                    failed += 1;
                    TaskExecutionResult {
                        task_id: task.task_id.clone(),
                        status: TaskStatus::Failed,
                        code: execution.code,
                        message: execution.message,
                        stdout: None,
                        stderr: None,
                        timed_out: false,
                    }
                }
            };
            self.record_event("task_result", &task_result);
            results.push(task_result);
        }

        let status = if awaiting > 0 && completed == 0 {
            OrchestrationStatus::AwaitingApproval
        } else if failed > 0 && completed > 0 {
            OrchestrationStatus::Partial
        } else if failed > 0 {
            OrchestrationStatus::Failed
        } else {
            OrchestrationStatus::Completed
        };
        OrchestrationResult {
            status,
            plan_id: plan.plan_id,
            task_results: results,
        }
    }

    fn record_event(&self, event: &str, result: &TaskExecutionResult) {
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let record = serde_json::json!({
            "timestamp_ms": timestamp,
            "event": event,
            "task": result
        });
        if let Some(parent) = self.audit_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut file = match OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.audit_path)
        {
            Ok(file) => file,
            Err(_) => return,
        };
        let _ = writeln!(file, "{}", record);
    }

    pub fn audit_path(&self) -> &Path {
        &self.audit_path
    }
}
