use crate::nlp::nlu::{IntentAction, IntentArgument, IntentResult};
use crate::task::models::{PermissionLevel, Task, TaskIntent, TaskState, TaskStatus, TaskTarget};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanError {
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanStep {
    pub order: usize,
    pub description: String,
    pub task_id: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub plan_id: String,
    pub steps: Vec<PlanStep>,
    pub tasks: Vec<Task>,
    pub requires_approval: bool,
}

fn action_to_intent(action: &IntentAction) -> TaskIntent {
    match action {
        IntentAction::OpenApplication
        | IntentAction::OpenFile
        | IntentAction::OpenFolder
        | IntentAction::OpenWebsite => TaskIntent::Open,
        IntentAction::CreateReminder => TaskIntent::Create,
        IntentAction::ListReminders => TaskIntent::Read,
        IntentAction::DeleteReminder => TaskIntent::Delete,
        IntentAction::ListApplications => TaskIntent::Read,
        IntentAction::LaunchAllApplications => TaskIntent::Launch,
        IntentAction::CloseApplication | IntentAction::CloseTab => TaskIntent::Close,
        IntentAction::LaunchApplication => TaskIntent::Launch,
        IntentAction::CreateFile | IntentAction::CreateFolder => TaskIntent::Create,
        IntentAction::DeleteFile | IntentAction::DeleteFolder => TaskIntent::Delete,
        IntentAction::RenameFile => TaskIntent::Rename,
        IntentAction::MoveFile => TaskIntent::Move,
        IntentAction::CopyFile => TaskIntent::Copy,
        IntentAction::SearchFile | IntentAction::SearchFolder | IntentAction::SearchWeb => {
            TaskIntent::Search
        }
        IntentAction::ReadFile => TaskIntent::Read,
        IntentAction::GetSystemProcesses
        | IntentAction::GetCPUUsage
        | IntentAction::GetMemoryUsage
        | IntentAction::GetDiskUsage
        | IntentAction::GetNetworkInformation
        | IntentAction::GetSystemTime
        | IntentAction::GetSystemInformation => TaskIntent::Monitor,
        IntentAction::CancelAction => TaskIntent::Cancel,
        IntentAction::StopTask => TaskIntent::Cancel,
        IntentAction::ConfirmAction => TaskIntent::Confirm,
        IntentAction::RejectAction => TaskIntent::Reject,
        IntentAction::ExplainTopic => TaskIntent::Explain,
        IntentAction::SummarizeContent => TaskIntent::Summarize,
        IntentAction::CompareItems => TaskIntent::Compare,
        _ => TaskIntent::Unknown,
    }
}

fn argument_value(arguments: &[IntentArgument], name: &str) -> Option<String> {
    arguments
        .iter()
        .find(|argument| argument.name == name)
        .and_then(|argument| argument.value.clone())
}

fn target(action: &IntentAction, arguments: &[IntentArgument]) -> TaskTarget {
    if let Some(application) = argument_value(arguments, "application") {
        return TaskTarget::Application(application);
    }
    if let Some(reminder) = argument_value(arguments, "reminder") {
        return TaskTarget::Reminder(reminder);
    }
    if let Some(website) = argument_value(arguments, "website") {
        return TaskTarget::Website(website);
    }
    if let Some(destination) = argument_value(arguments, "destination") {
        return TaskTarget::Folder(destination);
    }
    if let Some(location) = argument_value(arguments, "location") {
        return TaskTarget::Folder(location);
    }
    if let Some(folder_name) = argument_value(arguments, "folder_name") {
        return TaskTarget::Folder(folder_name);
    }
    if let Some(source) = argument_value(arguments, "source") {
        return if source.contains('.') {
            TaskTarget::File(source)
        } else {
            TaskTarget::FilePath(source)
        };
    }
    if argument_value(arguments, "search_query").is_some() {
        return TaskTarget::Unknown;
    }
    match action {
        IntentAction::GetSystemProcesses => TaskTarget::Process,
        IntentAction::GetCPUUsage
        | IntentAction::GetMemoryUsage
        | IntentAction::GetDiskUsage
        | IntentAction::GetNetworkInformation
        | IntentAction::GetSystemTime => TaskTarget::SystemResource(action.as_str().to_string()),
        _ => TaskTarget::Unknown,
    }
}

pub fn create_plan(
    original_text: &str,
    intents: &[IntentResult],
) -> Result<ExecutionPlan, PlanError> {
    if original_text.trim().is_empty() {
        return Err(PlanError {
            code: "empty_request".into(),
            message: "Cannot plan an empty request.".into(),
        });
    }
    if intents.is_empty() {
        return Err(PlanError {
            code: "unsupported_request".into(),
            message: "No supported intent could be understood.".into(),
        });
    }

    let mut tasks = Vec::new();
    let mut steps = Vec::new();
    let mut prior_task_id: Option<String> = None;

    for (index, intent) in intents.iter().enumerate() {
        if intent.negated {
            continue;
        }
        if matches!(
            intent.status,
            crate::nlp::nlu::IntentStatus::Ambiguous
                | crate::nlp::nlu::IntentStatus::Incomplete
                | crate::nlp::nlu::IntentStatus::NeedsClarification
        ) {
            return Err(PlanError {
                code: "clarification_required".into(),
                message: "The request is ambiguous or incomplete and requires clarification."
                    .into(),
            });
        }

        let destructive = matches!(
            intent.action,
            IntentAction::DeleteFile | IntentAction::DeleteFolder | IntentAction::DeleteReminder
        );
        let confirmation_required = destructive
            || matches!(intent.action, IntentAction::LaunchAllApplications)
            || matches!(
                intent.action,
                IntentAction::CreateFile
                    | IntentAction::CreateFolder
                    | IntentAction::RenameFile
                    | IntentAction::MoveFile
                    | IntentAction::CopyFile
            );
        let permission_level = if destructive {
            PermissionLevel::Destructive
        } else if matches!(
            intent.action,
            IntentAction::GetSystemInformation
                | IntentAction::GetSystemProcesses
                | IntentAction::GetCPUUsage
                | IntentAction::GetMemoryUsage
                | IntentAction::GetDiskUsage
                | IntentAction::GetNetworkInformation
                | IntentAction::GetSystemTime
        ) {
            PermissionLevel::ReadOnly
        } else if matches!(intent.action, IntentAction::ListReminders) {
            PermissionLevel::ReadOnly
        } else {
            PermissionLevel::LowRisk
        };
        let mut parameters = BTreeMap::new();
        for argument in &intent.arguments {
            if let Some(value) = &argument.value {
                parameters.insert(argument.name.clone(), value.clone());
            }
        }
        let task_id = format!("T{:04}", index + 1);
        let task = Task {
            task_id: task_id.clone(),
            intent: action_to_intent(&intent.action),
            action: intent.action.as_str().to_string(),
            target: target(&intent.action, &intent.arguments),
            entities: intent.entities.clone(),
            parameters,
            dependencies: prior_task_id.clone().into_iter().collect(),
            confidence: intent.confidence.clamp(0.0, 1.0),
            permission_level,
            confirmation_required,
            state: TaskState {
                status: if confirmation_required {
                    TaskStatus::AwaitingApproval
                } else {
                    TaskStatus::Planned
                },
                error: None,
                execution_result: None,
            },
            order: index,
        };
        steps.push(PlanStep {
            order: index,
            description: format!(
                "{} {}",
                intent.action.as_str(),
                target_description(&task.target)
            ),
            task_id: task_id.clone(),
        });
        prior_task_id = Some(task_id);
        tasks.push(task);
    }

    let requires_approval = tasks.iter().any(|task| task.confirmation_required);
    Ok(ExecutionPlan {
        plan_id: format!(
            "P{:016x}",
            original_text.as_bytes().iter().fold(0u64, |hash, byte| hash
                .wrapping_mul(33)
                .wrapping_add(*byte as u64))
        ),
        steps,
        tasks,
        requires_approval,
    })
}

fn target_description(target: &TaskTarget) -> String {
    match target {
        TaskTarget::Application(value) => format!("application {value}"),
        TaskTarget::Reminder(value) => format!("reminder {value}"),
        TaskTarget::Website(value) => format!("website {value}"),
        TaskTarget::Folder(value) => format!("folder {value}"),
        TaskTarget::File(value) => format!("file {value}"),
        TaskTarget::FilePath(value) => format!("path {value}"),
        TaskTarget::SystemResource(value) => format!("system resource {value}"),
        TaskTarget::Process => "running processes".to_string(),
        TaskTarget::Unknown => "the requested target".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nlp::nlu::{IntentAction, IntentArgument, IntentStatus};

    fn intent(action: IntentAction) -> IntentResult {
        IntentResult {
            intent_id: "I1-1".into(),
            intent_type: action.intent_type(),
            action,
            confidence: 0.9,
            original_text: "test".into(),
            sentence_index: 0,
            clause_index: 0,
            entities: Vec::new(),
            arguments: Vec::new(),
            negated: false,
            status: IntentStatus::Identified,
        }
    }

    #[test]
    fn creates_dependent_application_plan() {
        let mut open = intent(IntentAction::OpenApplication);
        open.arguments.push(IntentArgument {
            name: "application".into(),
            value: Some("Chrome".into()),
            supplied: true,
            inferred: false,
        });
        let plan = create_plan("Open Chrome", &[open]).expect("plan should be created");
        assert_eq!(plan.tasks.len(), 1);
        assert_eq!(
            plan.tasks[0].target,
            TaskTarget::Application("Chrome".into())
        );
        assert_eq!(plan.tasks[0].state.status, TaskStatus::Planned);
    }

    #[test]
    fn destructive_plan_requires_approval() {
        let delete = intent(IntentAction::DeleteFile);
        let plan = create_plan("Delete report.pdf", &[delete]).expect("plan should be created");
        assert!(plan.requires_approval);
        assert_eq!(plan.tasks[0].permission_level, PermissionLevel::Destructive);
        assert_eq!(plan.tasks[0].state.status, TaskStatus::AwaitingApproval);
    }

    #[test]
    fn ambiguous_plan_is_blocked() {
        let mut intent = intent(IntentAction::OpenApplication);
        intent.status = IntentStatus::Ambiguous;
        let error =
            create_plan("Open Chrome and Firefox", &[intent]).expect_err("plan should be blocked");
        assert_eq!(error.code, "clarification_required");
    }

    #[test]
    fn create_folder_requires_approval() {
        let mut create = intent(IntentAction::CreateFolder);
        create.arguments.push(IntentArgument {
            name: "folder_name".into(),
            value: Some("AI Projects".into()),
            supplied: true,
            inferred: false,
        });
        let plan = create_plan("Create a folder named AI Projects", &[create])
            .expect("plan should be created");
        assert!(plan.requires_approval);
        assert_eq!(
            plan.tasks[0].target,
            TaskTarget::Folder("AI Projects".into())
        );
    }
}
