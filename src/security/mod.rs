use crate::task::models::{PermissionLevel, Task, TaskTarget};
use serde::{Deserialize, Serialize};
use std::path::Component;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecurityDecision {
    pub allowed: bool,
    pub requires_confirmation: bool,
    pub code: String,
    pub message: String,
}

pub fn validate_task(task: &Task, approved_destructive: bool) -> SecurityDecision {
    if matches!(task.permission_level, PermissionLevel::Privileged) {
        return SecurityDecision {
            allowed: false,
            requires_confirmation: true,
            code: "privileged_not_allowed".into(),
            message: "Privileged operations are not permitted in this pipeline.".into(),
        };
    }

    if matches!(task.permission_level, PermissionLevel::Destructive) {
        if !approved_destructive {
            return SecurityDecision {
                allowed: false,
                requires_confirmation: true,
                code: "approval_required".into(),
                message: "This destructive operation requires explicit approval.".into(),
            };
        }
        let target_text = task_target_text(&task.target);
        if target_text.is_empty() || is_broad_destructive_target(&target_text) {
            return SecurityDecision {
                allowed: false,
                requires_confirmation: true,
                code: "unsafe_target".into(),
                message: "The target is too broad or unresolved for destructive execution.".into(),
            };
        }
    }

    if let TaskTarget::FilePath(path) = &task.target
        && !valid_windows_path(path)
    {
        return SecurityDecision {
            allowed: false,
            requires_confirmation: false,
            code: "invalid_path".into(),
            message: "The supplied Windows path is invalid or unsafe.".into(),
        };
    }

    SecurityDecision {
        allowed: true,
        requires_confirmation: task.confirmation_required,
        code: "validated".into(),
        message: "The operation passed validation and is in the allowlist/approval boundary."
            .into(),
    }
}

fn task_target_text(target: &TaskTarget) -> String {
    match target {
        TaskTarget::File(value) | TaskTarget::FilePath(value) | TaskTarget::Folder(value) => {
            value.clone()
        }
        TaskTarget::Application(value)
        | TaskTarget::Reminder(value)
        | TaskTarget::Website(value)
        | TaskTarget::SystemResource(value) => value.clone(),
        _ => String::new(),
    }
}

fn is_broad_destructive_target(target: &str) -> bool {
    let lower = target.to_lowercase();
    ["all files", "computer", "*", "c:\\", "c:/"]
        .iter()
        .any(|value| lower.contains(value))
}

pub fn valid_windows_path(path: &str) -> bool {
    if path.contains('\0') || path.trim().is_empty() {
        return false;
    }
    if path.len() >= 3 {
        let bytes = path.as_bytes();
        if bytes[1] == b':' && matches!(bytes[2], b'\\' | b'/') {
            let parsed = std::path::Path::new(path);
            return parsed.components().all(|component| {
                matches!(
                    component,
                    Component::Prefix(_) | Component::RootDir | Component::Normal(_)
                )
            });
        }
    }
    path.starts_with("\\\\") && path.len() > 3
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::task::models::{Task, TaskIntent, TaskState, TaskStatus};
    use std::collections::BTreeMap;

    fn task(target: TaskTarget, permission_level: PermissionLevel) -> Task {
        Task {
            task_id: "T0001".into(),
            intent: TaskIntent::Delete,
            action: "DeleteFile".into(),
            target,
            entities: Vec::new(),
            parameters: BTreeMap::new(),
            dependencies: Vec::new(),
            confidence: 0.9,
            permission_level,
            confirmation_required: permission_level == PermissionLevel::Destructive,
            state: TaskState {
                status: TaskStatus::AwaitingApproval,
                error: None,
                execution_result: None,
            },
            order: 0,
        }
    }

    #[test]
    fn broad_destructive_request_is_refused_even_with_approval_flag() {
        let task = task(
            TaskTarget::Folder("all files on my computer".into()),
            PermissionLevel::Destructive,
        );
        let decision = validate_task(&task, true);
        assert!(!decision.allowed);
        assert_eq!(decision.code, "unsafe_target");
    }

    #[test]
    fn narrow_destructive_request_requires_approval() {
        let task = task(
            TaskTarget::File("report.pdf".into()),
            PermissionLevel::Destructive,
        );
        let decision = validate_task(&task, false);
        assert!(!decision.allowed);
        assert_eq!(decision.code, "approval_required");
    }

    #[test]
    fn valid_windows_path_is_allowed() {
        assert!(valid_windows_path(r"D:\Documents"));
        assert!(!valid_windows_path("invalid path"));
    }
}
