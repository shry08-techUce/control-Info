use crate::process::ProcessingResult;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseStatus {
    TaskUnderstood,
    TaskPlanned,
    ApprovalRequested,
    TaskExecuting,
    TaskCompleted,
    TaskFailed,
    ClarificationRequired,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UserResponse {
    pub status: ResponseStatus,
    pub message: String,
    pub plan_id: Option<String>,
    pub task_count: usize,
}

pub struct ResponseEngine;

impl ResponseEngine {
    pub fn from_result(result: &ProcessingResult) -> UserResponse {
        if result.nlu.clarification_required {
            return UserResponse {
                status: ResponseStatus::ClarificationRequired,
                message: "OG needs more information before it can safely plan this request.".into(),
                plan_id: None,
                task_count: 0,
            };
        }
        if let Some(error) = &result.plan_error {
            return UserResponse {
                status: ResponseStatus::TaskFailed,
                message: format!("The request could not be planned: {}", error.message),
                plan_id: None,
                task_count: 0,
            };
        }
        if let Some(plan) = &result.plan {
            if plan.requires_approval {
                return UserResponse {
                    status: ResponseStatus::ApprovalRequested,
                    message: "This plan contains an operation that requires explicit approval."
                        .into(),
                    plan_id: Some(plan.plan_id.clone()),
                    task_count: plan.tasks.len(),
                };
            }
            return UserResponse {
                status: ResponseStatus::TaskPlanned,
                message: format!(
                    "OG understood the request and created a {}-step plan.",
                    plan.steps.len()
                ),
                plan_id: Some(plan.plan_id.clone()),
                task_count: plan.tasks.len(),
            };
        }
        UserResponse {
            status: ResponseStatus::TaskFailed,
            message: "OG could not produce a task plan.".into(),
            plan_id: None,
            task_count: 0,
        }
    }
}
