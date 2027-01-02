use crate::nlp::nlu::NLUResult;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkingContext {
    pub current_command: Option<String>,
    pub current_intent: Option<String>,
    pub active_application: Option<String>,
    pub pending_operation: Option<String>,
}

impl Default for WorkingContext {
    fn default() -> Self {
        Self {
            current_command: None,
            current_intent: None,
            active_application: None,
            pending_operation: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversationTurn {
    pub text: String,
    pub timestamp_ms: u64,
    pub intent: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskContext {
    pub task_id: Option<String>,
    pub state: Option<String>,
    pub completed: Vec<String>,
    pub failed: Vec<String>,
    pub pending_approvals: Vec<String>,
}

impl Default for TaskContext {
    fn default() -> Self {
        Self {
            task_id: None,
            state: None,
            completed: Vec::new(),
            failed: Vec::new(),
            pending_approvals: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersistentPreferences {
    pub application_aliases: std::collections::BTreeMap<String, String>,
    pub frequently_used_applications: Vec<String>,
    pub approved_workflows: Vec<String>,
}

impl Default for PersistentPreferences {
    fn default() -> Self {
        Self {
            application_aliases: std::collections::BTreeMap::new(),
            frequently_used_applications: Vec::new(),
            approved_workflows: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReminderContext {
    pub first_search_result: Option<String>,
    pub last_search_query: Option<String>,
}

impl Default for ReminderContext {
    fn default() -> Self {
        Self {
            first_search_result: None,
            last_search_query: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FourLayerContext {
    pub working: WorkingContext,
    pub conversation: VecDeque<ConversationTurn>,
    pub task: TaskContext,
    pub persistent: PersistentPreferences,
    pub reminder: ReminderContext,
}

impl Default for FourLayerContext {
    fn default() -> Self {
        Self {
            working: WorkingContext::default(),
            conversation: VecDeque::new(),
            task: TaskContext::default(),
            persistent: PersistentPreferences::default(),
            reminder: ReminderContext::default(),
        }
    }
}

pub struct ContextStore {
    path: PathBuf,
    context: FourLayerContext,
    timeout: Duration,
    last_update_ms: u64,
}

impl ContextStore {
    pub fn open(path: impl AsRef<Path>, timeout: Duration) -> Self {
        let path = path.as_ref().to_path_buf();
        let context = fs::read_to_string(&path)
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default();
        Self {
            path,
            context,
            timeout,
            last_update_ms: now_ms(),
        }
    }

    pub fn update_from_nlu(&mut self, nlu: &NLUResult) {
        self.expire_working_context();
        self.context.working.current_command = Some(nlu.original_text.clone());
        self.context.working.current_intent = nlu
            .intents
            .first()
            .map(|intent| intent.action.as_str().to_string());
        self.context.working.active_application = nlu.entities.iter().rev().find_map(|entity| {
            matches!(entity.entity_type, crate::nlp::nlu::EntityType::Application)
                .then(|| entity.normalized.clone())
        });
        self.context.conversation.push_back(ConversationTurn {
            text: nlu.original_text.clone(),
            timestamp_ms: now_ms(),
            intent: self.context.working.current_intent.clone(),
        });
        while self.context.conversation.len() > 20 {
            self.context.conversation.pop_front();
        }
        self.last_update_ms = now_ms();
        let _ = self.persist();
    }

    pub fn record_task_result(&mut self, task_id: &str, completed: bool) {
        self.context.task.task_id = Some(task_id.to_string());
        if completed {
            self.context.task.completed.push(task_id.to_string());
        } else {
            self.context.task.failed.push(task_id.to_string());
        }
        let _ = self.persist();
    }

    pub fn approve_application_alias(&mut self, alias: &str, application: &str) {
        self.context
            .persistent
            .application_aliases
            .insert(alias.to_ascii_lowercase(), application.to_string());
        if !self
            .context
            .persistent
            .frequently_used_applications
            .contains(&application.to_string())
        {
            self.context
                .persistent
                .frequently_used_applications
                .push(application.to_string());
        }
        let _ = self.persist();
    }

    pub fn clear_sensitive_conversation(&mut self) {
        self.context.conversation.clear();
        self.context.working.pending_operation = None;
        let _ = self.persist();
    }

    pub fn snapshot(&mut self) -> FourLayerContext {
        self.expire_working_context();
        self.context.clone()
    }

    pub fn persist(&self) -> Result<(), String> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
        let json =
            serde_json::to_string_pretty(&self.context).map_err(|error| error.to_string())?;
        fs::write(&self.path, json).map_err(|error| error.to_string())
    }

    fn expire_working_context(&mut self) {
        let elapsed_ms = now_ms().saturating_sub(self.last_update_ms);
        if elapsed_ms >= self.timeout.as_millis().try_into().unwrap_or(u64::MAX) {
            self.context.working = WorkingContext::default();
            self.context.conversation.clear();
            self.context.reminder = ReminderContext::default();
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .try_into()
        .unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, UNIX_EPOCH};

    #[test]
    fn persists_approved_application_aliases() {
        let path = std::env::temp_dir().join(format!(
            "og-context-{}.json",
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut store = ContextStore::open(&path, Duration::from_secs(60));
        store.approve_application_alias("my editor", "vscode");
        let snapshot = store.snapshot();
        assert_eq!(
            snapshot.persistent.application_aliases.get("my editor"),
            Some(&"vscode".to_string())
        );
        let _ = fs::remove_file(path);
    }
}
