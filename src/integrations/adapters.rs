use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdapterStatus {
    NotConfigured,
    Ready,
    RequiresApproval,
    ExternalDependency,
    Blocked,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterCapability {
    pub operation: String,
    pub read_only: bool,
    pub requires_confirmation: bool,
}

pub trait AutomationAdapter {
    fn status(&self) -> AdapterStatus;
    fn capabilities(&self) -> Vec<AdapterCapability>;
}

pub trait BrowserAdapter: AutomationAdapter {
    fn open(&mut self, url: &str) -> Result<String, String>;
    fn search(&mut self, query: &str) -> Result<String, String>;
    fn open_first_result(&mut self) -> Result<String, String>;
    fn verify_current_page(&mut self) -> Result<bool, String>;
}

pub trait EmailAdapter: AutomationAdapter {
    fn read_inbox(&mut self, limit: usize) -> Result<Vec<String>, String>;
    fn search(&mut self, query: &str) -> Result<Vec<String>, String>;
    fn summarize(&mut self, message_id: &str) -> Result<String, String>;
    fn draft(&mut self, recipient: &str, subject: &str, body: &str) -> Result<String, String>;
    fn send(&mut self, _draft_id: &str) -> Result<String, String>;
}

pub trait ReminderAdapter: AutomationAdapter {
    fn create(&mut self, title: &str, due_ms: u64) -> Result<String, String>;
    fn list(&mut self) -> Result<Vec<String>, String>;
    fn delete(&mut self, reminder_id: &str) -> Result<(), String>;
}
