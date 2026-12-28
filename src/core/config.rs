use serde::{Deserialize, Serialize};
use std::env;
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OgConfig {
    pub audit_path: PathBuf,
    pub python_executable: String,
    pub execution_timeout_ms: u64,
    pub context_timeout_ms: u64,
    pub max_context_turns: usize,
}

impl Default for OgConfig {
    fn default() -> Self {
        Self {
            audit_path: PathBuf::from("reports/task_audit.jsonl"),
            python_executable: "python".into(),
            execution_timeout_ms: 30_000,
            context_timeout_ms: 900_000,
            max_context_turns: 20,
        }
    }
}

impl OgConfig {
    pub fn from_environment() -> Self {
        let mut config = Self::default();
        if let Ok(path) = env::var("OG_AUDIT_PATH") {
            config.audit_path = PathBuf::from(path);
        }
        if let Ok(python) = env::var("OG_PYTHON_EXECUTABLE") {
            config.python_executable = python;
        }
        if let Ok(value) = env::var("OG_EXECUTION_TIMEOUT_MS")
            && let Ok(timeout) = value.parse::<u64>()
            && timeout > 0
        {
            config.execution_timeout_ms = timeout;
        }
        if let Ok(value) = env::var("OG_CONTEXT_TIMEOUT_MS")
            && let Ok(timeout) = value.parse::<u64>()
            && timeout > 0
        {
            config.context_timeout_ms = timeout;
        }
        config
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.python_executable.trim().is_empty() {
            return Err("OG_PYTHON_EXECUTABLE cannot be empty.".into());
        }
        if self.execution_timeout_ms == 0 {
            return Err("Execution timeout must be greater than zero.".into());
        }
        if self.max_context_turns == 0 {
            return Err("Context turn limit must be greater than zero.".into());
        }
        Ok(())
    }
}
