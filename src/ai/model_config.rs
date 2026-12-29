use serde::{Deserialize, Serialize};
use std::env;
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaConfig {
    pub enabled: bool,
    pub base_url: String,
    pub model: String,
    pub timeout: Duration,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            base_url: "http://localhost:11434".into(),
            model: "qwan:latest".into(),
            timeout: Duration::from_secs(30),
        }
    }
}

impl OllamaConfig {
    pub fn from_environment() -> Result<Self, String> {
        let mut config = Self::default();
        if let Ok(value) = env::var("OG_OLLAMA_ENABLED") {
            config.enabled = matches!(value.to_ascii_lowercase().as_str(), "1" | "true" | "yes");
        }

        if let Ok(value) = env::var("OG_OLLAMA_URL")
            && !value.trim().is_empty()
        {
            config.base_url = value.trim().trim_end_matches('/').to_string();
        }
        if let Ok(value) = env::var("OG_OLLAMA_MODEL")
            && !value.trim().is_empty()
        {
            config.model = value.trim().to_string();
        }
        if let Ok(value) = env::var("OG_OLLAMA_TIMEOUT_MS") {
            let ms = value
                .parse::<u64>()
                .map_err(|_| "OG_OLLAMA_TIMEOUT_MS must be a positive integer".to_string())?;
            if ms == 0 {
                return Err("OG_OLLAMA_TIMEOUT_MS must be greater than zero".to_string());
            }
            config.timeout = Duration::from_millis(ms);
        }
        config.validate()
    }

    pub fn validate(&self) -> Result<Self, String> {
        if !self.base_url.starts_with("http://") {
            return Err("Ollama base URL must use HTTP for the local endpoint".to_string());
        }
        if self.model.trim().is_empty() {
            return Err("Ollama model name cannot be empty".to_string());
        }
        if self.timeout.is_zero() {
            return Err("Ollama timeout must be greater than zero".to_string());
        }
        Ok(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_to_installed_local_model() {
        let config = OllamaConfig::default();
        assert_eq!(config.base_url, "http://localhost:11434");
        assert_eq!(config.model, "qwan:latest");
        assert!(!config.enabled);
    }

    #[test]
    fn rejects_non_http_endpoint() {
        let config = OllamaConfig {
            enabled: true,
            base_url: "https://example.com".into(),
            model: "qwan:latest".into(),
            timeout: Duration::from_secs(1),
        };
        assert!(config.validate().is_err());
    }
}
