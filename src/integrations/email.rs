use super::adapters::{AdapterCapability, AdapterStatus, AutomationAdapter, EmailAdapter};

#[derive(Debug, Clone, Default)]
pub struct ExternalEmailAdapter {
    provider: Option<String>,
}

impl ExternalEmailAdapter {
    pub fn gmail() -> Self {
        Self {
            provider: Some("Gmail".into()),
        }
    }

    pub fn outlook() -> Self {
        Self {
            provider: Some("Outlook".into()),
        }
    }
}

impl AutomationAdapter for ExternalEmailAdapter {
    fn status(&self) -> AdapterStatus {
        AdapterStatus::ExternalDependency
    }

    fn capabilities(&self) -> Vec<AdapterCapability> {
        vec![
            AdapterCapability {
                operation: "read_inbox".into(),
                read_only: true,
                requires_confirmation: false,
            },
            AdapterCapability {
                operation: "search_email".into(),
                read_only: true,
                requires_confirmation: false,
            },
            AdapterCapability {
                operation: "draft_email".into(),
                read_only: true,
                requires_confirmation: false,
            },
            AdapterCapability {
                operation: "send_email".into(),
                read_only: false,
                requires_confirmation: true,
            },
        ]
    }
}

impl EmailAdapter for ExternalEmailAdapter {
    fn read_inbox(&mut self, _limit: usize) -> Result<Vec<String>, String> {
        Err(format!(
            "{} email integration is blocked: OAuth credentials and secure token storage are not configured.",
            self.provider.as_deref().unwrap_or("Email")
        ))
    }

    fn search(&mut self, _query: &str) -> Result<Vec<String>, String> {
        Err("Email search is blocked until OAuth is configured.".into())
    }

    fn summarize(&mut self, _message_id: &str) -> Result<String, String> {
        Err(
            "Email summarization is blocked until an authorized inbox adapter is configured."
                .into(),
        )
    }

    fn draft(&mut self, _recipient: &str, _subject: &str, _body: &str) -> Result<String, String> {
        Err("Email drafting is blocked until an OAuth provider is configured.".into())
    }

    fn send(&mut self, _draft_id: &str) -> Result<String, String> {
        Err("Email sending is prohibited until explicit OAuth authorization and approval are configured.".into())
    }
}
