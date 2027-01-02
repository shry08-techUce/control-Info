use super::adapters::{AdapterCapability, AdapterStatus, AutomationAdapter, BrowserAdapter};
use crate::powershell::executor::execute_command;

#[derive(Debug, Clone, Default)]
pub struct ControlledBrowserAdapter {
    first_result_url: Option<String>,
}

impl AutomationAdapter for ControlledBrowserAdapter {
    fn status(&self) -> AdapterStatus {
        AdapterStatus::Ready
    }

    fn capabilities(&self) -> Vec<AdapterCapability> {
        vec![
            AdapterCapability {
                operation: "open_url".into(),
                read_only: false,
                requires_confirmation: false,
            },
            AdapterCapability {
                operation: "search".into(),
                read_only: false,
                requires_confirmation: false,
            },
            AdapterCapability {
                operation: "verify_page".into(),
                read_only: true,
                requires_confirmation: false,
            },
        ]
    }
}

impl BrowserAdapter for ControlledBrowserAdapter {
    fn open(&mut self, url: &str) -> Result<String, String> {
        if !url.starts_with("https://") && !url.starts_with("http://") {
            return Err("Only HTTP and HTTPS browser destinations are allowed.".into());
        }
        if url.contains('\n') || url.contains('\r') || url.contains(';') || url.contains('|') {
            return Err("Invalid browser destination.".into());
        }
        let script = format!(
            "$process=Start-Process -FilePath 'chrome.exe' -ArgumentList @('{}') -PassThru -ErrorAction Stop; Write-Output ('Opened browser (PID ' + $process.Id + ')')",
            url.replace('\'', "''")
        );
        execute_command(&script).map_err(|error| format!("Browser launch failed: {error}"))
    }

    fn search(&mut self, query: &str) -> Result<String, String> {
        let query = query.trim();
        if query.is_empty() || query.len() > 500 {
            return Err("Invalid browser search query.".into());
        }
        let encoded = percent_encode(query);
        let url = format!("https://www.google.com/search?q={encoded}");
        let output = self.open(&url)?;
        self.first_result_url = None;
        Ok(output)
    }

    fn open_first_result(&mut self) -> Result<String, String> {
        match self.first_result_url.clone() {
            Some(url) => self.open(&url),
            None => Err("No verified search result is available in the current context.".into()),
        }
    }

    fn verify_current_page(&mut self) -> Result<bool, String> {
        let script =
            "Get-Process -Name chrome -ErrorAction SilentlyContinue | Select-Object -First 1";
        let output = execute_command(script).map_err(|error| error.to_string())?;
        Ok(!output.trim().is_empty())
    }
}

fn percent_encode(value: &str) -> String {
    let mut encoded = String::new();
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_') {
            encoded.push(byte as char);
        } else {
            encoded.push_str(&format!("%{:02X}", byte));
        }
    }
    encoded
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_destination() {
        let mut browser = ControlledBrowserAdapter::default();
        assert!(browser.open("javascript:alert(1)").is_err());
    }

    #[test]
    fn percent_encodes_search_query() {
        assert_eq!(percent_encode("Rust tutorials"), "Rust%20tutorials");
    }
}
