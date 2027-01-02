use super::adapters::{AdapterCapability, AdapterStatus, AutomationAdapter, ReminderAdapter};
use crate::powershell::executor::execute_command;
use chrono::Timelike;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reminder {
    pub id: String,
    pub title: String,
    pub due_ms: u64,
    pub recurring: Option<String>,
    pub delivered: bool,
}

#[derive(Debug, Clone)]
pub struct LocalReminderStore {
    path: PathBuf,
    reminders: Vec<Reminder>,
}

impl LocalReminderStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        let reminders = fs::read_to_string(&path)
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default();
        Ok(Self { path, reminders })
    }

    pub fn add(&mut self, reminder: Reminder) -> Result<(), String> {
        self.reminders.push(reminder);
        self.persist()
    }

    pub fn list(&self) -> &[Reminder] {
        &self.reminders
    }

    pub fn delete(&mut self, id: &str) -> Result<bool, String> {
        let before = self.reminders.len();
        self.reminders.retain(|reminder| reminder.id != id);
        if before == self.reminders.len() {
            return Ok(false);
        }
        self.persist()?;
        Ok(true)
    }

    pub fn due(&mut self) -> Vec<Reminder> {
        let now = now_ms();
        self.reminders
            .iter()
            .filter(|reminder| !reminder.delivered && reminder.due_ms <= now)
            .cloned()
            .collect()
    }

    pub fn mark_delivered(&mut self, id: &str) -> Result<(), String> {
        if let Some(reminder) = self.reminders.iter_mut().find(|reminder| reminder.id == id) {
            reminder.delivered = true;
        }
        self.persist()
    }

    fn persist(&self) -> Result<(), String> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
        let json =
            serde_json::to_string_pretty(&self.reminders).map_err(|error| error.to_string())?;
        fs::write(&self.path, json).map_err(|error| error.to_string())
    }
}

#[derive(Debug, Clone)]
pub struct LocalReminderAdapter {
    store: LocalReminderStore,
}

impl LocalReminderAdapter {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        Ok(Self {
            store: LocalReminderStore::open(path)?,
        })
    }

    pub fn deliver_due(&mut self) -> Result<Vec<Reminder>, String> {
        let due = self.store.due();
        for reminder in &due {
            let _ = show_windows_notification(&reminder.title);
            self.store.mark_delivered(&reminder.id)?;
        }
        Ok(due)
    }
}

impl AutomationAdapter for LocalReminderAdapter {
    fn status(&self) -> AdapterStatus {
        AdapterStatus::Ready
    }

    fn capabilities(&self) -> Vec<AdapterCapability> {
        vec![
            AdapterCapability {
                operation: "create_reminder".into(),
                read_only: false,
                requires_confirmation: true,
            },
            AdapterCapability {
                operation: "list_reminders".into(),
                read_only: true,
                requires_confirmation: false,
            },
            AdapterCapability {
                operation: "delete_reminder".into(),
                read_only: false,
                requires_confirmation: true,
            },
        ]
    }
}

impl ReminderAdapter for LocalReminderAdapter {
    fn create(&mut self, title: &str, due_ms: u64) -> Result<String, String> {
        let id = format!("R{:016x}", now_ms());
        self.store.add(Reminder {
            id: id.clone(),
            title: title.to_string(),
            due_ms,
            recurring: None,
            delivered: false,
        })?;
        Ok(id)
    }

    fn list(&mut self) -> Result<Vec<String>, String> {
        Ok(self
            .store
            .list()
            .iter()
            .map(|reminder| {
                format!(
                    "{}: {}",
                    chrono::DateTime::<chrono::Utc>::from_timestamp(
                        (reminder.due_ms / 1000) as i64,
                        0
                    )
                    .map(|time| time.format("%Y-%m-%d %H:%M UTC").to_string())
                    .unwrap_or_else(|| "unknown time".into()),
                    reminder.title
                )
            })
            .collect())
    }

    fn delete(&mut self, reminder_id: &str) -> Result<(), String> {
        if self.store.delete(reminder_id)? {
            Ok(())
        } else {
            Err(format!("Reminder '{}' was not found.", reminder_id))
        }
    }
}

pub fn parse_due_ms(text: &str) -> Option<u64> {
    let lower = text.to_ascii_lowercase();
    let now = chrono::Local::now();
    let mut target = now;
    if lower.contains("tomorrow") {
        target = target + chrono::Duration::days(1);
    } else if lower.contains("today") || lower.contains("now") {
        target = now;
    }
    for token in lower.split(|ch: char| !ch.is_ascii_digit()) {
        if token.len() == 4
            && let (Ok(hour), Ok(minute)) = (token[0..2].parse::<u32>(), token[2..4].parse::<u32>())
            && hour < 24
            && minute < 60
        {
            return target
                .with_hour(hour)
                .and_then(|value| value.with_minute(minute))
                .and_then(|value| value.with_second(0))
                .map(|value| value.timestamp_millis() as u64);
        }
    }
    if let Some(hour) = extract_hour(&lower) {
        if lower.contains("pm") && hour < 12 {
            return target
                .with_hour(hour + 12)
                .and_then(|value| value.with_minute(0))
                .and_then(|value| value.with_second(0))
                .map(|value| value.timestamp_millis() as u64);
        }
        return target
            .with_hour(if lower.contains("pm") && hour == 12 {
                12
            } else {
                hour
            })
            .and_then(|value| value.with_minute(0))
            .and_then(|value| value.with_second(0))
            .map(|value| value.timestamp_millis() as u64);
    }
    if lower.contains("in 1 hour") {
        return Some((now + chrono::Duration::hours(1)).timestamp_millis() as u64);
    }
    None
}

fn extract_hour(text: &str) -> Option<u32> {
    for token in text.split(|ch: char| !(ch.is_ascii_digit())) {
        if let Ok(hour) = token.parse::<u32>()
            && hour > 0
            && hour <= 12
        {
            return Some(hour);
        }
    }
    None
}

fn show_windows_notification(title: &str) -> Result<String, String> {
    let safe_title = title.replace('\'', "''").replace('&', "&amp;");
    let script = format!(
        r#"$xml = "<toast><visual><binding template='ToastGeneric'><text>{}</text></binding></visual></toast>"; $XmlDocument = [Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime]::new(); $XmlDocument.LoadXml($xml); $Toast = [Windows.UI.Notifications.ToastNotification, Windows.UI.Notifications.ToastNotification, ContentType = WindowsRuntime]::new($XmlDocument); [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('OG').Show($Toast); Write-Output 'Reminder notified.'"#,
        safe_title
    );
    execute_command(&script).map_err(|error| error.to_string())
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

    #[test]
    fn parses_tomorrow_9_am() {
        assert!(parse_due_ms("remind me tomorrow at 9 AM to submit").is_some());
    }

    #[test]
    fn reminder_store_round_trip() {
        let path = std::env::temp_dir().join(format!("og-reminder-{}.json", now_ms()));
        let mut store = LocalReminderStore::open(&path).unwrap();
        store
            .add(Reminder {
                id: "R1".into(),
                title: "Submit assignment".into(),
                due_ms: now_ms() + 60_000,
                recurring: None,
                delivered: false,
            })
            .unwrap();
        assert_eq!(store.list().len(), 1);
        let _ = fs::remove_file(path);
    }
}
