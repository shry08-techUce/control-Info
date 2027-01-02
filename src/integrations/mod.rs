pub mod adapters;
pub mod browser;
pub mod email;
pub mod reminders;

pub use adapters::{
    AdapterCapability, AdapterStatus, AutomationAdapter, BrowserAdapter, EmailAdapter,
    ReminderAdapter,
};
