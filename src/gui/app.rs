use super::MainWindow;
use super::bridge::{BridgeResult, CoreBridge};
use super::state::CoreStatus;
use crate::integrations::reminders::LocalReminderAdapter;
use crate::task::OrchestrationStatus;
use slint::{ComponentHandle, SharedString};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

fn apply_result(window: &MainWindow, result: BridgeResult) {
    let status = if result.approval_required {
        CoreStatus::WaitingForApproval
    } else {
        match result.status {
            OrchestrationStatus::Completed => CoreStatus::Completed,
            OrchestrationStatus::Partial
            | OrchestrationStatus::Failed
            | OrchestrationStatus::Cancelled => CoreStatus::Failed,
            OrchestrationStatus::AwaitingApproval => CoreStatus::WaitingForApproval,
        }
    };

    window.set_greeting_text(SharedString::from(status.greeting()));
    window.set_status_text(SharedString::from(status.label()));
    window.set_approval_required(result.approval_required);
    window.set_approval_summary(SharedString::from(
        result.approval_summary.unwrap_or_default(),
    ));
    window.set_input_enabled(true);
    window.set_panel_visible(false);
    window.set_active_panel(SharedString::new());
    window.set_panel_text(SharedString::new());

    if result.approval_required {
        window.set_execution_output(SharedString::new());
        window.set_validation_text(SharedString::from(result.message));
        return;
    }

    let output = result
        .stdout
        .as_deref()
        .or(result.stderr.as_deref())
        .unwrap_or(&result.message);
    window.set_execution_output(SharedString::from(output));
    if status == CoreStatus::Failed {
        window.set_validation_text(SharedString::from(result.message));
    } else {
        window.set_validation_text(SharedString::new());
    }
}

pub fn run_native_window() -> Result<(), Box<dyn std::error::Error>> {
    let window = MainWindow::new()?;
    window.set_greeting_text(SharedString::from(CoreStatus::Idle.greeting()));
    window.set_status_text(SharedString::from(CoreStatus::Idle.label()));
    window.set_validation_text(SharedString::new());
    window.set_execution_output(SharedString::new());
    window.set_approval_summary(SharedString::new());
    window.set_approval_required(false);
    window.set_input_enabled(true);

    let bridge = Arc::new(CoreBridge::default());
    thread::spawn(|| {
        loop {
            if let Ok(mut reminders) = LocalReminderAdapter::open(
                std::path::PathBuf::from("reports").join("og_reminders.json"),
            ) {
                let _ = reminders.deliver_due();
            }
            thread::sleep(Duration::from_secs(30));
        }
    });
    let weak = window.as_weak();

    window.on_submit_command({
        let bridge = Arc::clone(&bridge);
        let weak = weak.clone();
        move |command| {
            let command = command.trim().to_string();
            if command.is_empty() {
                if let Some(window) = weak.upgrade() {
                    window.set_validation_text(SharedString::from("Enter a command for OG."));
                    window.set_execution_output(SharedString::new());
                    window.set_approval_required(false);
                    window.set_greeting_text(SharedString::from(CoreStatus::Failed.greeting()));
                    window.set_status_text(SharedString::from(CoreStatus::Failed.label()));
                }
                return;
            }

            if let Some(window) = weak.upgrade() {
                window.set_input_enabled(false);
                window.set_validation_text(SharedString::new());
                window.set_execution_output(SharedString::new());
                window.set_approval_required(false);
                window.set_approval_summary(SharedString::new());
                window.set_greeting_text(SharedString::from(CoreStatus::Processing.greeting()));
                window.set_status_text(SharedString::from(CoreStatus::Processing.label()));
            }

            let bridge = Arc::clone(&bridge);
            let weak = weak.clone();
            thread::spawn(move || {
                let result = bridge.submit(&command);
                let _ = weak.upgrade_in_event_loop(move |window| {
                    apply_result(&window, result);
                });
            });
        }
    });

    window.on_approve_pending({
        let bridge = Arc::clone(&bridge);
        let weak = weak.clone();
        move || {
            if let Some(window) = weak.upgrade() {
                window.set_input_enabled(false);
                window.set_approval_required(false);
                window.set_greeting_text(SharedString::from(CoreStatus::Executing.greeting()));
                window.set_status_text(SharedString::from(CoreStatus::Executing.label()));
            }
            let bridge = Arc::clone(&bridge);
            let weak = weak.clone();
            thread::spawn(move || {
                let result = bridge.approve_pending();
                let _ = weak.upgrade_in_event_loop(move |window| {
                    apply_result(&window, result);
                });
            });
        }
    });

    window.on_cancel_pending({
        let bridge = Arc::clone(&bridge);
        let weak = weak.clone();
        move || {
            let result = bridge.cancel_pending();
            if let Some(window) = weak.upgrade() {
                window.set_approval_required(false);
                window.set_approval_summary(SharedString::new());
                window.set_validation_text(SharedString::new());
                window.set_execution_output(SharedString::from(result.message));
                window.set_greeting_text(SharedString::from(CoreStatus::Idle.greeting()));
                window.set_status_text(SharedString::from(CoreStatus::Idle.label()));
            }
        }
    });

    window.on_dismiss_output({
        let weak = weak.clone();
        move || {
            if let Some(window) = weak.upgrade() {
                window.set_validation_text(SharedString::new());
                window.set_execution_output(SharedString::new());
                window.set_approval_required(false);
                window.set_approval_summary(SharedString::new());
                window.set_greeting_text(SharedString::from(CoreStatus::Idle.greeting()));
                window.set_status_text(SharedString::from(CoreStatus::Idle.label()));
            }
        }
    });

    window.on_toggle_panel({
        let weak = weak.clone();
        move |panel| {
            if let Some(window) = weak.upgrade() {
                let panel_name = panel.trim();
                let text = match panel_name {
                    "Monitor" => "System monitoring is available through the existing task pipeline. Time and process commands return verified execution output.",
                    "Tasks" => "Task activity uses typed plans, explicit dependencies, security validation, state transitions, and JSONL audit events.",
                    "Apps" => "Applications are resolved through allowlisted entries and discovered Windows installations. Launches remain approval-scoped where configured.",
                    "Security" => "Qwen and Python are advisory. Rust validates targets, permissions, approvals, and allowlists before execution.",
                    "Console" => "Execution output appears here for completed and failed approved operations.",
                    "Context" => "Working, conversation, task, and persistent-context layers are available. Sensitive history can be cleared from the context store.",
                    _ => "OG panel",
                };
                let already_active = window.get_active_panel().as_str() == panel_name
                    && window.get_panel_visible();
                window.set_active_panel(SharedString::from(panel_name));
                window.set_panel_text(SharedString::from(text));
                window.set_panel_visible(!already_active);
            }
        }
    });

    window.on_close_panel({
        let weak = weak.clone();
        move || {
            if let Some(window) = weak.upgrade() {
                window.set_panel_visible(false);
                window.set_active_panel(SharedString::new());
                window.set_panel_text(SharedString::new());
            }
        }
    });

    window.run()?;
    Ok(())
}
