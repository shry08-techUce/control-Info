use super::MainWindow;
use super::bridge::{BridgeResult, CoreBridge};
use super::state::CoreStatus;
use crate::task::OrchestrationStatus;
use slint::{ComponentHandle, SharedString};
use std::sync::Arc;
use std::thread;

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

    window.run()?;
    Ok(())
}
