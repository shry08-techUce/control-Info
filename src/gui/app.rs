use super::MainWindow;
use super::bridge::CoreBridge;
use super::state::CoreStatus;
use crate::task::OrchestrationStatus;
use slint::{ComponentHandle, SharedString};
use std::sync::Arc;
use std::thread;

pub fn run_native_window() -> Result<(), Box<dyn std::error::Error>> {
    let window = MainWindow::new()?;
    window.set_greeting_text(SharedString::from(CoreStatus::Idle.greeting()));
    window.set_status_text(SharedString::from(CoreStatus::Idle.label()));
    window.set_validation_text(SharedString::new());
    window.set_execution_output(SharedString::new());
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
                    window.set_greeting_text(SharedString::from(CoreStatus::Failed.greeting()));
                    window.set_status_text(SharedString::from(CoreStatus::Failed.label()));
                }
                return;
            }

            if let Some(window) = weak.upgrade() {
                window.set_input_enabled(false);
                window.set_validation_text(SharedString::new());
                window.set_execution_output(SharedString::new());
                window.set_greeting_text(SharedString::from(CoreStatus::Processing.greeting()));
                window.set_status_text(SharedString::from(CoreStatus::Processing.label()));
            }

            let bridge = Arc::clone(&bridge);
            let weak = weak.clone();
            thread::spawn(move || {
                let result = bridge.submit(&command);
                let _ = weak.upgrade_in_event_loop(move |window| {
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
                    window.set_input_enabled(true);

                    let output = result
                        .stdout
                        .as_deref()
                        .or(result.stderr.as_deref())
                        .unwrap_or(&result.message);
                    window.set_execution_output(SharedString::from(output));
                    if status == CoreStatus::Failed {
                        window.set_validation_text(SharedString::from(result.message));
                    }
                });
            });
        }
    });

    window.run()?;
    Ok(())
}
