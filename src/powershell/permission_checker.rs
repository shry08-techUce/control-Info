
use crate::powershell::models::Task;

pub fn check_permission(task: &Task) -> Result<(), String> {
    match task {

        Task::LaunchApplication(_) => {
            // Low-risk, allowlisted application launch.
            Ok(())
        }

        Task::GetSystemProcesses => {
            // Read-only process information.
            Ok(())
        }
    }
}
