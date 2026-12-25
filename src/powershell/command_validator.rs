
use crate::powershell::models::{Application, Task};

pub fn validate_command(task: &Task) -> Result<(), String> {
    match task {

        Task::LaunchApplication(app) => {
            match app {
                Application::Notepad
                | Application::Calculator
                | Application::Paint => Ok(()),
            }
        }

        Task::GetSystemProcesses => Ok(()),
    }
}
