use crate::powershell::models::{Application, Task};

pub fn validate_command(task: &Task) -> Result<(), String> {
    match task {
        Task::LaunchApplication(app) => match app {
            Application::Notepad
            | Application::Calculator
            | Application::Paint
            | Application::Chrome
            | Application::Firefox
            | Application::Edge
            | Application::Krita => Ok(()),
        },

        Task::GetSystemProcesses => Ok(()),
        Task::CloseApplication(app) => match app {
            Application::Notepad
            | Application::Calculator
            | Application::Paint
            | Application::Chrome
            | Application::Firefox
            | Application::Edge
            | Application::Krita => Ok(()),
        },
        Task::GetSystemInformation
        | Task::GetCpuUsage
        | Task::GetMemoryUsage
        | Task::GetDiskUsage
        | Task::GetNetworkInformation => Ok(()),
        Task::GetSystemTime => Ok(()),
    }
}
