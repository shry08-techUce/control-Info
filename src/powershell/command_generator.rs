use crate::powershell::models::{Application, Task};

pub fn generate_command(task: &Task) -> String {
    match task {
        Task::LaunchApplication(app) => {
            let executable = match app {
                Application::Notepad => "notepad.exe",
                Application::Calculator => "calc.exe",
                Application::Paint => "mspaint.exe",
                Application::Chrome => "chrome.exe",
                Application::Firefox => "firefox.exe",
                Application::Edge => "msedge.exe",
            };

            format!("Start-Process -FilePath '{}'", executable)
        }

        Task::GetSystemProcesses => {
            "Get-Process | Select-Object ProcessName, Id, CPU | Format-Table -AutoSize".to_string()
        }
    }
}
