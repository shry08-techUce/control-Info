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

pub fn generate_launch_command(app: &Application, arguments: &[&str]) -> String {
    let executable = app.executable();
    if arguments.is_empty() {
        format!("Start-Process -FilePath '{}'", executable)
    } else {
        let argument_list = arguments
            .iter()
            .map(|argument| format!("'{}'", argument.replace('\'', "''")))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "Start-Process -FilePath '{}' -ArgumentList @({})",
            executable, argument_list
        )
    }
}
