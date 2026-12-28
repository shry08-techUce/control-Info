use crate::powershell::models::{Application, Task};

pub fn understand_task(input: &str) -> Result<Task, String> {
    let text = input.to_lowercase();

    if text.contains("open") || text.contains("launch") || text.contains("start") {
        if text.contains("notepad") {
            return Ok(Task::LaunchApplication(Application::Notepad));
        }

        if text.contains("calculator") || text.contains("calc") {
            return Ok(Task::LaunchApplication(Application::Calculator));
        }

        if text.contains("paint") {
            return Ok(Task::LaunchApplication(Application::Paint));
        }
        if text.contains("chrome") {
            return Ok(Task::LaunchApplication(Application::Chrome));
        }
        if text.contains("firefox") {
            return Ok(Task::LaunchApplication(Application::Firefox));
        }
        if text.contains("edge") {
            return Ok(Task::LaunchApplication(Application::Edge));
        }
    }

    if text.contains("process")
        && (text.contains("show") || text.contains("list") || text.contains("running"))
    {
        return Ok(Task::GetSystemProcesses);
    }

    Err("OG could not understand this task.".to_string())
}
