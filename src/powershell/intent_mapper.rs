use crate::powershell::application_registry::{
    application_from_id, recognize_applications_in_text,
};
use crate::powershell::models::Task;

pub fn understand_task(input: &str) -> Result<Task, String> {
    let text = input.to_lowercase();

    if text.contains("open") || text.contains("launch") || text.contains("start") {
        let matches = recognize_applications_in_text(input);
        if matches.len() == 1 {
            if let Some(entry) = matches[0].entry.as_ref()
                && let Some(application) = application_from_id(entry.id)
            {
                return Ok(Task::LaunchApplication(application));
            }
        }
        if matches.len() > 1 {
            return Err("Multiple applications matched; please clarify which one to open.".into());
        }
    }

    if text.contains("process")
        && (text.contains("show") || text.contains("list") || text.contains("running"))
    {
        return Ok(Task::GetSystemProcesses);
    }

    Err("OG could not understand this task.".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::powershell::models::Application;

    fn application(task: Task) -> Option<Application> {
        match task {
            Task::LaunchApplication(application) => Some(application),
            _ => None,
        }
    }

    #[test]
    fn maps_natepad_to_notepad() {
        let task = understand_task("open natepad").unwrap();
        assert_eq!(application(task).unwrap().id(), "notepad");
    }

    #[test]
    fn maps_all_exact_launch_commands() {
        for (input, id) in [
            ("open notepad", "notepad"),
            ("launch calculator", "calculator"),
            ("start paint", "paint"),
            ("open chrome", "chrome"),
            ("open firefox", "firefox"),
            ("open edge", "edge"),
        ] {
            let task = understand_task(input).unwrap();
            assert_eq!(application(task).unwrap().id(), id);
        }
    }

    #[test]
    fn ambiguous_applications_require_clarification() {
        let error = understand_task("open chrome and firefox").unwrap_err();
        assert!(error.contains("clarify"));
    }
}
