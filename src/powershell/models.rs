#[derive(Debug, Clone)]
pub enum Application {
    Notepad,
    Calculator,
    Paint,
    Chrome,
    Firefox,
    Edge,
}

#[derive(Debug, Clone)]
pub enum Task {
    LaunchApplication(Application),
    GetSystemProcesses,
}
