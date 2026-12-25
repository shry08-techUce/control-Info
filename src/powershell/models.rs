
#[derive(Debug, Clone)]
pub enum Application {
    Notepad,
    Calculator,
    Paint,
}

#[derive(Debug, Clone)]
pub enum Task {
    LaunchApplication(Application),
    GetSystemProcesses,
}
