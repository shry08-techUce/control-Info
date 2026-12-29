#[derive(Debug, Clone)]
pub enum Application {
    Notepad,
    Calculator,
    Paint,
    Chrome,
    Firefox,
    Edge,
}

impl Application {
    pub fn id(&self) -> &'static str {
        match self {
            Self::Notepad => "notepad",
            Self::Calculator => "calculator",
            Self::Paint => "paint",
            Self::Chrome => "chrome",
            Self::Firefox => "firefox",
            Self::Edge => "edge",
        }
    }

    pub fn executable(&self) -> &'static str {
        match self {
            Self::Notepad => "notepad.exe",
            Self::Calculator => "calc.exe",
            Self::Paint => "mspaint.exe",
            Self::Chrome => "chrome.exe",
            Self::Firefox => "firefox.exe",
            Self::Edge => "msedge.exe",
        }
    }
}

#[derive(Debug, Clone)]
pub enum Task {
    LaunchApplication(Application),
    CloseApplication(Application),
    GetSystemProcesses,
    GetSystemInformation,
    GetCpuUsage,
    GetMemoryUsage,
    GetDiskUsage,
    GetNetworkInformation,
}
