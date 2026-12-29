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
        Task::CloseApplication(app) => {
            let process_name = match app {
                Application::Notepad => "notepad",
                Application::Calculator => "Calculator",
                Application::Paint => "mspaint",
                Application::Chrome => "chrome",
                Application::Firefox => "firefox",
                Application::Edge => "msedge",
            };
            format!("Get-Process -Name '{}' -ErrorAction Stop | Stop-Process -Force", process_name)
        }
        Task::GetSystemInformation => {
            "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber,OSArchitecture,LastBootUpTime | Format-List".to_string()
        }
        Task::GetCpuUsage => {
            "Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average | Select-Object Count,@{Name='AverageLoadPercent';Expression={$_.Average}} | Format-List".to_string()
        }
        Task::GetMemoryUsage => {
            "Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory,@{Name='UsedPhysicalMemoryMB';Expression={[math]::Round(($_.TotalVisibleMemorySize-$_.FreePhysicalMemory)/1024,2)}} | Format-List".to_string()
        }
        Task::GetDiskUsage => {
            "Get-CimInstance Win32_LogicalDisk -Filter \"DriveType=3\" | Select-Object DeviceID,Size,FreeSpace,@{Name='FreePercent';Expression={[math]::Round(($_.FreeSpace/$_.Size)*100,2)}} | Format-Table -AutoSize".to_string()
        }
        Task::GetNetworkInformation => {
            "Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object {$_.IPAddress -ne '127.0.0.1'} | Select-Object InterfaceAlias,IPAddress | Format-Table -AutoSize".to_string()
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
