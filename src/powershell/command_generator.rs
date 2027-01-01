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
                Application::Krita => "krita.exe",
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
                Application::Krita => "krita",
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
        Task::GetSystemTime => "Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz'".to_string(),
    }
}

pub fn generate_launch_command(app: &Application, arguments: &[&str]) -> String {
    if matches!(app, Application::Krita) {
        return krita_launch_command();
    }
    let executable = app.executable();
    if arguments.is_empty() {
        format!(
            "$process = Start-Process -FilePath '{}' -PassThru -ErrorAction Stop; Write-Output ('Started {} (PID ' + $process.Id + ')'); exit 0",
            executable,
            app.id()
        )
    } else {
        let argument_list = arguments
            .iter()
            .map(|argument| format!("'{}'", argument.replace('\'', "''")))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "$process = Start-Process -FilePath '{}' -ArgumentList @({}) -PassThru -ErrorAction Stop; Write-Output ('Started {} (PID ' + $process.Id + ')'); exit 0",
            executable,
            argument_list,
            app.id()
        )
    }
}

fn krita_launch_command() -> String {
    r#"$ErrorActionPreference = 'Stop'; $exe = 'krita.exe'; $candidates = @(); $command = Get-Command -Name $exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1; if ($command) { $candidates += $command.Source }; $uninstallRoots = @('HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*','HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*','HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*'); $installLocations = Get-ItemProperty -Path $uninstallRoots -ErrorAction SilentlyContinue | Where-Object { $_.DisplayName -match '(?i)^Krita' } | Select-Object -ExpandProperty InstallLocation; foreach ($location in $installLocations) { if ($location) { $candidates += (Join-Path $location 'bin\krita.exe'); $candidates += (Join-Path $location 'krita.exe') } }; $resolved = $candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) } | Select-Object -First 1; if (-not $resolved) { throw 'Krita is not installed or its executable could not be found through PATH or Windows installation registration.' }; $launched = Start-Process -FilePath $resolved -PassThru -ErrorAction Stop; Write-Output ('Started Krita (PID ' + $launched.Id + '): ' + $resolved); exit 0"#.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_time_command_uses_get_date() {
        assert!(generate_command(&Task::GetSystemTime).starts_with("Get-Date"));
    }

    #[test]
    fn krita_launch_uses_discovery_not_a_fixed_install_path() {
        let command = generate_launch_command(&Application::Krita, &[]);
        assert!(command.contains("Get-Command"));
        assert!(command.contains("Uninstall"));
        assert!(!command.contains("D:\\Program Files"));
    }
}
