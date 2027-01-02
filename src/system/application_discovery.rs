use crate::powershell::executor::execute_command;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LaunchMethod {
    Executable,
    ShellApp,
    Protocol,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscoveredApplication {
    pub id: String,
    pub display_name: String,
    pub launch_target: String,
    pub launch_method: LaunchMethod,
    pub aliases: Vec<String>,
    pub installed: bool,
    pub running: bool,
}

const DISCOVERY_SCRIPT: &str = r#"$ErrorActionPreference='SilentlyContinue'; foreach($key in Get-ChildItem 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths','HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths','HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\App Paths' -ErrorAction SilentlyContinue) { $target=(Get-ItemPropertyValue -LiteralPath $key.PSPath -Name '(default)' -ErrorAction SilentlyContinue); if($target -and (Test-Path -LiteralPath $target -PathType Leaf)) { $name=$key.PSChildName -replace '\.exe$',''; Write-Output ("executable`t"+$name+"`t"+$target) } }; foreach($package in Get-AppxPackage) { $name=$package.Name; if($name -match 'Chrome|Xbox|Krita|Code|Calculator|Paint|Edge') { Write-Output ("shell_app`t"+$name+"`t"+$package.PackageFamilyName+'!App') } }"#;

pub fn discover_installed(limit: usize) -> Result<Vec<DiscoveredApplication>, String> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let raw = execute_command(DISCOVERY_SCRIPT)
        .map_err(|error| format!("Application discovery failed: {error}"))?;
    let text = raw.trim();
    if text.is_empty() {
        return Ok(Vec::new());
    }
    let mut applications = Vec::new();
    for line in text.lines() {
        let parts = line.splitn(3, '\t').collect::<Vec<_>>();
        if parts.len() != 3 {
            continue;
        }
        let launch_method = match parts[0] {
            "executable" => LaunchMethod::Executable,
            "shell_app" => LaunchMethod::ShellApp,
            _ => continue,
        };
        let display_name = parts[1].trim().to_string();
        let launch_target = parts[2].trim().to_string();
        if display_name.is_empty() || launch_target.is_empty() {
            continue;
        }
        let mut application = DiscoveredApplication {
            id: normalize(&display_name).replace(' ', "-"),
            display_name: display_name.clone(),
            launch_target,
            launch_method,
            aliases: vec![display_name],
            installed: true,
            running: false,
        };
        application.running = is_running(&application.display_name);
        applications.push(application);
    }
    applications.sort_by(|left, right| {
        left.display_name
            .to_ascii_lowercase()
            .cmp(&right.display_name.to_ascii_lowercase())
    });
    applications.dedup_by(|left, right| left.id == right.id);
    applications.truncate(limit);
    Ok(applications)
}

pub fn resolve(name: &str) -> Result<Option<DiscoveredApplication>, String> {
    let normalized = normalize(name);
    if normalized.is_empty() {
        return Ok(None);
    }
    for application in discover_installed(500)? {
        if normalize(&application.id) == normalized
            || normalize(&application.display_name) == normalized
            || application
                .aliases
                .iter()
                .any(|alias| normalize(alias) == normalized)
        {
            return Ok(Some(application));
        }
    }
    Ok(None)
}

pub fn launch(application: &DiscoveredApplication) -> Result<String, String> {
    if !application.installed {
        return Err(format!("{} is not installed.", application.display_name));
    }
    let script = match application.launch_method {
        LaunchMethod::Executable => {
            if application.launch_target.contains('\n')
                || application.launch_target.contains(';')
                || application.launch_target.contains('|')
            {
                return Err("Invalid discovered executable target.".into());
            }
            format!(
                "$process=Start-Process -FilePath '{}' -PassThru -ErrorAction Stop; Write-Output ('Started {} (PID ' + $process.Id + ')')",
                application.launch_target.replace('\'', "''"),
                application.display_name.replace('\'', "''")
            )
        }
        LaunchMethod::ShellApp => {
            if application.launch_target.contains('\n')
                || application.launch_target.contains(';')
                || application.launch_target.contains('|')
            {
                return Err("Invalid discovered packaged application target.".into());
            }
            format!(
                "$process=Start-Process -FilePath 'shell:AppsFolder\\{}' -PassThru -ErrorAction Stop; Write-Output ('Started {} (PID ' + $process.Id + ')')",
                application.launch_target.replace('\'', "''"),
                application.display_name.replace('\'', "''")
            )
        }
        LaunchMethod::Protocol => {
            return Err("Protocol launch targets require an application-specific adapter.".into());
        }
    };
    execute_command(&script).map_err(|error| format!("Application launch failed: {error}"))
}

fn is_running(display_name: &str) -> bool {
    let escaped = display_name
        .replace('\'', "''")
        .replace('[', "`[")
        .replace(']', "`]");
    let script = format!(
        "$found = Get-Process -ErrorAction SilentlyContinue | Where-Object {{ $_.ProcessName -match '{}' -or $_.MainWindowTitle -match '{}' }}; if ($found) {{ 'true' }}",
        escaped, escaped
    );
    execute_command(&script)
        .ok()
        .is_some_and(|result| result.trim().eq_ignore_ascii_case("true"))
}

fn normalize(value: &str) -> String {
    value
        .to_ascii_lowercase()
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric() || ch.is_whitespace())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn list_running(limit: usize) -> Result<Vec<String>, String> {
    let script = "Get-Process | Where-Object { $_.MainWindowHandle -ne 0 } | Sort-Object ProcessName -Unique | Select-Object -First 100 -ExpandProperty ProcessName";
    let output = execute_command(script).map_err(|error| error.to_string())?;
    let mut names = output
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_string)
        .collect::<Vec<_>>();
    names.truncate(limit);
    Ok(names)
}

pub fn bounded_batch(
    applications: &[DiscoveredApplication],
    limit: usize,
) -> &[DiscoveredApplication] {
    &applications[..applications.len().min(limit)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_batch_never_exceeds_limit() {
        let apps = vec![
            DiscoveredApplication {
                id: "a".into(),
                display_name: "A".into(),
                launch_target: "a.exe".into(),
                launch_method: LaunchMethod::Executable,
                aliases: vec!["a".into()],
                installed: true,
                running: false,
            },
            DiscoveredApplication {
                id: "b".into(),
                display_name: "B".into(),
                launch_target: "b.exe".into(),
                launch_method: LaunchMethod::Executable,
                aliases: vec!["b".into()],
                installed: true,
                running: false,
            },
        ];
        assert_eq!(bounded_batch(&apps, 1).len(), 1);
    }

    #[test]
    fn normalize_discovery_name() {
        assert_eq!(normalize("  Xbox   App "), "xbox app");
    }
}
