use crate::powershell::executor::execute_command;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowMatch {
    pub process_name: String,
    pub window_title: String,
}

pub fn find_window(process_name: &str) -> Result<Vec<WindowMatch>, String> {
    let name = process_name
        .replace('\'', "''")
        .replace('\n', "")
        .replace('\r', "");
    if name.is_empty() || name.len() > 100 {
        return Err("Invalid process name.".into());
    }
    let script = format!(
        "Get-Process -Name '{}' -ErrorAction SilentlyContinue | Where-Object {{ $_.MainWindowHandle -ne 0 }} | Select-Object ProcessName,MainWindowTitle | ConvertTo-Json -Compress",
        name
    );
    let raw = execute_command(&script).map_err(|error| error.to_string())?;
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }
    let value: serde_json::Value = serde_json::from_str(raw.trim())
        .map_err(|error| format!("Invalid window JSON: {error}"))?;
    let values = match value {
        serde_json::Value::Array(items) => items,
        value @ serde_json::Value::Object(_) => vec![value],
        _ => Vec::new(),
    };
    Ok(values
        .into_iter()
        .filter_map(|value| {
            Some(WindowMatch {
                process_name: value.get("ProcessName")?.as_str()?.to_string(),
                window_title: value.get("MainWindowTitle")?.as_str()?.to_string(),
            })
        })
        .collect())
}

pub fn activate_window(process_name: &str) -> Result<String, String> {
    let name = process_name
        .replace('\'', "''")
        .replace('\n', "")
        .replace('\r', "");
    if name.is_empty() || name.len() > 100 {
        return Err("Invalid process name.".into());
    }
    let script = format!(
        "$process=Get-Process -Name '{}' -ErrorAction Stop | Where-Object {{ $_.MainWindowHandle -ne 0 }} | Select-Object -First 1; $signature='[DllImport(\"user32.dll\")] public static extern bool SetForegroundWindow(System.IntPtr hWnd);'; Add-Type -MemberDefinition $signature -Name OGWindow -Namespace OG -PassThru | Out-Null; [OG.OGWindow]::SetForegroundWindow($process.MainWindowHandle) | Out-Null; Write-Output ('Activated ' + $process.ProcessName)",
        name
    );
    execute_command(&script).map_err(|error| format!("Could not activate window: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_empty_window_target() {
        assert!(activate_window("  ").is_err());
        assert!(find_window("").is_err());
    }
}
