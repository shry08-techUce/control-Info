
use std::io::Write;
use std::process::{Command, Stdio};

pub fn execute_command(script: &str) -> Result<String, String> {

    let mut child = Command::new("powershell.exe")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "-"
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Could not start PowerShell: {}", e))?;

    {
        let stdin = child.stdin.as_mut()
            .ok_or("Could not access PowerShell input")?;

        stdin.write_all(script.as_bytes())
            .map_err(|e| format!("Could not send script: {}", e))?;
    }

    let output = child.wait_with_output()
        .map_err(|e| format!("Execution failed: {}", e))?;

    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();

    if !output.status.success() {
        return Err(format!(
            "PowerShell returned an error:\n{}",
            stderr
        ));
    }

    if !stderr.trim().is_empty() {
        eprintln!("PowerShell warning: {}", stderr);
    }

    Ok(stdout)
}
