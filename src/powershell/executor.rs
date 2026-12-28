use std::io::Write;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionResult {
    pub success: bool,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
    pub exit_code: Option<i32>,
}

pub fn execute_command(script: &str) -> Result<String, String> {
    let mut child = Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Could not start PowerShell: {}", e))?;

    {
        let stdin = child
            .stdin
            .as_mut()
            .ok_or("Could not access PowerShell input")?;

        stdin
            .write_all(script.as_bytes())
            .map_err(|e| format!("Could not send script: {}", e))?;
    }

    let output = child
        .wait_with_output()
        .map_err(|e| format!("Execution failed: {}", e))?;

    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();

    if !output.status.success() {
        return Err(format!("PowerShell returned an error:\n{}", stderr));
    }

    if !stderr.trim().is_empty() {
        eprintln!("PowerShell warning: {}", stderr);
    }

    Ok(stdout)
}

pub fn execute_command_with_timeout(script: &str, timeout: Duration) -> ExecutionResult {
    let mut child = match Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(error) => {
            return ExecutionResult {
                success: false,
                stdout: String::new(),
                stderr: format!("Could not start PowerShell: {error}"),
                timed_out: false,
                exit_code: None,
            };
        }
    };

    if let Some(stdin) = child.stdin.as_mut() {
        if let Err(error) = stdin.write_all(script.as_bytes()) {
            let _ = child.kill();
            return ExecutionResult {
                success: false,
                stdout: String::new(),
                stderr: format!("Could not send script: {error}"),
                timed_out: false,
                exit_code: None,
            };
        }
    }

    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let output = match child.wait_with_output() {
                    Ok(output) => output,
                    Err(error) => {
                        return ExecutionResult {
                            success: false,
                            stdout: String::new(),
                            stderr: format!("Execution failed: {error}"),
                            timed_out: false,
                            exit_code: status.code(),
                        };
                    }
                };
                let stdout = String::from_utf8_lossy(&output.stdout).to_string();
                let stderr = String::from_utf8_lossy(&output.stderr).to_string();
                return ExecutionResult {
                    success: status.success(),
                    stdout,
                    stderr,
                    timed_out: false,
                    exit_code: status.code(),
                };
            }
            Ok(None) if started.elapsed() >= timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return ExecutionResult {
                    success: false,
                    stdout: String::new(),
                    stderr: format!(
                        "PowerShell execution timed out after {} ms",
                        timeout.as_millis()
                    ),
                    timed_out: true,
                    exit_code: None,
                };
            }
            Ok(None) => thread::sleep(Duration::from_millis(20)),
            Err(error) => {
                let _ = child.kill();
                return ExecutionResult {
                    success: false,
                    stdout: String::new(),
                    stderr: format!("Execution failed: {error}"),
                    timed_out: false,
                    exit_code: None,
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_process_launch_reports_failure_without_success() {
        let result = execute_command_with_timeout(
            "Start-Process -FilePath 'OG_MISSING_EXECUTABLE_9B7C.exe'",
            Duration::from_secs(5),
        );
        assert!(!result.success);
        assert!(result.timed_out || result.exit_code.is_some() || !result.stderr.is_empty());
    }
}
