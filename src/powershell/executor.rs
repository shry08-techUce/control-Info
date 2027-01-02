use std::io::{Read, Write};
use std::process::{Child, Command, Stdio};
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

    if let Err(error) = write_script_and_close(&mut child, script) {
        let cleanup = terminate_and_reap(&mut child);
        return Err(with_cleanup_error(
            format!("Could not send script: {error}"),
            cleanup,
        ));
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

    let stdout = child.stdout.take().expect("stdout was configured as piped");
    let stderr = child.stderr.take().expect("stderr was configured as piped");
    let stdout_reader = thread::spawn(move || read_to_end(stdout));
    let stderr_reader = thread::spawn(move || read_to_end(stderr));

    if let Err(error) = write_script_and_close(&mut child, script) {
        let cleanup = terminate_and_reap(&mut child);
        let (stdout, stderr, output_error) = collect_output(stdout_reader, stderr_reader);
        let message = append_error(
            with_cleanup_error(format!("Could not send script: {error}"), cleanup),
            Some(&stderr),
        );
        return ExecutionResult {
            success: false,
            stdout,
            stderr: append_error(message, output_error.as_deref()),
            timed_out: false,
            exit_code: None,
        };
    }

    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let (stdout, stderr, output_error) = collect_output(stdout_reader, stderr_reader);
                let stderr = append_error(stderr, output_error.as_deref());
                return ExecutionResult {
                    success: status.success() && output_error.is_none(),
                    stdout,
                    stderr,
                    timed_out: false,
                    exit_code: status.code(),
                };
            }
            Ok(None) if started.elapsed() >= timeout => {
                let cleanup = terminate_and_reap(&mut child);
                let (stdout, stderr, output_error) = collect_output(stdout_reader, stderr_reader);
                let timeout_message = format!(
                    "PowerShell execution timed out after {} ms",
                    timeout.as_millis()
                );
                return ExecutionResult {
                    success: false,
                    stdout,
                    stderr: append_error(
                        append_error(with_cleanup_error(timeout_message, cleanup), Some(&stderr)),
                        output_error.as_deref(),
                    ),
                    timed_out: true,
                    exit_code: None,
                };
            }
            Ok(None) => thread::sleep(Duration::from_millis(20)),
            Err(error) => {
                let cleanup = terminate_and_reap(&mut child);
                let (stdout, stderr, output_error) = collect_output(stdout_reader, stderr_reader);
                return ExecutionResult {
                    success: false,
                    stdout,
                    stderr: append_error(
                        format!(
                            "{}\n{}",
                            with_cleanup_error(format!("Execution failed: {error}"), cleanup),
                            stderr
                        ),
                        output_error.as_deref(),
                    ),
                    timed_out: false,
                    exit_code: None,
                };
            }
        }
    }
}

fn write_script_and_close(child: &mut Child, script: &str) -> std::io::Result<()> {
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| std::io::Error::other("Could not access PowerShell input"))?;
    stdin.write_all(script.as_bytes())?;
    stdin.write_all(b"\n")?;
    drop(stdin);
    Ok(())
}

fn read_to_end(mut reader: impl Read) -> std::io::Result<Vec<u8>> {
    let mut output = Vec::new();
    reader.read_to_end(&mut output)?;
    Ok(output)
}

fn collect_output(
    stdout_reader: thread::JoinHandle<std::io::Result<Vec<u8>>>,
    stderr_reader: thread::JoinHandle<std::io::Result<Vec<u8>>>,
) -> (String, String, Option<String>) {
    let (stdout, stdout_error) = join_reader(stdout_reader);
    let (stderr, stderr_error) = join_reader(stderr_reader);
    let error = [stdout_error, stderr_error]
        .into_iter()
        .flatten()
        .reduce(|left, right| format!("{left}; {right}"));
    (stdout, stderr, error)
}

fn join_reader(reader: thread::JoinHandle<std::io::Result<Vec<u8>>>) -> (String, Option<String>) {
    match reader.join() {
        Ok(Ok(bytes)) => (String::from_utf8_lossy(&bytes).into_owned(), None),
        Ok(Err(error)) => (
            String::new(),
            Some(format!("Could not read PowerShell output: {error}")),
        ),
        Err(_) => (
            String::new(),
            Some("PowerShell output reader thread failed".into()),
        ),
    }
}

fn terminate_and_reap(child: &mut Child) -> Option<String> {
    let kill_error = child
        .kill()
        .err()
        .map(|error| format!("kill failed: {error}"));
    let wait_error = child
        .wait()
        .err()
        .map(|error| format!("wait failed: {error}"));
    [kill_error, wait_error]
        .into_iter()
        .flatten()
        .reduce(|left, right| format!("{left}; {right}"))
}

fn with_cleanup_error(message: String, cleanup_error: Option<String>) -> String {
    match cleanup_error {
        Some(error) => format!("{message}; child cleanup error: {error}"),
        None => message,
    }
}

fn append_error(message: String, additional: Option<&str>) -> String {
    match additional {
        Some(error) if !error.is_empty() => format!("{message}\n{error}"),
        _ => message,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    fn run_powershell(script: &str, timeout: Duration) -> ExecutionResult {
        execute_command_with_timeout(script, timeout)
    }

    #[cfg(windows)]
    #[test]
    fn captures_write_output_and_get_date() {
        let output = execute_command("Write-Output 'OG_EXECUTOR_OK'; Get-Date -Format yyyy")
            .expect("PowerShell commands should execute");
        assert!(output.contains("OG_EXECUTOR_OK"));
        assert!(output.contains("202"));
    }

    #[cfg(windows)]
    #[test]
    fn captures_stdout_and_stderr() {
        let result = run_powershell(
            "[Console]::Out.WriteLine('stdout marker'); [Console]::Error.WriteLine('stderr marker')",
            Duration::from_secs(5),
        );
        assert!(result.success, "{result:?}");
        assert!(result.stdout.contains("stdout marker"));
        assert!(result.stderr.contains("stderr marker"));
    }

    #[cfg(windows)]
    #[test]
    fn start_process_returns_without_waiting_for_child_application() {
        let result = run_powershell(
            "$app = Start-Process -FilePath $env:ComSpec -ArgumentList '/c ping -n 11 127.0.0.1 >nul' -WindowStyle Hidden -PassThru; Stop-Process -Id $app.Id -Force; Write-Output 'launch returned'",
            Duration::from_secs(5),
        );
        assert!(result.success, "{result:?}");
        assert!(result.stdout.contains("launch returned"));
    }

    #[cfg(windows)]
    #[test]
    fn missing_process_launch_reports_failure_without_success() {
        let result = run_powershell(
            "$ErrorActionPreference = 'Stop'; Start-Process -FilePath 'OG_MISSING_EXECUTABLE_9B7C.exe'",
            Duration::from_secs(5),
        );
        assert!(!result.success);
        assert!(!result.timed_out);
        assert!(result.exit_code.is_some() || !result.stderr.is_empty());
    }

    #[cfg(windows)]
    #[test]
    fn timeout_kills_and_reaps_the_powershell_child() {
        let result = run_powershell(
            "[Console]::Out.WriteLine($PID); [Console]::Out.Flush(); Start-Sleep -Seconds 10",
            Duration::from_secs(3),
        );
        assert!(result.timed_out);
        let process_id = result.stdout.trim().parse::<u32>().expect("PID captured");
        let check = run_powershell(
            &format!(
                "Get-Process -Id {process_id} -ErrorAction SilentlyContinue | ForEach-Object {{ exit 1 }}; exit 0"
            ),
            Duration::from_secs(5),
        );
        assert!(
            check.success,
            "PowerShell child {process_id} still exists: {check:?}"
        );
    }
}
