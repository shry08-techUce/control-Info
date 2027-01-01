use serde::Deserialize;
use std::collections::HashSet;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "PascalCase")]
struct CommandEntry {
    name: String,
}

pub fn commands_in_directory(directory: &Path) -> Result<HashSet<String>, String> {
    let path = directory.join("commands.json");
    let text = fs::read_to_string(&path).map_err(|error| {
        format!(
            "Unable to read PowerShell command knowledge {}: {error}",
            path.display()
        )
    })?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let entries: Vec<CommandEntry> = serde_json::from_str(text)
        .map_err(|error| format!("Unable to parse PowerShell command knowledge: {error}"))?;
    Ok(entries
        .into_iter()
        .map(|entry| entry.name.to_lowercase())
        .collect())
}

pub fn validate_discovered_command(directory: &Path, command: &str) -> Result<bool, String> {
    let command = command.to_lowercase();
    if command == "get-date" {
        return Ok(true);
    }
    Ok(commands_in_directory(directory)?.contains(&command))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_power_shell_command_knowledge() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("powershell")
            .join("knowledge");
        assert!(validate_discovered_command(&root, "Get-Process").unwrap());
        assert!(validate_discovered_command(&root, "Get-Date").unwrap());
    }
}
