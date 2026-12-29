use super::prediction::UnifiedOperation;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct OllamaOperation {
    intent: String,
    entities: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct OllamaResponse {
    operations: Vec<OllamaOperation>,
    requires_clarification: bool,
    #[serde(default)]
    ambiguity: Option<String>,
}

pub fn parse_command_response(raw: &str) -> Result<Vec<UnifiedOperation>, String> {
    let response: OllamaResponse =
        serde_json::from_str(raw).map_err(|error| format!("malformed_ollama_json: {error}"))?;
    if response.operations.len() > 16 {
        return Err("too_many_operations".into());
    }
    if response.requires_clarification {
        return Ok(Vec::new());
    }

    let mut operations = Vec::new();
    for operation in response.operations {
        let intent = normalize_intent(&operation.intent)?;
        operations.push(UnifiedOperation {
            intent,
            entities: operation.entities,
            confidence: 0.75,
        });
    }
    if operations.is_empty() {
        return Err("unsupported_command".into());
    }
    Ok(operations)
}

fn normalize_intent(intent: &str) -> Result<String, String> {
    let normalized = match intent
        .trim()
        .to_ascii_uppercase()
        .replace('-', "_")
        .as_str()
    {
        "APP_LAUNCH" | "LAUNCH_APPLICATION" | "OPEN_APPLICATION" => "LaunchApplication",
        "APP_CLOSE" | "CLOSE_APPLICATION" => "CloseApplication",
        "WEB_OPEN" | "OPEN_WEBSITE" | "NAVIGATE_WEBSITE" => "NavigateWebsite",
        "WEB_SEARCH" | "SEARCH_WEB" => "SearchWeb",
        "FILE_SEARCH" | "SEARCH_FILE" => "SearchFile",
        "FOLDER_CREATE" | "CREATE_FOLDER" => "CreateFolder",
        "FILE_CREATE" | "CREATE_FILE" => "CreateFile",
        "FILE_COPY" | "COPY_FILE" => "CopyFile",
        "FILE_MOVE" | "MOVE_FILE" => "MoveFile",
        "FILE_RENAME" | "RENAME_FILE" => "RenameFile",
        "FILE_DELETE" | "DELETE_FILE" => "DeleteFile",
        "FOLDER_DELETE" | "DELETE_FOLDER" => "DeleteFolder",
        "PROCESS_LIST" | "GET_SYSTEM_PROCESSES" => "GetSystemProcesses",
        "CPU_USAGE" | "GET_CPU_USAGE" => "GetCpuUsage",
        "MEMORY_USAGE" | "GET_MEMORY_USAGE" => "GetMemoryUsage",
        "DISK_USAGE" | "GET_DISK_USAGE" => "GetDiskUsage",
        "NETWORK_STATUS" | "GET_NETWORK_INFORMATION" => "GetNetworkInformation",
        "SYSTEM_INFORMATION" | "GET_SYSTEM_INFORMATION" => "GetSystemInformation",
        _ => return Err(format!("unsupported_intent:{intent}")),
    };
    Ok(normalized.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_supported_multi_operation_json() {
        let raw = r#"{"operations":[{"intent":"APP_LAUNCH","entities":{"application":"Chrome"}},{"intent":"WEB_SEARCH","entities":{"query":"Blender tutorials"}}],"requires_clarification":false,"ambiguity":null}"#;
        let operations = parse_command_response(raw).expect("valid response should parse");
        assert_eq!(operations.len(), 2);
        assert_eq!(operations[0].intent, "LaunchApplication");
        assert_eq!(operations[0].entities["application"], "Chrome");
        assert_eq!(operations[1].intent, "SearchWeb");
    }

    #[test]
    fn rejects_malformed_json() {
        assert!(
            parse_command_response("{not json")
                .unwrap_err()
                .starts_with("malformed_ollama_json")
        );
    }

    #[test]
    fn rejects_unknown_intent() {
        let raw = r#"{"operations":[{"intent":"SEND_PRIVATE_MESSAGE","entities":{}}],"requires_clarification":false}"#;
        assert!(
            parse_command_response(raw)
                .unwrap_err()
                .contains("unsupported_intent")
        );
    }

    #[test]
    fn clarification_returns_no_operations() {
        let raw =
            r#"{"operations":[],"requires_clarification":true,"ambiguity":"Which application"}"#;
        assert!(parse_command_response(raw).unwrap().is_empty());
    }
}
