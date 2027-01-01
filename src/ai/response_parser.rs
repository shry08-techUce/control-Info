use super::prediction::UnifiedOperation;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct OllamaOperation {
    intent: String,
    #[serde(default)]
    entities: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    requires_clarification: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct OllamaResponse {
    operations: Vec<OllamaOperation>,
    #[serde(default)]
    requires_clarification: Option<bool>,
}

pub fn parse_command_response(raw: &str) -> Result<Vec<UnifiedOperation>, String> {
    let response: OllamaResponse =
        serde_json::from_str(raw).map_err(|error| format!("malformed_ollama_json: {error}"))?;
    if response.operations.len() > 16 {
        return Err("too_many_operations".into());
    }
    if response.requires_clarification == Some(true)
        || response
            .operations
            .iter()
            .any(|operation| operation.requires_clarification == Some(true))
    {
        return Ok(Vec::new());
    }

    let mut operations = Vec::new();
    for operation in response.operations {
        let intent = normalize_intent(&operation.intent)?;
        let entities = operation
            .entities
            .into_iter()
            .filter_map(|(name, value)| {
                let allowed = matches!(
                    name.as_str(),
                    "application"
                        | "website"
                        | "url"
                        | "query"
                        | "search_query"
                        | "file"
                        | "filepath"
                        | "folder"
                        | "folder_name"
                        | "source"
                        | "destination"
                        | "location"
                        | "process"
                        | "resource"
                );
                if !allowed {
                    return None;
                }
                match value {
                    serde_json::Value::String(value) => Some(Ok((name, value))),
                    _ => Some(Err(format!(
                        "invalid_entity_value: entity '{name}' must be a string"
                    ))),
                }
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?;
        operations.push(UnifiedOperation {
            intent,
            entities,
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
        "APP_LAUNCH" | "LAUNCH_APPLICATION" | "OPEN_APPLICATION" | "LAUNCHAPPLICATION" => {
            "LaunchApplication"
        }
        "APP_CLOSE" | "CLOSE_APPLICATION" | "CLOSEAPPLICATION" => "CloseApplication",
        "WEB_OPEN" | "OPEN_WEBSITE" | "NAVIGATE_WEBSITE" | "NAVIGATEWEBSITE" => "NavigateWebsite",
        "WEB_SEARCH" | "SEARCH_WEB" | "SEARCHWEB" => "SearchWeb",
        "FILE_SEARCH" | "SEARCH_FILE" | "SEARCHFILE" => "SearchFile",
        "FOLDER_CREATE" | "CREATE_FOLDER" | "CREATEFOLDER" => "CreateFolder",
        "FILE_CREATE" | "CREATE_FILE" | "CREATEFILE" => "CreateFile",
        "FILE_COPY" | "COPY_FILE" | "COPYFILE" => "CopyFile",
        "FILE_MOVE" | "MOVE_FILE" | "MOVEFILE" => "MoveFile",
        "FILE_RENAME" | "RENAME_FILE" | "RENAMEFILE" => "RenameFile",
        "FILE_DELETE" | "DELETE_FILE" | "DELETEFILE" => "DeleteFile",
        "FOLDER_DELETE" | "DELETE_FOLDER" | "DELETEFOLDER" => "DeleteFolder",
        "PROCESS_LIST" | "GET_SYSTEM_PROCESSES" | "GETSYSTEMPROCESSES" => "GetSystemProcesses",
        "CPU_USAGE" | "GET_CPU_USAGE" | "GETCPUUSAGE" => "GetCpuUsage",
        "MEMORY_USAGE" | "GET_MEMORY_USAGE" | "GETMEMORYUSAGE" => "GetMemoryUsage",
        "DISK_USAGE" | "GET_DISK_USAGE" | "GETDISKUSAGE" => "GetDiskUsage",
        "NETWORK_STATUS" | "GET_NETWORK_INFORMATION" | "GETNETWORKINFORMATION" => {
            "GetNetworkInformation"
        }
        "SYSTEM_INFORMATION" | "GET_SYSTEM_INFORMATION" | "GETSYSTEMINFORMATION" => {
            "GetSystemInformation"
        }
        "SYSTEM_TIME" | "GET_SYSTEM_TIME" | "CURRENT_TIME" | "GETSYSTEMTIME" => "GetSystemTime",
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

    #[test]
    fn accepts_clarification_metadata_placed_inside_operation() {
        let raw = r#"{"operations":[{"intent":"GetSystemTime","entities":{},"requires_clarification":false,"ambiguity":null}]}"#;
        let operations = parse_command_response(raw).expect("response should normalize");
        assert_eq!(operations[0].intent, "GetSystemTime");
    }

    #[test]
    fn ignores_non_schema_fields_inside_entities() {
        let raw = r#"{"operations":[{"intent":"APP_LAUNCH","entities":{"application":"Chrome","intentType":"Application","ambiguityType":"Ambiguous"}}],"requires_clarification":false}"#;
        let operations = parse_command_response(raw).expect("known entity should be retained");
        assert_eq!(operations[0].entities.len(), 1);
        assert_eq!(operations[0].entities["application"], "Chrome");
    }
}
