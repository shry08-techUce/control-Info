use super::model_config::OllamaConfig;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OllamaClient {
    pub config: OllamaConfig,
}

impl OllamaClient {
    pub fn new(config: OllamaConfig) -> Result<Self, String> {
        Ok(Self {
            config: config.validate()?,
        })
    }

    pub fn from_environment() -> Result<Self, String> {
        Self::new(OllamaConfig::from_environment()?)
    }

    pub fn check_available(&self) -> Result<(), String> {
        let response = self.request("GET", "/api/tags", None)?;
        let value: serde_json::Value = serde_json::from_str(&response)
            .map_err(|error| format!("Invalid Ollama tags response: {error}"))?;
        if value.get("models").is_none() {
            return Err("Ollama tags response omitted models".into());
        }
        Ok(())
    }

    pub fn check_model(&self) -> Result<(), String> {
        let tags = self.request("GET", "/api/tags", None)?;
        let tags: serde_json::Value = serde_json::from_str(&tags)
            .map_err(|error| format!("Invalid Ollama tags JSON: {error}"))?;
        let installed = tags
            .get("models")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|models| {
                models.iter().any(|model| {
                    model
                        .get("name")
                        .and_then(serde_json::Value::as_str)
                        .is_some_and(|name| name == self.config.model)
                })
            });
        if !installed {
            return Err(format!(
                "Ollama model '{}' was not found in /api/tags",
                self.config.model
            ));
        }

        let body = serde_json::json!({"name": self.config.model});
        let response = self.request("POST", "/api/show", Some(body))?;
        let value: serde_json::Value = serde_json::from_str(&response)
            .map_err(|error| format!("Invalid Ollama /api/show JSON: {error}"))?;
        if let Some(error) = value.get("error").and_then(serde_json::Value::as_str) {
            return Err(format!(
                "Ollama could not inspect model '{}': {error}",
                self.config.model
            ));
        }
        if value.get("details").is_none() && value.get("model_info").is_none() {
            return Err(format!(
                "Ollama /api/show response omitted model metadata for '{}'",
                self.config.model
            ));
        }
        Ok(())
    }

    pub fn interpret(&self, text: &str) -> Result<String, String> {
        if text.trim().is_empty() || text.len() > 20_000 {
            return Err("Invalid interpretation request".into());
        }
        let system_prompt = "Interpret one Windows command for OG. You are not a conversational assistant. Return only JSON with shape {\"operations\":[{\"intent\":\"LaunchApplication\",\"entities\":{\"application\":\"Chrome\"}}],\"requires_clarification\":false,\"ambiguity\":null}. Example: open chrome => that JSON. Example: time => {\"operations\":[{\"intent\":\"GetSystemTime\",\"entities\":{}}],\"requires_clarification\":false,\"ambiguity\":null}. Supported intents: LaunchApplication, CloseApplication, NavigateWebsite, SearchWeb, SearchFile, CreateFolder, CreateFile, CopyFile, MoveFile, RenameFile, DeleteFile, DeleteFolder, GetSystemProcesses, GetCpuUsage, GetMemoryUsage, GetDiskUsage, GetNetworkInformation, GetSystemInformation, GetSystemTime. If unclear or unsupported, use empty operations and requires_clarification=true. Do not execute commands or add explanations.";
        let body = serde_json::json!({
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text}
            ],
            "stream": false,
            "format": "json",
            "options": {"temperature": 0, "num_predict": 180}
        });
        let response = self.request("POST", "/api/chat", Some(body))?;
        parse_chat_response(&response)
    }

    fn request(
        &self,
        method: &str,
        path: &str,
        body: Option<serde_json::Value>,
    ) -> Result<String, String> {
        let url = self.config.base_url.trim_end_matches('/');
        let (host, port) = parse_http_origin(url)?;
        let addresses = (host.as_str(), port)
            .to_socket_addrs()
            .map_err(|error| format!("Cannot resolve Ollama address: {error}"))?;
        let mut stream = None;
        let mut last_error = None;
        for address in addresses {
            match TcpStream::connect_timeout(&address, self.config.timeout) {
                Ok(value) => {
                    stream = Some(value);
                    break;
                }
                Err(error) => last_error = Some(error),
            }
        }
        let mut stream = stream.ok_or_else(|| {
            format!(
                "Cannot connect to Ollama: {}",
                last_error
                    .map(|error| error.to_string())
                    .unwrap_or_else(|| "unknown network error".into())
            )
        })?;
        stream
            .set_read_timeout(Some(self.config.timeout))
            .map_err(|error| format!("Cannot set Ollama timeout: {error}"))?;
        stream
            .set_write_timeout(Some(self.config.timeout))
            .map_err(|error| format!("Cannot set Ollama timeout: {error}"))?;

        let body = body
            .map(|value| serde_json::to_string(&value).unwrap_or_else(|_| "{}".into()))
            .unwrap_or_default();
        let request = format!(
            "{method} {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\nAccept: application/json\r\n{}",
            if body.is_empty() {
                "\r\n".to_string()
            } else {
                format!(
                    "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    body.len(),
                    body
                )
            }
        );
        stream
            .write_all(request.as_bytes())
            .map_err(|error| format!("Cannot send Ollama request: {error}"))?;

        let mut response = Vec::new();
        stream
            .read_to_end(&mut response)
            .map_err(|error| format!("Cannot read Ollama response: {error}"))?;
        parse_http_response(&response)
    }
}

fn parse_http_response(response: &[u8]) -> Result<String, String> {
    let headers_end = response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .ok_or_else(|| "Ollama returned a response without HTTP headers".to_string())?;
    let headers = std::str::from_utf8(&response[..headers_end])
        .map_err(|error| format!("Invalid Ollama HTTP headers: {error}"))?;
    let body = &response[headers_end + 4..];
    let status = headers
        .lines()
        .next()
        .unwrap_or("HTTP/1.1 000")
        .split_whitespace()
        .nth(1)
        .unwrap_or("000");
    if status != "200" {
        let body = if headers.lines().any(|line| {
            line.split_once(':').is_some_and(|(name, value)| {
                name.eq_ignore_ascii_case("Transfer-Encoding")
                    && value.trim().eq_ignore_ascii_case("chunked")
            })
        }) {
            decode_chunked_body(body)?
        } else {
            String::from_utf8_lossy(body).into_owned()
        };
        let detail = serde_json::from_str::<serde_json::Value>(&body)
            .ok()
            .and_then(|value| {
                value
                    .get("error")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_string)
            })
            .unwrap_or(body);
        return Err(format!("Ollama returned HTTP {status}: {detail}"));
    }
    if headers.lines().any(|line| {
        line.split_once(':').is_some_and(|(name, value)| {
            name.eq_ignore_ascii_case("Transfer-Encoding")
                && value.trim().eq_ignore_ascii_case("chunked")
        })
    }) {
        decode_chunked_body(body)
    } else {
        String::from_utf8(body.to_vec())
            .map_err(|error| format!("Ollama returned non-UTF-8 JSON: {error}"))
    }
}

fn decode_chunked_body(bytes: &[u8]) -> Result<String, String> {
    let mut offset = 0;
    let mut decoded = Vec::new();
    loop {
        let size_line_end = bytes[offset..]
            .windows(2)
            .position(|window| window == b"\r\n")
            .map(|relative| offset + relative)
            .ok_or_else(|| "Malformed chunked Ollama response: missing chunk size".to_string())?;
        let size_line = std::str::from_utf8(&bytes[offset..size_line_end])
            .map_err(|error| format!("Invalid chunk size encoding: {error}"))?;
        let size = size_line
            .split(';')
            .next()
            .and_then(|value| usize::from_str_radix(value.trim(), 16).ok())
            .ok_or_else(|| "Malformed chunked Ollama response: invalid chunk size".to_string())?;
        offset = size_line_end + 2;
        if size == 0 {
            break;
        }
        let chunk_end = offset
            .checked_add(size)
            .filter(|end| *end + 2 <= bytes.len())
            .ok_or_else(|| "Malformed chunked Ollama response: truncated chunk".to_string())?;
        decoded.extend_from_slice(&bytes[offset..chunk_end]);
        if &bytes[chunk_end..chunk_end + 2] != b"\r\n" {
            return Err("Malformed chunked Ollama response: missing chunk terminator".into());
        }
        offset = chunk_end + 2;
    }
    String::from_utf8(decoded).map_err(|error| format!("Ollama returned non-UTF-8 JSON: {error}"))
}

#[cfg(test)]
fn parse_generate_response(body: &str) -> Result<String, String> {
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(body) {
        return generate_response_text(&value);
    }

    let mut response_text = String::new();
    let mut parsed_any = false;
    for line in body.lines().filter(|line| !line.trim().is_empty()) {
        let value: serde_json::Value = serde_json::from_str(line)
            .map_err(|error| format!("Invalid streamed Ollama /api/generate JSON: {error}"))?;
        parsed_any = true;
        if let Some(text) = value.get("response").and_then(serde_json::Value::as_str) {
            response_text.push_str(text);
        }
        if let Some(error) = value.get("error").and_then(serde_json::Value::as_str) {
            return Err(format!("Ollama generation failed: {error}"));
        }
    }
    if !parsed_any {
        return Err("Ollama /api/generate returned an empty response".into());
    }
    if response_text.is_empty() {
        return Err("Ollama generate response omitted response text".into());
    }
    Ok(response_text)
}

#[cfg(test)]
fn generate_response_text(value: &serde_json::Value) -> Result<String, String> {
    if let Some(error) = value.get("error").and_then(serde_json::Value::as_str) {
        return Err(format!("Ollama generation failed: {error}"));
    }
    value
        .get("response")
        .and_then(serde_json::Value::as_str)
        .filter(|response| !response.is_empty())
        .map(str::to_string)
        .ok_or_else(|| "Ollama generate response omitted response text".into())
}

fn parse_chat_response(body: &str) -> Result<String, String> {
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(body) {
        return chat_response_text(&value);
    }

    let mut content = String::new();
    let mut parsed_any = false;
    for line in body.lines().filter(|line| !line.trim().is_empty()) {
        let value: serde_json::Value = serde_json::from_str(line)
            .map_err(|error| format!("Invalid streamed Ollama /api/chat JSON: {error}"))?;
        parsed_any = true;
        if let Some(text) = value
            .get("message")
            .and_then(|message| message.get("content"))
            .and_then(serde_json::Value::as_str)
        {
            content.push_str(text);
        }
        if let Some(error) = value.get("error").and_then(serde_json::Value::as_str) {
            return Err(format!("Ollama chat failed: {error}"));
        }
    }
    if !parsed_any {
        return Err("Ollama /api/chat returned an empty response".into());
    }
    if content.is_empty() {
        return Err("Ollama chat response omitted message content".into());
    }
    Ok(content)
}

fn chat_response_text(value: &serde_json::Value) -> Result<String, String> {
    if let Some(error) = value.get("error").and_then(serde_json::Value::as_str) {
        return Err(format!("Ollama chat failed: {error}"));
    }
    value
        .get("message")
        .and_then(|message| message.get("content"))
        .and_then(serde_json::Value::as_str)
        .filter(|content| !content.is_empty())
        .map(str::to_string)
        .ok_or_else(|| "Ollama chat response omitted message content".into())
}

fn parse_http_origin(url: &str) -> Result<(String, u16), String> {
    let without_scheme = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .ok_or_else(|| "Invalid Ollama URL".to_string())?;
    let host_port = without_scheme.split('/').next().unwrap_or(without_scheme);
    if host_port.starts_with('[') {
        let (host, rest) = host_port
            .split_once(']')
            .ok_or_else(|| "Invalid IPv6 Ollama URL".to_string())?;
        let port = rest
            .strip_prefix(':')
            .and_then(|value| value.parse().ok())
            .unwrap_or(11434);
        return Ok((host.trim_start_matches('[').to_string(), port));
    }

    if let Some((host, port)) = host_port.rsplit_once(':')
        && !host.contains(':')
    {
        let port = port
            .parse::<u16>()
            .map_err(|_| "Invalid Ollama port".to_string())?;
        return Ok((host.to_string(), port));
    }
    Ok((host_port.to_string(), 11434))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_chunked_http_json_body() {
        let mut response =
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n7\r\n{\"x\":\"".to_vec();
        response.extend_from_slice(&[0xe7, b'\r', b'\n']);
        response.extend_from_slice(b"4\r\n\x8c\xab\"}\r\n0\r\n\r\n");
        assert_eq!(parse_http_response(&response).unwrap(), "{\"x\":\"猫\"}");
    }

    #[test]
    fn reports_http_error_body_without_mislabeling_it_as_connectivity() {
        let response =
            b"HTTP/1.1 404 Not Found\r\nContent-Length: 19\r\n\r\n{\"error\":\"missing\"}";
        assert!(
            parse_http_response(response)
                .unwrap_err()
                .contains("HTTP 404")
        );
    }

    #[test]
    fn parses_non_streaming_generate_json() {
        let body = r#"{"response":"{\"operations\":[]}","done":true}"#;
        assert_eq!(
            parse_generate_response(body).unwrap(),
            "{\"operations\":[]}"
        );
    }

    #[test]
    fn joins_streamed_generate_json_lines() {
        let body = "{\"response\":\"{\\\"operations\\\":[\",\"done\":false}\n{\"response\":\"{}],\\\"requires_clarification\\\":false}\",\"done\":true}\n";
        assert_eq!(
            parse_generate_response(body).unwrap(),
            "{\"operations\":[{}],\"requires_clarification\":false}"
        );
    }

    #[test]
    fn parses_non_streaming_chat_response() {
        let body =
            r#"{"message":{"role":"assistant","content":"{\"operations\":[]}"},"done":true}"#;
        assert_eq!(parse_chat_response(body).unwrap(), "{\"operations\":[]}");
    }

    #[test]
    fn joins_streamed_chat_message_content() {
        let body = "{\"message\":{\"content\":\"{\\\"operations\\\":[\"},\"done\":false}\n{\"message\":{\"content\":\"{}],\\\"requires_clarification\\\":false}\"},\"done\":true}\n";
        assert_eq!(
            parse_chat_response(body).unwrap(),
            "{\"operations\":[{}],\"requires_clarification\":false}"
        );
    }

    #[test]
    fn live_local_ollama_api_is_usable_when_explicitly_requested() {
        if !std::env::var("OG_TEST_OLLAMA_INTEGRATION")
            .is_ok_and(|value| matches!(value.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        {
            return;
        }
        let client = OllamaClient::from_environment().expect("valid Ollama config");
        client.check_available().expect("Ollama health check");
        client.check_model().expect("configured model is installed");
        let response = client.interpret("time").expect("model inference");
        let parsed = super::super::response_parser::parse_command_response(&response)
            .expect("model response should be valid or produce a distinct parser error");
        assert_eq!(
            parsed.first().map(|op| op.intent.as_str()),
            Some("GetSystemTime")
        );
    }
}
