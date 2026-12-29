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
        let body = serde_json::json!({"name": self.config.model});
        let response = self.request("POST", "/api/show", Some(body))?;
        let value: serde_json::Value = serde_json::from_str(&response)
            .map_err(|error| format!("Invalid Ollama model response: {error}"))?;
        if value.get("details").is_none() && value.get("model_info").is_none() {
            return Err(format!(
                "Ollama model '{}' is unavailable",
                self.config.model
            ));
        }
        Ok(())
    }

    pub fn interpret(&self, text: &str) -> Result<String, String> {
        if text.trim().is_empty() || text.len() > 20_000 {
            return Err("Invalid interpretation request".into());
        }
        let prompt = format!(
            "You are a command interpreter, not a conversational assistant. Return only JSON with this exact shape: {{\"operations\":[{{\"intent\":\"LaunchApplication\",\"entities\":{{\"application\":\"Calculator\"}}}}],\"requires_clarification\":false,\"ambiguity\":null}}. Supported intents: LaunchApplication, CloseApplication, NavigateWebsite, SearchWeb, SearchFile, CreateFolder, CreateFile, CopyFile, MoveFile, RenameFile, DeleteFile, DeleteFolder, GetSystemProcesses, GetCpuUsage, GetMemoryUsage, GetDiskUsage, GetNetworkInformation, GetSystemInformation. Do not execute actions. Do not describe the result. Mark requires_clarification true when targets or arguments are unresolved. User command: {}",
            text.replace('\r', " ").replace('\n', " ")
        );
        let body = serde_json::json!({
            "model": self.config.model,
            "prompt": prompt,
            "stream": false,
            "format": "json",
            "options": {"temperature": 0}
        });
        let response = self.request("POST", "/api/generate", Some(body))?;
        let value: serde_json::Value = serde_json::from_str(&response)
            .map_err(|error| format!("Invalid Ollama generate response: {error}"))?;
        value
            .get("response")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| "Ollama generate response omitted response text".into())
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
        let response = String::from_utf8_lossy(&response).to_string();
        let status = response
            .lines()
            .next()
            .unwrap_or("HTTP/1.1 000")
            .split_whitespace()
            .nth(1)
            .unwrap_or("000");
        if status != "200" {
            return Err(format!("Ollama returned HTTP {status}"));
        }
        response
            .split("\r\n\r\n")
            .nth(1)
            .map(str::to_string)
            .ok_or_else(|| "Ollama returned a response without a JSON body".into())
    }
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
