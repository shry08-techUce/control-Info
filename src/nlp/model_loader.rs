
mod serde_json {
    use std::collections::BTreeMap;

    #[derive(Clone, Debug, PartialEq)]
    pub enum Value {
        Null,
        Bool(bool),
        Number(String),
        String(String),
        Array(Vec<Value>),
        Object(BTreeMap<String, Value>),
    }

    impl Value {
        pub fn object(entries: Vec<(String, Value)>) -> Value {
            Value::Object(entries.into_iter().collect())
        }

        pub fn get(&self, key: &str) -> Option<&Value> {
            match self {
                Value::Object(map) => map.get(key),
                _ => None,
            }
        }

        pub fn as_str(&self) -> Option<&str> {
            match self {
                Value::String(value) => Some(value),
                _ => None,
            }
        }

        pub fn to_string(&self) -> String {
            match self {
                Value::Null => "null".to_string(),
                Value::Bool(value) => value.to_string(),
                Value::Number(value) => value.clone(),
                Value::String(value) => format!("{:?}", value),
                Value::Array(values) => {
                    format!("[{}]", values.iter().map(Value::to_string).collect::<Vec<_>>().join(","))
                }
                Value::Object(map) => {
                    let fields = map.iter()
                        .map(|(key, value)| format!("{}:{}", format!("{:?}", key), value.to_string()))
                        .collect::<Vec<_>>();
                    format!("{{{}}}", fields.join(","))
                }
            }
        }
    }

    impl From<&str> for Value { fn from(value: &str) -> Value { Value::String(value.to_string()) } }
    impl From<String> for Value { fn from(value: String) -> Value { Value::String(value) } }
    impl From<bool> for Value { fn from(value: bool) -> Value { Value::Bool(value) } }
    impl From<i64> for Value { fn from(value: i64) -> Value { Value::Number(value.to_string()) } }
    impl From<f64> for Value { fn from(value: f64) -> Value { Value::Number(value.to_string()) } }
    impl From<Vec<String>> for Value {
        fn from(values: Vec<String>) -> Value { Value::Array(values.into_iter().map(Value::from).collect()) }
    }

    macro_rules! json {
        ({ $( $key:literal : $value:expr ),* $(,)? }) => {
            Value::object(vec![$(( $key.to_string(), Value::from($value) ),)*])
        };
        ([ $( $value:expr ),* $(,)? ]) => {
            Value::Array(vec![$(Value::from($value)),*])
        };
        ($value:literal) => { Value::from($value) };
    }
    pub(crate) use json;

    pub fn from_slice(bytes: &[u8]) -> Result<Value, String> {
        let text = std::str::from_utf8(bytes).map_err(|error| error.to_string())?;
        let mut parser = Parser { text, index: 0 };
        let value = parser.parse_value()?;
        parser.skip_whitespace();
        if parser.index != text.len() {
            return Err("unexpected trailing data".to_string());
        }
        Ok(value)
    }

    struct Parser<'a> { text: &'a str, index: usize }

    impl Parser<'_> {
        fn skip_whitespace(&mut self) { while self.index < self.text.len() && self.text.as_bytes()[self.index].is_ascii_whitespace() { self.index += 1; } }

        fn parse_value(&mut self) -> Result<Value, String> {
            self.skip_whitespace();
            match self.text.as_bytes().get(self.index) {
                Some(b'{') => self.parse_object(),
                Some(b'[') => self.parse_array(),
                Some(b'"') => self.parse_string().map(Value::String),
                Some(b't') => { self.consume("true")?; Ok(Value::Bool(true)) }
                Some(b'f') => { self.consume("false")?; Ok(Value::Bool(false)) }
                Some(b'n') => { self.consume("null")?; Ok(Value::Null) }
                Some(b'-' | b'0'..=b'9') => self.parse_number(),
                _ => Err("invalid JSON value".to_string()),
            }
        }

        fn consume(&mut self, literal: &str) -> Result<(), String> {
            if self.text[self.index..].starts_with(literal) { self.index += literal.len(); Ok(()) } else { Err(format!("expected {}", literal)) }
        }

        fn parse_object(&mut self) -> Result<Value, String> {
            self.index += 1; self.skip_whitespace(); let mut map = BTreeMap::new();
            if self.text.as_bytes().get(self.index) == Some(&b'}') { self.index += 1; return Ok(Value::Object(map)); }
            loop {
                self.skip_whitespace();
                let key = self.parse_string()?;
                self.skip_whitespace();
                if self.text.as_bytes().get(self.index) != Some(&b':') { return Err("expected ':'".to_string()); }
                self.index += 1;
                map.insert(key, self.parse_value()?);
                self.skip_whitespace();
                match self.text.as_bytes().get(self.index) {
                    Some(b',') => { self.index += 1; }
                    Some(b'}') => { self.index += 1; break; }
                    _ => return Err("expected ',' or '}'".to_string()),
                }
            }
            Ok(Value::Object(map))
        }

        fn parse_array(&mut self) -> Result<Value, String> {
            self.index += 1; self.skip_whitespace(); let mut values = Vec::new();
            if self.text.as_bytes().get(self.index) == Some(&b']') { self.index += 1; return Ok(Value::Array(values)); }
            loop {
                values.push(self.parse_value()?); self.skip_whitespace();
                match self.text.as_bytes().get(self.index) {
                    Some(b',') => { self.index += 1; }
                    Some(b']') => { self.index += 1; break; }
                    _ => return Err("expected ',' or ']'".to_string()),
                }
            }
            Ok(Value::Array(values))
        }

        fn parse_string(&mut self) -> Result<String, String> {
            self.index += 1; let mut result = String::new();
            while self.index < self.text.len() {
                let byte = self.text.as_bytes()[self.index]; self.index += 1;
                match byte {
                    b'"' => return Ok(result),
                    b'\\' => {
                        let escaped = *self.text.as_bytes().get(self.index).ok_or("unterminated escape")?; self.index += 1;
                        match escaped { b'"' => result.push('"'), b'\\' => result.push('\\'), b'/' => result.push('/'), b'b' => result.push('\u{8}'), b'f' => result.push('\u{c}'), b'n' => result.push('\n'), b'r' => result.push('\r'), b't' => result.push('\t'), _ => return Err("invalid escape".to_string()) }
                    }
                    0..=0x1f => return Err("control character in string".to_string()),
                    _ => result.push(byte as char),
                }
            }
            Err("unterminated string".to_string())
        }

        fn parse_number(&mut self) -> Result<Value, String> {
            let start = self.index;
            if self.text.as_bytes()[self.index] == b'-' { self.index += 1; }
            while let Some(byte) = self.text.as_bytes().get(self.index) { if byte.is_ascii_digit() { self.index += 1; } else { break; } }
            if self.text.as_bytes().get(self.index) == Some(&b'.') { self.index += 1; while let Some(byte) = self.text.as_bytes().get(self.index) { if byte.is_ascii_digit() { self.index += 1; } else { break; } } }
            Ok(Value::Number(self.text[start..self.index].to_string()))
        }
    }
}

use serde_json::{json, Value};
use std::io::Write;
use std::process::{Command, Stdio};

pub fn classify_tokens(
    tokens: Vec<String>,
    context: &str,
) -> Result<Value, String> {

    let request = json!({
        "context": context,
        "tokens": tokens
    });

    let mut child = Command::new("python")
        .arg("scripts/predict_model.py")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Could not start Python: {}", e))?;

    {
        let stdin = child.stdin.as_mut()
            .ok_or("Could not open Python stdin")?;

        stdin.write_all(
            request.to_string().as_bytes()
        ).map_err(|e| e.to_string())?;
    }

    let output = child.wait_with_output()
        .map_err(|e| e.to_string())?;

    if !output.status.success() {
        return Err(
            String::from_utf8_lossy(&output.stderr).to_string()
        );
    }

    let response: Value = serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("Invalid Python response: {}", e))?;

    if let Some(error) = response.get("error") {
        return Err(error.to_string());
    }

    Ok(response)
}
