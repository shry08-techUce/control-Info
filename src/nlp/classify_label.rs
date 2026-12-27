use serde::de::{self, Visitor};
use serde::ser::Serializer;
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenLabel {
    Action,
    Application,
    Browser,
    WebsiteLink,
    Domain,
    File,
    Folder,
    FilePath,
    SystemResource,
    Location,
    DateTime,
    Number,
    Person,
    Connector,
    ProgrammingLanguage,
    EmailAddress,
    Process,
    Custom(String),
    Unknown,
}

impl TokenLabel {
    pub fn from_name(name: &str) -> Self {
        match name {
            "Action" => Self::Action,
            "Application" => Self::Application,
            "Browser" => Self::Browser,
            "WebsiteLink" => Self::WebsiteLink,
            "Domain" => Self::Domain,
            "File" => Self::File,
            "Folder" => Self::Folder,
            "FilePath" => Self::FilePath,
            "SystemResource" => Self::SystemResource,
            "Location" => Self::Location,
            "DateTime" => Self::DateTime,
            "Number" => Self::Number,
            "Person" => Self::Person,
            "Connector" => Self::Connector,
            "ProgrammingLanguage" => Self::ProgrammingLanguage,
            "EmailAddress" => Self::EmailAddress,
            "Process" => Self::Process,
            "Unknown" => Self::Unknown,
            _ => Self::Custom(name.to_owned()),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::Action => "Action",
            Self::Application => "Application",
            Self::Browser => "Browser",
            Self::WebsiteLink => "WebsiteLink",
            Self::Domain => "Domain",
            Self::File => "File",
            Self::Folder => "Folder",
            Self::FilePath => "FilePath",
            Self::SystemResource => "SystemResource",
            Self::Location => "Location",
            Self::DateTime => "DateTime",
            Self::Number => "Number",
            Self::Person => "Person",
            Self::Connector => "Connector",
            Self::ProgrammingLanguage => "ProgrammingLanguage",
            Self::EmailAddress => "EmailAddress",
            Self::Process => "Process",
            Self::Custom(name) => name,
            Self::Unknown => "Unknown",
        }
    }

    pub(crate) fn legacy_class_index(&self) -> usize {
        match self {
            Self::Action => 0,
            Self::Application => 1,
            Self::Browser => 2,
            Self::WebsiteLink => 3,
            Self::Domain => 4,
            Self::File => 5,
            Self::Folder => 6,
            Self::FilePath => 7,
            Self::SystemResource => 8,
            Self::Location => 9,
            Self::DateTime => 10,
            Self::Number => 11,
            Self::Person => 12,
            Self::Connector => 13,
            Self::ProgrammingLanguage => 14,
            Self::EmailAddress => 15,
            Self::Process => 16,
            Self::Custom(_) | Self::Unknown => 17,
        }
    }
}

impl Serialize for TokenLabel {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

struct TokenLabelVisitor;

impl Visitor<'_> for TokenLabelVisitor {
    type Value = TokenLabel;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a label name string")
    }

    fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(TokenLabel::from_name(value))
    }

    fn visit_string<E>(self, value: String) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(TokenLabel::from_name(&value))
    }
}

impl<'de> Deserialize<'de> for TokenLabel {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_string(TokenLabelVisitor)
    }
}

pub(super) fn classify_token(token: &str) -> TokenLabel {
    let token_lower = token.to_lowercase();

    if is_action(&token_lower) {
        TokenLabel::Action
    } else if is_application(&token_lower) {
        TokenLabel::Application
    } else if is_browser(&token_lower) {
        TokenLabel::Browser
    } else if is_website_link(&token_lower) {
        TokenLabel::WebsiteLink
    } else if is_email_address(&token_lower) {
        TokenLabel::EmailAddress
    } else if is_file_path(&token_lower) {
        TokenLabel::FilePath
    } else if is_domain(&token_lower) {
        TokenLabel::Domain
    } else if is_folder(&token_lower) {
        TokenLabel::Folder
    } else if is_file(&token_lower) {
        TokenLabel::File
    } else if is_system_resource(&token_lower) {
        TokenLabel::SystemResource
    } else if is_location(&token_lower) {
        TokenLabel::Location
    } else if is_date_time(&token_lower) {
        TokenLabel::DateTime
    } else if is_number(&token_lower) {
        TokenLabel::Number
    } else if is_person(&token_lower) {
        TokenLabel::Person
    } else if is_connector(&token_lower) {
        TokenLabel::Connector
    } else if is_programming_language(&token_lower) {
        TokenLabel::ProgrammingLanguage
    } else {
        TokenLabel::Unknown
    }
}

fn is_email_address(token: &str) -> bool {
    let Some((local, domain)) = token.split_once('@') else {
        return false;
    };
    !local.is_empty()
        && !domain.is_empty()
        && domain.contains('.')
        && !domain.starts_with('.')
        && !domain.ends_with('.')
        && !token.chars().any(char::is_whitespace)
}
fn is_action(token: &str) -> bool {
    ["run", "open", "execute", "start", "launch"].contains(&token)
}
fn is_application(token: &str) -> bool {
    ["notepad", "calculator", "chrome", "firefox"].contains(&token)
}
fn is_browser(token: &str) -> bool {
    ["chrome", "firefox", "safari", "edge"].contains(&token)
}
fn is_website_link(token: &str) -> bool {
    token.starts_with("http://") || token.starts_with("https://") || token.starts_with("www.")
}
fn is_domain(token: &str) -> bool {
    token.contains(".com") || token.contains(".org") || token.contains(".net")
}
fn is_file(token: &str) -> bool {
    token.ends_with(".txt") || token.ends_with(".pdf") || token.ends_with(".docx")
}
fn is_folder(token: &str) -> bool {
    token.ends_with("/") || token.ends_with("\\")
}
fn is_file_path(token: &str) -> bool {
    token.contains("/") || token.contains("\\")
}
fn is_system_resource(token: &str) -> bool {
    ["cpu", "memory", "disk", "network"].contains(&token)
}
fn is_location(token: &str) -> bool {
    ["home", "office", "city", "country"].contains(&token)
}
fn is_date_time(token: &str) -> bool {
    const PATTERNS: [&[u8]; 4] = [b"####-##-##", b"##/##/####", b"##:##", b"##:##:##"];
    let bytes = token.as_bytes();

    PATTERNS.iter().any(|pattern| {
        bytes.len() == pattern.len()
            && bytes.iter().zip(pattern.iter()).all(|(byte, expected)| {
                if *expected == b'#' {
                    byte.is_ascii_digit()
                } else {
                    byte == expected
                }
            })
    })
}
fn is_number(token: &str) -> bool {
    token.parse::<f64>().is_ok()
}
fn is_person(token: &str) -> bool {
    ["alice", "bob", "charlie", "david"].contains(&token)
}
fn is_connector(token: &str) -> bool {
    ["and", "or", "but", "so"].contains(&token)
}
fn is_programming_language(token: &str) -> bool {
    ["rust", "python", "java", "javascript"].contains(&token)
}
