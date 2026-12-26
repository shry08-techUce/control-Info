#[derive(Debug, Clone, PartialEq)]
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
    Unknown,
}
pub fn classify_token(token: &str) -> TokenLabel {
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
    } else if is_domain(&token_lower) {
        TokenLabel::Domain
    } else if is_file(&token_lower) {
        TokenLabel::File
    } else if is_folder(&token_lower) {
        TokenLabel::Folder
    } else if is_file_path(&token_lower) {
        TokenLabel::FilePath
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
pub fn is_action(token: &str) -> bool {
    let actions = vec!["run", "open", "execute", "start", "launch"];
    actions.contains(&token)
}
pub fn is_application(token: &str) -> bool {
    let applications = vec!["notepad", "calculator", "chrome", "firefox"];
    applications.contains(&token)
}
pub fn is_browser(token: &str) -> bool {
    let browsers = vec!["chrome", "firefox", "safari", "edge"];
    browsers.contains(&token)
}
pub fn is_website_link(token: &str) -> bool {
    token.starts_with("http://") || token.starts_with("https://") || token.starts_with("www.")
}
pub fn is_domain(token: &str) -> bool {
    token.contains(".com") || token.contains(".org") || token.contains(".net")
}
pub fn is_file(token: &str) -> bool {
    token.ends_with(".txt") || token.ends_with(".pdf") || token.ends_with(".docx")
}
pub fn is_folder(token: &str) -> bool {
    token.ends_with("/") || token.ends_with("\\")
}
pub fn is_file_path(token: &str) -> bool {
    token.contains("/") || token.contains("\\")
}
pub fn is_system_resource(token: &str) -> bool {
    let system_resources = vec!["cpu", "memory", "disk", "network"];
    system_resources.contains(&token)
}
pub fn is_location(token: &str) -> bool {
    let locations = vec!["home", "office", "city", "country"];
    locations.contains(&token)
}
pub fn is_date_time(token: &str) -> bool {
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
pub fn is_number(token: &str) -> bool {
    token.parse::<f64>().is_ok()
}
pub fn is_person(token: &str) -> bool {
    let person_names = vec!["alice", "bob", "charlie", "david"];
    person_names.contains(&token)
}
pub fn is_connector(token: &str) -> bool {
    let connectors = vec!["and", "or", "but", "so"];
    connectors.contains(&token)
}
pub fn is_programming_language(token: &str) -> bool {
    let programming_languages = vec!["rust", "python", "java", "javascript"];
    programming_languages.contains(&token)
}
