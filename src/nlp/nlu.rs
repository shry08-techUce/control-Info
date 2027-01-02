use crate::nlp::TokenLabel;
use crate::powershell::application_registry::{
    ApplicationMatchKind, recognize_application, recognize_applications_in_text,
};
use crate::token::{Token, tokenize_text};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntentType {
    Application,
    Browser,
    File,
    Folder,
    System,
    Information,
    Control,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntentAction {
    OpenApplication,
    CloseApplication,
    LaunchApplication,
    SwitchApplication,
    OpenWebsite,
    SearchWeb,
    NavigateWebsite,
    RefreshPage,
    CloseTab,
    OpenFile,
    CreateFile,
    ReadFile,
    CopyFile,
    MoveFile,
    RenameFile,
    DeleteFile,
    SearchFile,
    OpenFolder,
    CreateFolder,
    SearchFolder,
    DeleteFolder,
    GetSystemInformation,
    GetSystemProcesses,
    GetCPUUsage,
    GetMemoryUsage,
    GetDiskUsage,
    GetNetworkInformation,
    GetSystemTime,
    CreateReminder,
    ListReminders,
    DeleteReminder,
    ListApplications,
    LaunchAllApplications,
    AskQuestion,
    ExplainTopic,
    SummarizeContent,
    CompareItems,
    CancelAction,
    StopTask,
    ConfirmAction,
    RejectAction,
    Unknown,
}

impl IntentAction {
    pub fn intent_type(&self) -> IntentType {
        match self {
            Self::OpenApplication
            | Self::CloseApplication
            | Self::LaunchApplication
            | Self::SwitchApplication => IntentType::Application,
            Self::OpenWebsite
            | Self::SearchWeb
            | Self::NavigateWebsite
            | Self::RefreshPage
            | Self::CloseTab => IntentType::Browser,
            Self::OpenFile
            | Self::CreateFile
            | Self::ReadFile
            | Self::CopyFile
            | Self::MoveFile
            | Self::RenameFile
            | Self::DeleteFile
            | Self::SearchFile => IntentType::File,
            Self::OpenFolder | Self::CreateFolder | Self::SearchFolder | Self::DeleteFolder => {
                IntentType::Folder
            }
            Self::GetSystemInformation
            | Self::GetSystemProcesses
            | Self::GetCPUUsage
            | Self::GetMemoryUsage
            | Self::GetDiskUsage
            | Self::GetNetworkInformation
            | Self::GetSystemTime => IntentType::System,
            Self::CreateReminder | Self::ListReminders | Self::DeleteReminder => IntentType::System,
            Self::ListApplications | Self::LaunchAllApplications => IntentType::Application,
            Self::AskQuestion
            | Self::ExplainTopic
            | Self::SummarizeContent
            | Self::CompareItems => IntentType::Information,
            Self::CancelAction | Self::StopTask | Self::ConfirmAction | Self::RejectAction => {
                IntentType::Control
            }
            Self::Unknown => IntentType::Unknown,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::OpenApplication => "OpenApplication",
            Self::CloseApplication => "CloseApplication",
            Self::LaunchApplication => "LaunchApplication",
            Self::SwitchApplication => "SwitchApplication",
            Self::OpenWebsite => "OpenWebsite",
            Self::SearchWeb => "SearchWeb",
            Self::NavigateWebsite => "NavigateWebsite",
            Self::RefreshPage => "RefreshPage",
            Self::CloseTab => "CloseTab",
            Self::OpenFile => "OpenFile",
            Self::CreateFile => "CreateFile",
            Self::ReadFile => "ReadFile",
            Self::CopyFile => "CopyFile",
            Self::MoveFile => "MoveFile",
            Self::RenameFile => "RenameFile",
            Self::DeleteFile => "DeleteFile",
            Self::SearchFile => "SearchFile",
            Self::OpenFolder => "OpenFolder",
            Self::CreateFolder => "CreateFolder",
            Self::SearchFolder => "SearchFolder",
            Self::DeleteFolder => "DeleteFolder",
            Self::GetSystemInformation => "GetSystemInformation",
            Self::GetSystemProcesses => "GetSystemProcesses",
            Self::GetCPUUsage => "GetCPUUsage",
            Self::GetMemoryUsage => "GetMemoryUsage",
            Self::GetDiskUsage => "GetDiskUsage",
            Self::GetNetworkInformation => "GetNetworkInformation",
            Self::GetSystemTime => "GetSystemTime",
            Self::CreateReminder => "CreateReminder",
            Self::ListReminders => "ListReminders",
            Self::DeleteReminder => "DeleteReminder",
            Self::ListApplications => "ListApplications",
            Self::LaunchAllApplications => "LaunchAllApplications",
            Self::AskQuestion => "AskQuestion",
            Self::ExplainTopic => "ExplainTopic",
            Self::SummarizeContent => "SummarizeContent",
            Self::CompareItems => "CompareItems",
            Self::CancelAction => "CancelAction",
            Self::StopTask => "StopTask",
            Self::ConfirmAction => "ConfirmAction",
            Self::RejectAction => "RejectAction",
            Self::Unknown => "Unknown",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntentStatus {
    Identified,
    Ambiguous,
    Incomplete,
    Unsupported,
    NeedsClarification,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntentArgument {
    pub name: String,
    pub value: Option<String>,
    pub supplied: bool,
    pub inferred: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntentResult {
    pub intent_id: String,
    pub intent_type: IntentType,
    pub action: IntentAction,
    pub confidence: f32,
    pub original_text: String,
    pub sentence_index: usize,
    pub clause_index: usize,
    pub entities: Vec<String>,
    pub arguments: Vec<IntentArgument>,
    pub negated: bool,
    pub status: IntentStatus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntityType {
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
    Reference,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Entity {
    pub id: String,
    pub entity_type: EntityType,
    pub value: String,
    pub normalized: String,
    pub start_char: usize,
    pub end_char: usize,
    pub confidence: f32,
    pub label: TokenLabel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelationType {
    PerformsActionOn,
    OpensApplication,
    NavigatesToWebsite,
    SearchesFor,
    ReadsFrom,
    WritesTo,
    CopiesFrom,
    CopiesTo,
    MovesFrom,
    MovesTo,
    Renames,
    Deletes,
    UsesApplication,
    UsesBrowser,
    RefersTo,
    HasParameter,
    DependsOn,
    FollowedBy,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntityRelation {
    pub relation_id: String,
    pub source_entity_id: String,
    pub target_entity_id: String,
    pub relation_type: RelationType,
    pub confidence: f32,
    pub evidence: String,
    pub sentence_index: usize,
    pub clause_index: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Clause {
    pub text: String,
    pub start_char: usize,
    pub end_char: usize,
    pub index: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sentence {
    pub text: String,
    pub start_char: usize,
    pub end_char: usize,
    pub index: usize,
    pub clauses: Vec<Clause>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextAnalysis {
    pub current_sentence: String,
    pub previous_sentence: Option<String>,
    pub important_keywords: Vec<String>,
    pub action_indicators: Vec<String>,
    pub target_indicators: Vec<String>,
    pub connectors: Vec<String>,
    pub negation_words: Vec<String>,
    pub temporal_expressions: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NLUStatus {
    Ready,
    Ambiguous,
    Incomplete,
    Unsupported,
    NeedsClarification,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NLUResult {
    pub request_id: String,
    pub original_text: String,
    pub normalized_text: String,
    pub tokens: Vec<Token>,
    pub sentences: Vec<Sentence>,
    pub entities: Vec<Entity>,
    pub intents: Vec<IntentResult>,
    pub relationships: Vec<EntityRelation>,
    pub context: ContextAnalysis,
    pub overall_confidence: f32,
    pub status: NLUStatus,
    pub clarification_required: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NLUContext {
    pub previous_text: Option<String>,
    pub resolved_entities: Vec<Entity>,
}

fn action_words() -> [&'static str; 29] {
    [
        "open",
        "launch",
        "start",
        "close",
        "switch",
        "visit",
        "navigate",
        "search",
        "find",
        "refresh",
        "read",
        "copy",
        "move",
        "rename",
        "delete",
        "create",
        "show",
        "check",
        "get",
        "cancel",
        "stop",
        "confirm",
        "reject",
        "explain",
        "summarize",
        "compare",
        "avoid",
        "remind",
        "reminder",
    ]
}

fn split_sentences(text: &str) -> Vec<(usize, usize, String)> {
    let mut out = Vec::new();
    let mut start = 0;
    for (offset, ch) in text.char_indices() {
        if matches!(ch, '.' | '!' | '?') {
            if ch == '.'
                && text[offset + ch.len_utf8()..]
                    .chars()
                    .next()
                    .is_some_and(|next| next.is_ascii_alphanumeric())
            {
                continue;
            }
            let end = offset + ch.len_utf8();
            let piece = text[start..end].trim();
            if !piece.is_empty() {
                let piece_start = text[start..]
                    .find(piece)
                    .map(|n| start + n)
                    .unwrap_or(start);
                out.push((piece_start, end, piece.to_string()));
            }
            start = end;
        }
    }
    if start < text.len() {
        let piece = text[start..].trim();
        if !piece.is_empty() {
            let piece_start = text[start..]
                .find(piece)
                .map(|n| start + n)
                .unwrap_or(start);
            out.push((piece_start, text.len(), piece.to_string()));
        }
    }
    if out.is_empty() && !text.trim().is_empty() {
        out.push((0, text.len(), text.trim().to_string()));
    }
    out
}

fn split_clauses(text: &str, sentence_start: usize) -> Vec<Clause> {
    let lower = text.to_lowercase();
    let mut cuts = Vec::new();
    for needle in [",", " but ", " because ", " if ", " when "] {
        let mut from = 0;
        while let Some(rel) = lower[from..].find(needle) {
            let pos = from + rel;
            let cut_end = pos + needle.len();
            cuts.push((pos, cut_end));
            from = cut_end;
        }
    }
    for needle in [" and "] {
        let mut from = 0;
        while let Some(rel) = lower[from..].find(needle) {
            let pos = from + rel;
            let suffix = lower[pos + needle.len()..].trim_start();
            if suffix.split_whitespace().next().is_some_and(|word| {
                action_words().contains(&word.trim_matches(|c: char| c == ',' || c == '.'))
            }) {
                cuts.push((pos, pos + needle.len()));
            }
            from = pos + needle.len();
        }
    }
    cuts.sort_by_key(|item| item.0);
    cuts.dedup_by_key(|item| item.0);

    let mut clauses = Vec::new();
    let mut start = 0;
    for (cut, cut_end) in cuts {
        if cut > start {
            let raw = text[start..cut].trim();
            if !raw.is_empty() {
                let offset = text[start..].find(raw).unwrap_or(0);
                let abs_start = sentence_start + start + offset;
                clauses.push(Clause {
                    text: raw.to_string(),
                    start_char: abs_start,
                    end_char: abs_start + raw.len(),
                    index: clauses.len(),
                });
            }
        }
        start = cut_end;
    }
    if start < text.len() {
        let raw = text[start..].trim();
        if !raw.is_empty() {
            let offset = text[start..].find(raw).unwrap_or(0);
            let abs_start = sentence_start + start + offset;
            clauses.push(Clause {
                text: raw.to_string(),
                start_char: abs_start,
                end_char: abs_start + raw.len(),
                index: clauses.len(),
            });
        }
    }
    if clauses.is_empty() {
        clauses.push(Clause {
            text: text.to_string(),
            start_char: sentence_start,
            end_char: sentence_start + text.len(),
            index: 0,
        });
    }
    clauses
}

fn is_negated(clause: &str) -> bool {
    let lower = clause.to_lowercase();
    [
        "do not", "don't", "never", "avoid", "cancel", "stop", "without",
    ]
    .iter()
    .any(|word| lower.contains(word))
}

fn find_action(text: &str) -> IntentAction {
    let lower = text.to_lowercase();
    if lower.contains("open all installed") || lower.contains("launch all applications") {
        return IntentAction::LaunchAllApplications;
    }
    if lower.contains("list installed") || lower.contains("show all applications") {
        return IntentAction::ListApplications;
    }
    if lower.contains("remind me") || lower.starts_with("create reminder") {
        return IntentAction::CreateReminder;
    }
    if lower.contains("list reminder") || lower.contains("show reminder") {
        return IntentAction::ListReminders;
    }
    if lower.contains("delete reminder") || lower.contains("remove reminder") {
        return IntentAction::DeleteReminder;
    }
    let normalized = lower
        .trim()
        .trim_matches(|character: char| character.is_ascii_punctuation());
    if matches!(
        normalized,
        "time"
            | "show time"
            | "current time"
            | "what time is it"
            | "what's the time"
            | "tell me the time"
    ) {
        return IntentAction::GetSystemTime;
    }
    let first = lower
        .split_whitespace()
        .map(|word| word.trim_matches(|ch: char| ch.is_ascii_punctuation()))
        .find(|word| action_words().contains(word))
        .unwrap_or("");
    if lower.contains("cpu usage") {
        return IntentAction::GetCPUUsage;
    }
    if lower.contains("memory usage") {
        return IntentAction::GetMemoryUsage;
    }
    if lower.contains("disk usage") {
        return IntentAction::GetDiskUsage;
    }
    if lower.contains("network") {
        return IntentAction::GetNetworkInformation;
    }
    if lower.contains("running process") || lower.contains("running processes") {
        return IntentAction::GetSystemProcesses;
    }
    if matches!(first, "cancel" | "reject") {
        return if first == "cancel" {
            IntentAction::CancelAction
        } else {
            IntentAction::RejectAction
        };
    }
    if matches!(first, "stop") {
        return IntentAction::StopTask;
    }
    if matches!(first, "confirm") {
        return IntentAction::ConfirmAction;
    }
    if matches!(first, "open") {
        return IntentAction::OpenFile;
    }
    if matches!(first, "launch" | "start") {
        return IntentAction::LaunchApplication;
    }
    if matches!(first, "close") {
        return IntentAction::CloseApplication;
    }
    if matches!(first, "switch") {
        return IntentAction::SwitchApplication;
    }
    if matches!(first, "visit" | "navigate") {
        return IntentAction::NavigateWebsite;
    }
    if matches!(first, "search" | "find") {
        if lower.contains("chrome") || lower.contains("browser") || lower.starts_with("search for")
        {
            return IntentAction::SearchWeb;
        }
        return IntentAction::SearchFile;
    }
    if matches!(first, "refresh") {
        return IntentAction::RefreshPage;
    }
    if matches!(first, "copy") {
        return IntentAction::CopyFile;
    }
    if matches!(first, "move") {
        return IntentAction::MoveFile;
    }
    if matches!(first, "rename") {
        return IntentAction::RenameFile;
    }
    if matches!(first, "delete") {
        return IntentAction::DeleteFile;
    }
    if matches!(first, "create") {
        return if lower.contains("folder") {
            IntentAction::CreateFolder
        } else {
            IntentAction::CreateFile
        };
    }
    if matches!(first, "show" | "check" | "get") {
        return IntentAction::GetSystemInformation;
    }
    if matches!(first, "read") {
        return IntentAction::ReadFile;
    }
    if matches!(first, "explain") {
        return IntentAction::ExplainTopic;
    }
    if matches!(first, "summarize") {
        return IntentAction::SummarizeContent;
    }
    if matches!(first, "compare") {
        return IntentAction::CompareItems;
    }
    IntentAction::Unknown
}

fn refine_open_action(text: &str, action: IntentAction) -> IntentAction {
    if action != IntentAction::OpenFile {
        return action;
    }
    let applications = recognize_applications_in_text(text);
    if !applications.is_empty() {
        return IntentAction::LaunchApplication;
    }
    let lower = text.to_lowercase();
    if lower.contains("http")
        || lower.contains(".com")
        || lower.contains(".org")
        || lower.contains(".net")
        || lower.contains("github")
    {
        IntentAction::OpenWebsite
    } else if lower.contains("folder")
        || lower.contains("documents")
        || lower.contains("pictures")
        || lower.contains("projects")
    {
        IntentAction::OpenFolder
    } else if lower.starts_with("open ")
        && !lower.contains('.')
        && !lower.contains('/')
        && !lower.contains('\\')
    {
        IntentAction::LaunchApplication
    } else {
        IntentAction::OpenFile
    }
}

pub fn analyze_context(text: &str, previous_text: Option<&str>) -> ContextAnalysis {
    let lower = text.to_lowercase();
    let tokens = tokenize_text(text);
    let mut keywords = Vec::new();
    let mut actions = Vec::new();
    let mut targets = Vec::new();
    let mut connectors = Vec::new();
    let mut negations = Vec::new();
    let temporal = vec!["today", "tomorrow", "now", "previous", "next"]
        .iter()
        .filter(|word| lower.contains(**word))
        .map(|word| (*word).to_string())
        .collect();

    for token in &tokens {
        let normalized = token.normalized.as_str();
        if action_words().contains(&normalized) {
            actions.push(token.original.clone());
        }
        if ["and", "or", "but", "so", "with", "to", "from"].contains(&normalized) {
            connectors.push(token.original.clone());
        }
        if ["do not", "don't", "never", "avoid", "without"]
            .iter()
            .any(|word| lower.contains(word))
            && normalized == "not"
            || normalized == "never"
            || normalized == "avoid"
        {
            negations.push(token.original.clone());
        }
        if !matches!(token.label, TokenLabel::Unknown | TokenLabel::Connector) {
            targets.push(token.original.clone());
        }
        if !matches!(
            token.token_type,
            crate::token::TokenType::Punctuation | crate::token::TokenType::SpecialCharacter
        ) {
            keywords.push(token.original.clone());
        }
    }
    keywords.sort();
    keywords.dedup();
    actions.sort();
    actions.dedup();
    targets.sort();
    targets.dedup();
    connectors.sort();
    connectors.dedup();
    negations.sort();
    negations.dedup();

    ContextAnalysis {
        current_sentence: text.to_string(),
        previous_sentence: previous_text.map(str::to_string),
        important_keywords: keywords,
        action_indicators: actions,
        target_indicators: targets,
        connectors,
        negation_words: negations,
        temporal_expressions: temporal,
    }
}

pub fn analyze_sentences(text: &str) -> Vec<Sentence> {
    split_sentences(text)
        .into_iter()
        .enumerate()
        .map(|(sentence_index, (start, end, sentence_text))| Sentence {
            text: sentence_text.clone(),
            start_char: start,
            end_char: end,
            index: sentence_index,
            clauses: split_clauses(&sentence_text, start),
        })
        .collect()
}

fn entity_confidence(token: &Token) -> f32 {
    if token.confidence > 0.0 {
        token.confidence
    } else {
        0.85
    }
}

pub fn extract_entities(tokens: &[Token]) -> Vec<Entity> {
    let mut entities = Vec::new();
    for token in tokens {
        let lower = token.normalized.to_lowercase();
        let entity_type = match token.label {
            TokenLabel::Action => EntityType::Action,
            TokenLabel::Application => EntityType::Application,
            TokenLabel::Browser => EntityType::Browser,
            TokenLabel::WebsiteLink => EntityType::WebsiteLink,
            TokenLabel::Domain => EntityType::Domain,
            TokenLabel::File => EntityType::File,
            TokenLabel::Folder => EntityType::Folder,
            TokenLabel::FilePath => EntityType::FilePath,
            TokenLabel::SystemResource => EntityType::SystemResource,
            TokenLabel::Location => EntityType::Location,
            TokenLabel::DateTime => EntityType::DateTime,
            TokenLabel::Number => EntityType::Number,
            TokenLabel::Person => EntityType::Person,
            TokenLabel::Connector => EntityType::Connector,
            TokenLabel::ProgrammingLanguage => EntityType::ProgrammingLanguage,
            TokenLabel::EmailAddress => EntityType::EmailAddress,
            TokenLabel::Process => EntityType::Process,
            TokenLabel::Unknown | TokenLabel::Custom(_) => EntityType::Unknown,
        };
        let refined = if matches!(entity_type, EntityType::Unknown) {
            let application_match = recognize_application(&token.original);
            if matches!(
                application_match.kind,
                ApplicationMatchKind::Exact | ApplicationMatchKind::ConservativeCorrection
            ) {
                EntityType::Application
            } else if ["it", "this", "that", "same", "previous", "opened", "the"]
                .contains(&lower.as_str())
            {
                EntityType::Reference
            } else if [
                "chrome",
                "firefox",
                "edge",
                "safari",
                "notepad",
                "calculator",
                "paint",
            ]
            .contains(&lower.as_str())
            {
                EntityType::Application
            } else if lower.ends_with(".pdf")
                || lower.ends_with(".txt")
                || lower.ends_with(".docx")
                || lower.ends_with(".png")
                || lower.ends_with(".jpg")
            {
                EntityType::File
            } else if [
                "github",
                "youtube",
                "google",
                "documents",
                "pictures",
                "projects",
            ]
            .contains(&lower.as_str())
            {
                if ["github", "youtube", "google"].contains(&lower.as_str()) {
                    EntityType::WebsiteLink
                } else {
                    EntityType::Folder
                }
            } else if lower == "rust"
                || lower == "python"
                || lower == "java"
                || lower == "javascript"
            {
                EntityType::ProgrammingLanguage
            } else {
                EntityType::Unknown
            }
        } else {
            entity_type
        };
        if matches!(refined, EntityType::Unknown | EntityType::Connector) {
            continue;
        }
        let normalized = if refined == EntityType::Application {
            recognize_application(&token.original)
                .entry
                .map(|entry| entry.id.to_string())
                .unwrap_or_else(|| token.normalized.clone())
        } else {
            token.normalized.clone()
        };
        entities.push(Entity {
            id: format!("E{}", entities.len() + 1),
            entity_type: refined,
            value: token.original.clone(),
            normalized,
            start_char: token.start_char,
            end_char: token.end_char,
            confidence: entity_confidence(token),
            label: token.label.clone(),
        });
    }
    entities
}

fn argument(name: &str, value: Option<String>) -> IntentArgument {
    IntentArgument {
        name: name.to_string(),
        value: value.clone(),
        supplied: value.is_some(),
        inferred: false,
    }
}

fn resolve_reference(text: &str, context: &NLUContext) -> Option<String> {
    if ![
        "it",
        "this",
        "that",
        "the previous file",
        "the opened browser",
        "the same application",
    ]
    .iter()
    .any(|r| text.to_lowercase().contains(r))
    {
        return None;
    }
    context
        .resolved_entities
        .first()
        .map(|entity| entity.value.clone())
}

fn extract_between(text: &str, markers: &[&str]) -> Option<String> {
    let lower = text.to_lowercase();
    for marker in markers {
        if let Some(position) = lower.find(marker) {
            let start = position + marker.len();
            let rest = text
                .get(start..)?
                .trim()
                .trim_end_matches(|ch: char| ch == '.' || ch == '!' || ch == '?');
            let end = rest
                .find(" in ")
                .or_else(|| rest.find(" at "))
                .unwrap_or(rest.len());
            let value = rest.get(..end)?.trim();
            if !value.is_empty() {
                return Some(value.to_string());
            }
        }
    }
    None
}

fn extract_after(text: &str, markers: &[&str]) -> Option<String> {
    let lower = text.to_lowercase();
    for marker in markers {
        if let Some(position) = lower.find(marker) {
            let start = position + marker.len();
            let value = text
                .get(start..)?
                .trim()
                .trim_end_matches(|ch: char| ch == '.' || ch == '!' || ch == '?');
            if !value.is_empty() {
                return Some(value.to_string());
            }
        }
    }
    None
}

fn detect_intents(
    clause: &Clause,
    sentence_index: usize,
    entities: &[Entity],
    context: &NLUContext,
) -> Vec<IntentResult> {
    let mut action = find_action(&clause.text);
    action = refine_open_action(&clause.text, action);
    if action == IntentAction::Unknown {
        return Vec::new();
    }
    let application_matches = recognize_applications_in_text(&clause.text);
    if matches!(
        action,
        IntentAction::OpenApplication
            | IntentAction::LaunchApplication
            | IntentAction::SwitchApplication
    ) && application_matches.is_empty()
    {
        // A launch/open verb without a recognized application remains incomplete.
        let lower = clause.text.to_lowercase();
        if matches!(action, IntentAction::LaunchApplication)
            || lower.starts_with("open ")
            || lower.starts_with("launch ")
            || lower.starts_with("start ")
        {
            action = IntentAction::LaunchApplication;
        }
    }
    let lower = clause.text.to_lowercase();
    let relevant: Vec<String> = entities
        .iter()
        .filter(|entity| {
            entity.start_char >= clause.start_char && entity.end_char <= clause.end_char
        })
        .map(|entity| entity.id.clone())
        .collect();
    let mut arguments = Vec::new();
    match action {
        IntentAction::OpenApplication
        | IntentAction::LaunchApplication
        | IntentAction::CloseApplication
        | IntentAction::SwitchApplication => {
            let application = application_matches
                .first()
                .and_then(|matched| matched.entry.as_ref())
                .map(|entry| entry.id.to_string())
                .or_else(|| {
                    entities
                        .iter()
                        .find(|entity| matches!(entity.entity_type, EntityType::Application))
                        .map(|entity| entity.normalized.clone())
                })
                .or_else(|| resolve_reference(&clause.text, context))
                .or_else(|| {
                    let words = clause
                        .text
                        .split_whitespace()
                        .map(str::trim)
                        .filter(|word| !word.is_empty())
                        .collect::<Vec<_>>();
                    if words.len() >= 2
                        && matches!(
                            words[0].to_ascii_lowercase().as_str(),
                            "open" | "launch" | "start"
                        )
                    {
                        Some(
                            words[1..]
                                .join(" ")
                                .trim_matches(|ch: char| ch.is_ascii_punctuation())
                                .to_string(),
                        )
                    } else {
                        None
                    }
                });
            arguments.push(argument("application", application));
        }
        IntentAction::OpenWebsite | IntentAction::NavigateWebsite | IntentAction::SearchWeb => {
            arguments.push(argument(
                "website",
                entities
                    .iter()
                    .find(|e| matches!(e.entity_type, EntityType::WebsiteLink | EntityType::Domain))
                    .map(|e| e.value.clone()),
            ))
        }
        IntentAction::SearchFile => arguments.push(argument(
            "search_query",
            lower
                .split_whitespace()
                .skip_while(|word| matches!(*word, "search" | "find" | "for"))
                .collect::<Vec<_>>()
                .join(" ")
                .into(),
        )),
        IntentAction::MoveFile | IntentAction::CopyFile => {
            arguments.push(argument(
                "source",
                entities
                    .iter()
                    .find(|e| matches!(e.entity_type, EntityType::File | EntityType::FilePath))
                    .map(|e| e.value.clone()),
            ));
            arguments.push(argument(
                "destination",
                entities
                    .iter()
                    .find(|e| matches!(e.entity_type, EntityType::Folder))
                    .map(|e| e.value.clone()),
            ));
        }
        IntentAction::CreateFolder => {
            let name = extract_between(&clause.text, &["named ", "called "]);
            let location = extract_after(&clause.text, &[" in ", " at "]);
            arguments.push(argument("folder_name", name));
            arguments.push(argument("location", location));
        }
        IntentAction::CreateReminder => {
            let title = extract_after(&clause.text, &["to ", "about ", "remind me"])
                .or_else(|| Some(clause.text.clone()))
                .map(|value| value.trim().to_string());
            arguments.push(argument("reminder", title));
            arguments.push(argument("due", Some(clause.text.clone())));
        }
        IntentAction::ListReminders => {
            arguments.push(argument("reminder", Some("all".to_string())));
        }
        IntentAction::DeleteReminder => {
            let id = clause
                .text
                .split_whitespace()
                .find(|word| word.starts_with('R'))
                .map(str::to_string);
            arguments.push(argument(
                "reminder",
                id.or_else(|| Some(clause.text.clone())),
            ));
        }
        _ => {}
    }
    let ambiguous = (matches!(
        action,
        IntentAction::OpenApplication | IntentAction::LaunchApplication
    ) && application_matches.len() > 1)
        || application_matches
            .iter()
            .any(|matched| matches!(matched.kind, ApplicationMatchKind::Ambiguous));
    let missing_target = arguments.iter().any(|arg| arg.value.is_none());
    let negated = is_negated(&clause.text);
    let status = if ambiguous {
        IntentStatus::Ambiguous
    } else if missing_target {
        IntentStatus::Incomplete
    } else {
        IntentStatus::Identified
    };
    vec![IntentResult {
        intent_id: format!("I{}-{}", sentence_index + 1, clause.index + 1),
        intent_type: action.intent_type(),
        action,
        confidence: if negated {
            0.95
        } else if status == IntentStatus::Identified {
            0.9
        } else {
            0.6
        },
        original_text: clause.text.clone(),
        sentence_index,
        clause_index: clause.index,
        entities: relevant,
        arguments,
        negated,
        status,
    }]
}

fn relation_for(action: IntentAction, source: &Entity, target: &Entity) -> Option<RelationType> {
    match (action, target.entity_type) {
        (
            IntentAction::OpenApplication
            | IntentAction::LaunchApplication
            | IntentAction::CloseApplication,
            EntityType::Application,
        ) => Some(RelationType::OpensApplication),
        (
            IntentAction::OpenWebsite | IntentAction::NavigateWebsite,
            EntityType::WebsiteLink | EntityType::Domain,
        ) => Some(RelationType::NavigatesToWebsite),
        (IntentAction::SearchFile | IntentAction::SearchFolder | IntentAction::SearchWeb, _) => {
            Some(RelationType::SearchesFor)
        }
        (IntentAction::CopyFile, _) => Some(RelationType::CopiesFrom),
        (IntentAction::MoveFile, _) => Some(RelationType::MovesFrom),
        (IntentAction::RenameFile, _) => Some(RelationType::Renames),
        (IntentAction::DeleteFile | IntentAction::DeleteFolder, _) => Some(RelationType::Deletes),
        (IntentAction::OpenFile, EntityType::File | EntityType::FilePath) => {
            Some(RelationType::ReadsFrom)
        }
        _ => {
            if source.entity_type == EntityType::Action {
                Some(RelationType::PerformsActionOn)
            } else {
                None
            }
        }
    }
}

pub fn detect_relationships(
    sentences: &[Sentence],
    entities: &[Entity],
    intents: &[IntentResult],
) -> Vec<EntityRelation> {
    let mut relations = Vec::new();
    for intent in intents {
        if intent.negated {
            continue;
        }
        let sentence = sentences.get(intent.sentence_index);
        let clause = sentence.and_then(|s| s.clauses.get(intent.clause_index));
        let (Some(_sentence), Some(clause)) = (sentence, clause) else {
            continue;
        };
        let action_entity = entities.iter().find(|e| {
            e.entity_type == EntityType::Action
                && e.start_char >= clause.start_char
                && e.end_char <= clause.end_char
        });
        let targets: Vec<&Entity> = entities
            .iter()
            .filter(|e| {
                e.start_char >= clause.start_char
                    && e.end_char <= clause.end_char
                    && e.entity_type != EntityType::Action
            })
            .collect();
        if let Some(action) = action_entity {
            for target in targets {
                let relation_type = if matches!(intent.action, IntentAction::MoveFile)
                    && matches!(target.entity_type, EntityType::Folder)
                {
                    Some(RelationType::MovesTo)
                } else if matches!(intent.action, IntentAction::CopyFile)
                    && matches!(target.entity_type, EntityType::Folder)
                {
                    Some(RelationType::CopiesTo)
                } else {
                    relation_for(intent.action, action, target)
                };
                if let Some(relation_type) = relation_type {
                    relations.push(EntityRelation {
                        relation_id: format!("R{}", relations.len() + 1),
                        source_entity_id: action.id.clone(),
                        target_entity_id: target.id.clone(),
                        relation_type,
                        confidence: (action.confidence + target.confidence) / 2.0,
                        evidence: clause.text.clone(),
                        sentence_index: intent.sentence_index,
                        clause_index: intent.clause_index,
                    });
                }
            }
        }
    }
    // Preserve action ordering with a simple cross-clause dependency chain.
    for pair in intents.windows(2) {
        if pair[0].negated || pair[1].negated {
            continue;
        }
        relations.push(EntityRelation {
            relation_id: format!("R{}", relations.len() + 1),
            source_entity_id: pair[0].intent_id.clone(),
            target_entity_id: pair[1].intent_id.clone(),
            relation_type: RelationType::FollowedBy,
            confidence: 0.8,
            evidence: "ordered clauses".to_string(),
            sentence_index: pair[1].sentence_index,
            clause_index: pair[1].clause_index,
        });
    }
    relations
}

pub fn process_nlu(input: &str, mut tokens: Vec<Token>, context: &NLUContext) -> NLUResult {
    for token in &mut tokens {
        if matches!(token.label, TokenLabel::Unknown) {
            let lower = token.normalized.to_lowercase();
            let application_match = recognize_application(&token.original);
            if matches!(
                application_match.kind,
                ApplicationMatchKind::Exact | ApplicationMatchKind::ConservativeCorrection
            ) {
                token.label = TokenLabel::Application;
                token.confidence = application_match.confidence;
            }
            if [
                "open", "launch", "start", "close", "switch", "visit", "navigate", "search",
                "find", "refresh", "copy", "move", "rename", "delete", "create", "show", "check",
                "cancel", "stop", "confirm", "reject",
            ]
            .contains(&lower.as_str())
            {
                token.label = TokenLabel::Action;
                token.confidence = token.confidence.max(0.8);
            }
        }
    }
    let normalized = crate::token::remove_extra_whitespace(&crate::token::normalize_text(input));
    let sentences = analyze_sentences(input);
    let entities = extract_entities(&tokens);
    let mut intents = Vec::new();
    for (sentence_index, sentence) in sentences.iter().enumerate() {
        for clause in &sentence.clauses {
            intents.extend(detect_intents(clause, sentence_index, &entities, context));
        }
    }
    let relationships = detect_relationships(&sentences, &entities, &intents);
    let status = if intents.iter().any(|i| i.status == IntentStatus::Ambiguous) {
        NLUStatus::Ambiguous
    } else if intents.iter().any(|i| {
        i.status == IntentStatus::NeedsClarification || i.status == IntentStatus::Incomplete
    }) {
        NLUStatus::NeedsClarification
    } else if intents.is_empty() {
        NLUStatus::Unsupported
    } else {
        NLUStatus::Ready
    };
    let clarification = matches!(
        status,
        NLUStatus::Ambiguous | NLUStatus::Incomplete | NLUStatus::NeedsClarification
    );
    let confidence = if intents.is_empty() {
        0.0
    } else {
        intents.iter().map(|intent| intent.confidence).sum::<f32>() / intents.len() as f32
    };
    NLUResult {
        request_id: format!(
            "nlu-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis()
        ),
        original_text: input.trim().to_string(),
        normalized_text: normalized,
        tokens,
        sentences,
        entities,
        intents,
        relationships,
        context: analyze_context(input, context.previous_text.as_deref()),
        overall_confidence: confidence,
        status,
        clarification_required: clarification,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nlp::classify_tokens_with_ml;

    fn process(input: &str) -> NLUResult {
        let mut tokens = tokenize_text(input);
        let _batch = classify_tokens_with_ml(&mut tokens, input);
        process_nlu(input, tokens, &NLUContext::default())
    }

    #[test]
    fn open_chrome_and_visit_github_produce_two_intents() {
        let result = process("Open Chrome and visit GitHub.");
        assert_eq!(result.intents.len(), 2);
        assert_eq!(result.intents[0].action, IntentAction::LaunchApplication);
        assert_eq!(result.intents[1].action, IntentAction::NavigateWebsite);
        assert!(
            result
                .relationships
                .iter()
                .any(|r| r.relation_type == RelationType::OpensApplication)
        );
        assert!(
            result
                .relationships
                .iter()
                .any(|r| r.relation_type == RelationType::NavigatesToWebsite)
        );
    }

    #[test]
    fn negation_is_scoped_to_the_second_clause() {
        let result = process("Open Chrome but don't visit YouTube.");
        assert_eq!(result.intents.len(), 2);
        assert!(!result.intents[0].negated);
        assert!(result.intents[1].negated);
        assert!(!result.relationships.iter().any(|r| r.clause_index == 1));
    }

    #[test]
    fn multiple_applications_are_ambiguous() {
        let result = process("Open Chrome and Firefox.");
        assert!(
            result
                .intents
                .iter()
                .any(|intent| intent.status == IntentStatus::Ambiguous)
        );
        assert!(result.clarification_required);
    }

    #[test]
    fn move_preserves_source_and_destination_relationship_types() {
        let result = process("Move report.pdf to Documents.");
        assert!(
            result
                .relationships
                .iter()
                .any(|r| r.relation_type == RelationType::MovesFrom)
        );
        assert!(
            result
                .relationships
                .iter()
                .any(|r| r.relation_type == RelationType::MovesTo)
        );
        let source = result
            .entities
            .iter()
            .find(|e| e.normalized == "report.pdf");
        let destination = result.entities.iter().find(|e| e.normalized == "documents");
        assert!(source.is_some());
        assert!(destination.is_some());
    }

    #[test]
    fn nlu_output_is_serializable_and_empty_input_is_unsupported() {
        let empty = process("");
        assert!(empty.original_text.is_empty());
        assert_eq!(empty.status, NLUStatus::Unsupported);
        assert!(serde_json::to_string(&empty).is_ok());
    }

    #[test]
    fn unresolved_reference_needs_context_but_does_not_guess() {
        let mut context = NLUContext::default();
        context.previous_text = None;
        let mut tokens = tokenize_text("Close it.");
        let _batch = classify_tokens_with_ml(&mut tokens, "Close it.");
        let result = process_nlu("Close it.", tokens, &context);
        assert!(
            result
                .intents
                .iter()
                .all(|intent| intent.status == IntentStatus::Incomplete)
        );
    }

    #[test]
    fn create_folder_extracts_name_and_location() {
        let result = process("Create a folder named AI Projects in D:\\Documents");
        assert_eq!(result.intents.len(), 1);
        assert_eq!(result.intents[0].action, IntentAction::CreateFolder);
        let name = result.intents[0]
            .arguments
            .iter()
            .find(|argument| argument.name == "folder_name");
        let location = result.intents[0]
            .arguments
            .iter()
            .find(|argument| argument.name == "location");
        assert_eq!(
            name.and_then(|argument| argument.value.as_deref()),
            Some("AI Projects")
        );
        assert_eq!(
            location.and_then(|argument| argument.value.as_deref()),
            Some(r"D:\Documents")
        );
    }

    #[test]
    fn natepad_is_launch_application_with_normalized_target() {
        let result = process("open natepad");
        assert_eq!(result.intents.len(), 1);
        assert_eq!(result.intents[0].action, IntentAction::LaunchApplication);
        let application = result.intents[0]
            .arguments
            .iter()
            .find(|argument| argument.name == "application")
            .and_then(|argument| argument.value.as_deref());
        assert_eq!(application, Some("notepad"));
        let entity = result
            .entities
            .iter()
            .find(|entity| entity.entity_type == EntityType::Application);
        assert_eq!(entity.map(|entity| entity.value.as_str()), Some("natepad"));
        assert_eq!(
            entity.map(|entity| entity.normalized.as_str()),
            Some("notepad")
        );
    }

    #[test]
    fn launch_calculator_is_application_not_file() {
        let result = process("launch calculator");
        assert_eq!(result.intents[0].action, IntentAction::LaunchApplication);
        assert_eq!(
            result.intents[0].arguments[0].value.as_deref(),
            Some("calculator")
        );
    }

    #[test]
    fn open_pdf_remains_open_file() {
        let result = process("open report.pdf");
        assert_eq!(result.intents[0].action, IntentAction::OpenFile);
        assert!(
            result
                .entities
                .iter()
                .any(|entity| entity.entity_type == EntityType::File)
        );
    }

    #[test]
    fn close_application_is_distinct_from_launch() {
        let result = process("close chrome");
        assert_eq!(result.intents[0].action, IntentAction::CloseApplication);
        assert_eq!(
            result.intents[0].arguments[0].value.as_deref(),
            Some("chrome")
        );
    }

    #[test]
    fn system_monitor_commands_are_detected() {
        for (input, action) in [
            ("show running processes", IntentAction::GetSystemProcesses),
            ("check cpu usage", IntentAction::GetCPUUsage),
            ("show memory usage", IntentAction::GetMemoryUsage),
            ("show disk usage", IntentAction::GetDiskUsage),
            ("time", IntentAction::GetSystemTime),
            ("show time", IntentAction::GetSystemTime),
            ("current time", IntentAction::GetSystemTime),
            ("what time is it", IntentAction::GetSystemTime),
            (
                "show network information",
                IntentAction::GetNetworkInformation,
            ),
        ] {
            let result = process(input);
            assert_eq!(result.intents[0].action, action, "{input}");
        }
    }

    #[test]
    fn unknown_application_does_not_get_corrected() {
        let matched = recognize_application("totallyunknownapp");
        assert_eq!(matched.kind, ApplicationMatchKind::Unknown);
    }
}
