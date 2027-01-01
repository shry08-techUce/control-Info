use crate::powershell::models::Application;

#[derive(Debug, Clone, PartialEq)]
pub struct ApplicationEntry {
    pub id: &'static str,
    pub display_name: &'static str,
    pub executable: &'static str,
    pub aliases: &'static [&'static str],
    pub allowed_arguments: &'static [&'static str],
    pub permission: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApplicationMatchKind {
    Exact,
    ConservativeCorrection,
    Ambiguous,
    Unknown,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ApplicationMatch {
    pub kind: ApplicationMatchKind,
    pub entry: Option<ApplicationEntry>,
    pub original: String,
    pub confidence: f32,
}

fn entries() -> Vec<ApplicationEntry> {
    vec![
        ApplicationEntry {
            id: "notepad",
            display_name: "Notepad",
            executable: "notepad.exe",
            aliases: &["notepad", "note pad"],
            allowed_arguments: &[],
            permission: "low_risk",
        },
        ApplicationEntry {
            id: "calculator",
            display_name: "Calculator",
            executable: "calc.exe",
            aliases: &["calculator", "calc", "windows calculator"],
            allowed_arguments: &[],
            permission: "low_risk",
        },
        ApplicationEntry {
            id: "paint",
            display_name: "Paint",
            executable: "mspaint.exe",
            aliases: &["paint", "ms paint", "mspaint"],
            allowed_arguments: &[],
            permission: "low_risk",
        },
        ApplicationEntry {
            id: "chrome",
            display_name: "Google Chrome",
            executable: "chrome.exe",
            aliases: &["chrome", "google chrome"],
            allowed_arguments: &["--incognito", "--new-window"],
            permission: "low_risk",
        },
        ApplicationEntry {
            id: "firefox",
            display_name: "Mozilla Firefox",
            executable: "firefox.exe",
            aliases: &["firefox", "mozilla firefox"],
            allowed_arguments: &["--private-window", "--new-window"],
            permission: "low_risk",
        },
        ApplicationEntry {
            id: "edge",
            display_name: "Microsoft Edge",
            executable: "msedge.exe",
            aliases: &["edge", "microsoft edge", "msedge"],
            allowed_arguments: &["--inprivate", "--new-window"],
            permission: "low_risk",
        },
        ApplicationEntry {
            id: "krita",
            display_name: "Krita",
            executable: "krita.exe",
            aliases: &["krita", "krita (x64)"],
            allowed_arguments: &[],
            permission: "low_risk",
        },
    ]
}

pub fn all_entries() -> Vec<ApplicationEntry> {
    entries()
}

fn normalize(value: &str) -> String {
    value
        .to_lowercase()
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric() || ch.is_whitespace())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut previous: Vec<usize> = (0..=b.len()).collect();
    for (i, ac) in a.iter().enumerate() {
        let mut current = vec![i + 1];
        for (j, bc) in b.iter().enumerate() {
            current.push(if ac == bc {
                previous[j]
            } else {
                1 + previous[j].min(previous[j + 1]).min(current[j])
            });
        }
        previous = current;
    }
    previous[b.len()]
}

pub fn recognize_application(original: &str) -> ApplicationMatch {
    let normalized = normalize(original);
    if normalized.is_empty() {
        return ApplicationMatch {
            kind: ApplicationMatchKind::Unknown,
            entry: None,
            original: original.to_string(),
            confidence: 0.0,
        };
    }

    let mut exact = Vec::new();
    for entry in entries() {
        if normalize(entry.id) == normalized
            || normalize(entry.display_name) == normalized
            || entry
                .aliases
                .iter()
                .any(|alias| normalize(alias) == normalized)
        {
            exact.push(entry);
        }
    }
    if exact.len() == 1 {
        return ApplicationMatch {
            kind: ApplicationMatchKind::Exact,
            entry: Some(exact.remove(0)),
            original: original.to_string(),
            confidence: 1.0,
        };
    }
    if exact.len() > 1 {
        return ApplicationMatch {
            kind: ApplicationMatchKind::Ambiguous,
            entry: None,
            original: original.to_string(),
            confidence: 0.5,
        };
    }

    let mut scored: Vec<(usize, ApplicationEntry)> = Vec::new();
    for entry in entries() {
        for candidate in std::iter::once(entry.id).chain(entry.aliases.iter().copied()) {
            let candidate = normalize(candidate);
            if normalized.len() < 5 || candidate.len() < 5 {
                continue;
            }
            let distance = levenshtein(&normalized, &candidate);
            let max_len = normalized.len().max(candidate.len());
            if distance <= 1 && max_len >= 5 {
                scored.push((distance, entry.clone()));
            }
        }
    }
    scored.sort_by_key(|(distance, entry)| (*distance, entry.id));
    scored.dedup_by(|a, b| a.1.id == b.1.id);
    if scored.len() == 1 {
        let (distance, entry) = scored.remove(0);
        let confidence = 1.0 - (distance as f32 / entry.id.len().max(normalized.len()) as f32);
        if confidence >= 0.75 {
            return ApplicationMatch {
                kind: ApplicationMatchKind::ConservativeCorrection,
                entry: Some(entry),
                original: original.to_string(),
                confidence,
            };
        }
    }
    if scored.len() > 1 {
        let best = scored[0].0;
        if scored
            .iter()
            .filter(|(distance, _)| *distance == best)
            .count()
            > 1
        {
            return ApplicationMatch {
                kind: ApplicationMatchKind::Ambiguous,
                entry: None,
                original: original.to_string(),
                confidence: 0.5,
            };
        }
    }
    ApplicationMatch {
        kind: ApplicationMatchKind::Unknown,
        entry: None,
        original: original.to_string(),
        confidence: 0.0,
    }
}

pub fn recognize_applications_in_text(text: &str) -> Vec<ApplicationMatch> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut matches = Vec::new();
    for width in 1..=3 {
        for window in words.windows(width) {
            let surface = window
                .join(" ")
                .trim_matches(|ch: char| ch.is_ascii_punctuation())
                .to_string();
            if matches!(
                normalize(&surface).as_str(),
                "open" | "launch" | "start" | "and" | "or" | "in" | "the"
            ) {
                continue;
            }
            let matched = recognize_application(&surface);
            if matches!(
                matched.kind,
                ApplicationMatchKind::Exact | ApplicationMatchKind::ConservativeCorrection
            ) {
                if !matches.iter().any(|existing: &ApplicationMatch| {
                    existing.entry.as_ref().map(|entry| entry.id)
                        == matched.entry.as_ref().map(|entry| entry.id)
                }) {
                    matches.push(matched);
                }
            }
        }
    }
    matches
}

pub fn application_from_id(id: &str) -> Option<Application> {
    match id.to_lowercase().as_str() {
        "notepad" => Some(Application::Notepad),
        "calculator" | "calc" => Some(Application::Calculator),
        "paint" | "mspaint" => Some(Application::Paint),
        "chrome" | "google chrome" => Some(Application::Chrome),
        "firefox" | "mozilla firefox" => Some(Application::Firefox),
        "edge" | "microsoft edge" | "msedge" => Some(Application::Edge),
        "krita" => Some(Application::Krita),
        _ => None,
    }
}

pub fn validate_launch_arguments(id: &str, arguments: &[&str]) -> Result<(), String> {
    let entry = all_entries()
        .into_iter()
        .find(|entry| entry.id == id)
        .ok_or_else(|| "Unsupported application identifier.".to_string())?;
    for argument in arguments {
        if !entry.allowed_arguments.contains(argument) {
            return Err(format!(
                "Argument '{}' is not allowed for {}.",
                argument, entry.display_name
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_exact_names_and_aliases() {
        assert_eq!(
            recognize_application("notepad").entry.unwrap().id,
            "notepad"
        );
        assert_eq!(
            recognize_application("google chrome").entry.unwrap().id,
            "chrome"
        );
        assert_eq!(
            recognize_application("calc").entry.unwrap().id,
            "calculator"
        );
    }

    #[test]
    fn conservatively_corrects_natepad() {
        let matched = recognize_application("natepad");
        assert_eq!(matched.kind, ApplicationMatchKind::ConservativeCorrection);
        assert_eq!(matched.entry.unwrap().id, "notepad");
    }

    #[test]
    fn unknown_application_does_not_get_corrected() {
        assert_eq!(
            recognize_application("totallyunknownapp").kind,
            ApplicationMatchKind::Unknown
        );
    }

    #[test]
    fn rejects_unsupported_executable_and_arguments() {
        assert!(application_from_id("malicious.exe").is_none());
        assert!(validate_launch_arguments("notepad", &["--evil"]).is_err());
        assert!(validate_launch_arguments("unknown", &[]).is_err());
    }

    #[test]
    fn ambiguous_application_text_is_reported() {
        let matches = recognize_applications_in_text("open chrome and firefox");
        assert_eq!(matches.len(), 2);
        assert_ne!(
            matches[0].entry.as_ref().unwrap().id,
            matches[1].entry.as_ref().unwrap().id
        );
    }

    #[test]
    fn recognizes_krita_by_name_and_resolves_allowlisted_id() {
        let matched = recognize_application("Krita");
        assert_eq!(matched.kind, ApplicationMatchKind::Exact);
        assert_eq!(matched.entry.expect("Krita entry").id, "krita");
        assert_eq!(
            application_from_id("krita").map(|app| app.id()),
            Some("krita")
        );
    }
}
