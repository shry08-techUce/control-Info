use crate::nlp::TokenLabel;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    Word,
    QuotedPhrase,
    Url,
    Domain,
    EmailAddress,
    WindowsPath,
    FileName,
    DateTime,
    Number,
    Punctuation,
    SpecialCharacter,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenSpan {
    pub start_index: usize,
    pub end_index: usize,
    pub token_type: TokenType,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub original: String,
    pub normalized: String,
    pub token_type: TokenType,
    pub position: usize,
    /// UTF-8 byte offset into the original input (inclusive).
    pub start_index: usize,
    /// UTF-8 byte offset into the original input (exclusive).
    pub end_index: usize,
    /// Unicode scalar-value offset into the original input (inclusive).
    pub start_char: usize,
    /// Unicode scalar-value offset into the original input (exclusive).
    pub end_char: usize,
    pub label: TokenLabel,
    pub confidence: f32,
}

#[derive(Clone, Copy)]
struct Candidate {
    start: usize,
    end: usize,
    token_type: TokenType,
    priority: u8,
}

pub fn normalize_text(text: &str) -> String {
    text.to_lowercase()
}

pub fn remove_extra_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn starts_at(text: &str, start: usize, needle: &str) -> bool {
    text.get(start..)
        .and_then(|remaining| remaining.get(..needle.len()))
        .map(|prefix| prefix.eq_ignore_ascii_case(needle))
        .unwrap_or(false)
}

fn trim_trailing_sentence_punctuation(text: &str, start: usize, mut end: usize) -> usize {
    while end > start {
        let Some(ch) = text[..end].chars().next_back() else {
            break;
        };
        if matches!(ch, '.' | ',' | '!' | '?' | ';' | ':' | ')' | ']' | '}') {
            end -= ch.len_utf8();
        } else {
            break;
        }
    }
    end
}

fn scan_until_delimiter(text: &str, start: usize) -> usize {
    text[start..]
        .char_indices()
        .find(|(_, ch)| ch.is_whitespace() || matches!(ch, '"' | '<' | '>'))
        .map(|(offset, _)| start + offset)
        .unwrap_or(text.len())
}

fn trim_entity_punctuation(text: &str, start: usize, mut end: usize) -> usize {
    loop {
        let Some(ch) = text[start..end].chars().next_back() else {
            break;
        };
        let should_trim = match ch {
            '.' | ',' | '!' | '?' | ';' | ':' => true,
            ')' => text[start..end].matches(')').count() > text[start..end].matches('(').count(),
            ']' => text[start..end].matches(']').count() > text[start..end].matches('[').count(),
            '}' => text[start..end].matches('}').count() > text[start..end].matches('{').count(),
            _ => false,
        };
        if should_trim {
            end -= ch.len_utf8();
        } else {
            break;
        }
    }
    end
}

fn valid_email(value: &str) -> bool {
    let Some((local, domain)) = value.split_once('@') else {
        return false;
    };
    !local.is_empty()
        && !domain.is_empty()
        && !domain.starts_with('.')
        && !domain.ends_with('.')
        && domain.contains('.')
        && !value.chars().any(char::is_whitespace)
}

fn scan_quoted(text: &str, start: usize) -> Option<usize> {
    let quote = text.get(start..)?.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let mut escaped = false;
    for (offset, ch) in text[start + quote.len_utf8()..].char_indices() {
        if ch == quote && !escaped {
            return Some(start + quote.len_utf8() + offset + ch.len_utf8());
        }
        if ch == '\\' && !escaped {
            escaped = true;
        } else {
            escaped = false;
        }
    }
    Some(text.len())
}

pub fn detect_quoted_phrases(text: &str) -> Vec<TokenSpan> {
    text.char_indices()
        .filter_map(|(start, ch)| {
            if ch != '"' && ch != '\'' {
                return None;
            }
            scan_quoted(text, start).map(|end| TokenSpan {
                start_index: start,
                end_index: end,
                token_type: TokenType::QuotedPhrase,
            })
        })
        .collect()
}

pub fn detect_urls(text: &str) -> Vec<TokenSpan> {
    let mut spans = Vec::new();
    for (start, _) in text.char_indices() {
        let scheme_length = if starts_at(text, start, "https://") {
            8
        } else if starts_at(text, start, "http://") {
            7
        } else if starts_at(text, start, "www.") {
            4
        } else {
            continue;
        };
        let scanned_end = scan_until_delimiter(text, start);
        let end = trim_entity_punctuation(text, start, scanned_end);
        let host_start = start + scheme_length;
        if end > host_start
            && text[host_start..end]
                .chars()
                .next()
                .map(|ch| ch.is_ascii_alphanumeric())
                .unwrap_or(false)
        {
            spans.push(TokenSpan {
                start_index: start,
                end_index: end,
                token_type: TokenType::Url,
            });
        }
    }
    spans
}

pub fn detect_domains(text: &str) -> Vec<TokenSpan> {
    let mut spans = Vec::new();
    for (start, ch) in text.char_indices() {
        if !ch.is_ascii_alphanumeric() {
            continue;
        }
        if start > 0
            && text[..start]
                .chars()
                .next_back()
                .map(|previous| previous.is_ascii_alphanumeric() || matches!(previous, '.' | '-'))
                .unwrap_or(false)
        {
            continue;
        }
        let scanned_end = text[start..]
            .char_indices()
            .take_while(|(_, current)| {
                current.is_ascii_alphanumeric() || matches!(current, '.' | '-')
            })
            .last()
            .map(|(offset, current)| start + offset + current.len_utf8())
            .unwrap_or(start);
        let end = trim_entity_punctuation(text, start, scanned_end);
        let domain = &text[start..end];
        if let Some((name, suffix)) = domain.rsplit_once('.') {
            if !name.is_empty()
                && suffix.len() >= 2
                && suffix.bytes().all(|byte| byte.is_ascii_alphabetic())
            {
                spans.push(TokenSpan {
                    start_index: start,
                    end_index: end,
                    token_type: TokenType::Domain,
                });
            }
        }
    }
    spans
}

pub fn detect_email_addresses(text: &str) -> Vec<TokenSpan> {
    let mut spans = Vec::new();
    let mut start = None;
    for (index, ch) in text
        .char_indices()
        .chain(std::iter::once((text.len(), ' ')))
    {
        if ch.is_whitespace()
            || matches!(
                ch,
                '<' | '>' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\''
            )
        {
            if let Some(token_start) = start.take() {
                let token_end = trim_trailing_sentence_punctuation(text, token_start, index);
                if valid_email(&text[token_start..token_end]) {
                    spans.push(TokenSpan {
                        start_index: token_start,
                        end_index: token_end,
                        token_type: TokenType::EmailAddress,
                    });
                }
            }
        } else if start.is_none() {
            start = Some(index);
        }
    }
    spans
}

pub fn detect_windows_paths(text: &str) -> Vec<TokenSpan> {
    let mut spans = Vec::new();
    for (start, ch) in text.char_indices() {
        let drive_path = ch.is_ascii_alphabetic()
            && text
                .get(start + 1..start + 3)
                .map(|part| part == ":\\" || part == ":/")
                .unwrap_or(false);
        let unc_path = text
            .get(start..start + 2)
            .map(|part| part == "\\\\" || part == "//")
            .unwrap_or(false);
        if !drive_path && !unc_path {
            continue;
        }

        let scanned_end = scan_until_delimiter(text, start);
        let end = trim_entity_punctuation(text, start, scanned_end);
        let path_start = if drive_path { start + 3 } else { start + 2 };
        let has_path_content = if drive_path {
            end > path_start
        } else {
            end > path_start
                && text[path_start..end]
                    .chars()
                    .any(|ch| ch == '\\' || ch == '/')
        };
        if has_path_content {
            spans.push(TokenSpan {
                start_index: start,
                end_index: end,
                token_type: TokenType::WindowsPath,
            });
        }
    }
    spans
}

fn parse_date_or_time(value: &str) -> bool {
    let date_parts: Vec<&str> = value.split('-').collect();
    if date_parts.len() == 3 && date_parts[0].len() == 4 {
        if let (Ok(year), Ok(month), Ok(day)) = (
            date_parts[0].parse::<u32>(),
            date_parts[1].parse::<u32>(),
            date_parts[2].parse::<u32>(),
        ) {
            return (1..=12).contains(&month) && (1..=31).contains(&day) && year > 0;
        }
    }

    let slash_parts: Vec<&str> = value.split('/').collect();
    if slash_parts.len() == 3 && slash_parts[2].len() == 4 {
        if let (Ok(month), Ok(day), Ok(year)) = (
            slash_parts[0].parse::<u32>(),
            slash_parts[1].parse::<u32>(),
            slash_parts[2].parse::<u32>(),
        ) {
            return (1..=12).contains(&month) && (1..=31).contains(&day) && year > 0;
        }
    }

    let lower = value.to_ascii_lowercase();
    let time = lower.trim_end_matches("am").trim_end_matches("pm");
    let time_parts: Vec<&str> = time.split(':').collect();
    if (time_parts.len() == 2 || time_parts.len() == 3)
        && time_parts
            .iter()
            .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
    {
        if let (Ok(hour), Ok(minute)) = (time_parts[0].parse::<u32>(), time_parts[1].parse::<u32>())
        {
            let seconds_valid = time_parts.len() == 2
                || time_parts[2]
                    .parse::<u32>()
                    .map(|second| second <= 59)
                    .unwrap_or(false);
            let twelve_hour = lower.ends_with("am") || lower.ends_with("pm");
            return minute <= 59
                && seconds_valid
                && if twelve_hour {
                    (1..=12).contains(&hour)
                } else {
                    hour <= 23
                };
        }
    }
    false
}

pub fn detect_dates_and_times(text: &str) -> Vec<TokenSpan> {
    let mut spans = Vec::new();
    for (start, ch) in text.char_indices() {
        if !ch.is_ascii_digit()
            || (start > 0
                && text[..start]
                    .chars()
                    .next_back()
                    .map(|c| c.is_ascii_alphanumeric())
                    .unwrap_or(false))
        {
            continue;
        }
        let mut end = start;
        for (offset, candidate) in text[start..].char_indices() {
            if candidate.is_ascii_digit()
                || matches!(
                    candidate,
                    '-' | '/' | ':' | 'a' | 'A' | 'p' | 'P' | 'm' | 'M'
                )
            {
                end = start + offset + candidate.len_utf8();
            } else {
                break;
            }
        }
        if end > start && parse_date_or_time(&text[start..end]) {
            spans.push(TokenSpan {
                start_index: start,
                end_index: end,
                token_type: TokenType::DateTime,
            });
        }
    }
    spans
}

pub fn detect_numbers(text: &str) -> Vec<TokenSpan> {
    let mut spans = Vec::new();
    for (start, ch) in text.char_indices() {
        if !ch.is_ascii_digit()
            && !(matches!(ch, '+' | '-')
                && text[start + ch.len_utf8()..]
                    .chars()
                    .next()
                    .map(|next| next.is_ascii_digit())
                    .unwrap_or(false))
        {
            continue;
        }
        if start > 0
            && text[..start]
                .chars()
                .next_back()
                .map(|previous| previous.is_ascii_alphanumeric())
                .unwrap_or(false)
        {
            continue;
        }
        let mut end = start;
        let mut decimal_seen = false;
        for (offset, candidate) in text[start..].char_indices() {
            if candidate.is_ascii_digit() {
                end = start + offset + candidate.len_utf8();
            } else if candidate == '.' && !decimal_seen {
                decimal_seen = true;
                end = start + offset + candidate.len_utf8();
            } else {
                break;
            }
        }
        if text[start..end].ends_with('.') {
            end -= 1;
        }
        if end > start && text[start..end].parse::<f64>().is_ok() {
            spans.push(TokenSpan {
                start_index: start,
                end_index: end,
                token_type: TokenType::Number,
            });
        }
    }
    spans
}

fn detect_filenames(text: &str) -> Vec<TokenSpan> {
    const EXTENSIONS: &[&str] = &[
        "txt", "pdf", "doc", "docx", "xls", "xlsx", "csv", "json", "xml", "html", "css", "js",
        "ts", "rs", "py", "java", "md", "log", "jpg", "jpeg", "png", "gif", "exe", "dll", "zip",
    ];
    let mut spans = Vec::new();
    for (start, ch) in text.char_indices() {
        if !ch.is_alphanumeric() && ch != '_' && ch != '-' {
            continue;
        }
        if start > 0
            && text[..start]
                .chars()
                .next_back()
                .map(|previous| previous.is_alphanumeric() || previous == '_' || previous == '-')
                .unwrap_or(false)
        {
            continue;
        }
        let end = text[start..]
            .char_indices()
            .take_while(|(_, current)| {
                current.is_alphanumeric() || matches!(current, '_' | '-' | '.')
            })
            .last()
            .map(|(offset, current)| start + offset + current.len_utf8())
            .unwrap_or(start);
        let value = &text[start..end];
        if let Some((name, extension)) = value.rsplit_once('.') {
            if !name.is_empty()
                && EXTENSIONS
                    .iter()
                    .any(|known| extension.eq_ignore_ascii_case(known))
            {
                spans.push(TokenSpan {
                    start_index: start,
                    end_index: end,
                    token_type: TokenType::FileName,
                });
            }
        }
    }
    spans
}

fn collect_candidates(text: &str) -> Vec<Candidate> {
    let mut candidates = Vec::new();
    let detectors = [
        (detect_quoted_phrases(text), 0),
        (detect_urls(text), 1),
        (detect_email_addresses(text), 2),
        (detect_windows_paths(text), 3),
        (detect_dates_and_times(text), 4),
        (detect_filenames(text), 5),
        (detect_domains(text), 6),
        (detect_numbers(text), 7),
    ];
    for (spans, priority) in detectors {
        candidates.extend(spans.into_iter().map(|span| Candidate {
            start: span.start_index,
            end: span.end_index,
            token_type: span.token_type,
            priority,
        }));
    }
    candidates.sort_by(|left, right| {
        left.start
            .cmp(&right.start)
            .then(left.priority.cmp(&right.priority))
            .then(right.end.cmp(&left.end))
    });
    candidates
}

fn is_punctuation(ch: char) -> bool {
    ch.is_ascii_punctuation()
}

fn is_combining_mark(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F
    )
}

fn is_token_separator(ch: char) -> bool {
    ch.is_whitespace()
        || is_punctuation(ch)
        || (!ch.is_alphanumeric() && ch != '_' && !ch.is_ascii() && !is_combining_mark(ch))
}

pub fn tokenize_text(text: &str) -> Vec<Token> {
    let candidates = collect_candidates(text);
    let char_offsets: Vec<usize> = text
        .char_indices()
        .map(|(byte_index, _)| byte_index)
        .chain(std::iter::once(text.len()))
        .collect();
    let mut tokens = Vec::new();
    let mut byte_index = 0;
    let mut candidate_index = 0;

    while byte_index < text.len() {
        let ch = text[byte_index..]
            .chars()
            .next()
            .expect("byte index is a character boundary");
        if ch.is_whitespace() {
            byte_index += ch.len_utf8();
            continue;
        }

        while candidate_index < candidates.len() && candidates[candidate_index].start < byte_index {
            candidate_index += 1;
        }
        if let Some(candidate) = candidates
            .get(candidate_index)
            .filter(|candidate| candidate.start == byte_index)
        {
            push_token(
                text,
                candidate.start,
                candidate.end,
                candidate.token_type,
                &char_offsets,
                &mut tokens,
            );
            byte_index = candidate.end;
            continue;
        }

        if is_token_separator(ch) && !ch.is_whitespace() {
            let token_type = if ch.is_ascii_punctuation() {
                TokenType::Punctuation
            } else {
                TokenType::SpecialCharacter
            };
            let end = byte_index + ch.len_utf8();
            push_token(
                text,
                byte_index,
                end,
                token_type,
                &char_offsets,
                &mut tokens,
            );
            byte_index = end;
            continue;
        }

        let start = byte_index;
        byte_index += ch.len_utf8();
        while byte_index < text.len() {
            let next = text[byte_index..]
                .chars()
                .next()
                .expect("byte index is a character boundary");
            if is_token_separator(next) {
                break;
            }
            byte_index += next.len_utf8();
        }
        push_token(
            text,
            start,
            byte_index,
            TokenType::Word,
            &char_offsets,
            &mut tokens,
        );
    }
    tokens
}

fn push_token(
    text: &str,
    start: usize,
    end: usize,
    token_type: TokenType,
    char_offsets: &[usize],
    tokens: &mut Vec<Token>,
) {
    let original = text[start..end].to_string();
    let start_char = char_offsets
        .binary_search(&start)
        .expect("token begins at a character boundary");
    let end_char = char_offsets
        .binary_search(&end)
        .expect("token ends at a character boundary");
    tokens.push(Token {
        normalized: normalize_text(&original),
        original,
        token_type,
        position: tokens.len(),
        start_index: start,
        end_index: end,
        start_char,
        end_char,
        label: TokenLabel::Unknown,
        confidence: 0.0,
    });
}

/// Compatibility entry point; unlike the previous version, it preserves token metadata.
pub fn token(text: String) -> Vec<Token> {
    tokenize_text(&text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn originals(text: &str) -> Vec<String> {
        tokenize_text(text)
            .into_iter()
            .map(|token| token.original)
            .collect()
    }

    #[test]
    fn tokenizes_simple_and_mixed_case_sentences() {
        let tokens = tokenize_text("Open Chrome and GO");
        assert_eq!(
            tokens
                .iter()
                .map(|token| token.original.as_str())
                .collect::<Vec<_>>(),
            ["Open", "Chrome", "and", "GO"]
        );
        assert_eq!(tokens[0].normalized, "open");
        assert_eq!(tokens[3].normalized, "go");
    }

    #[test]
    fn collapses_whitespace_without_changing_token_offsets() {
        assert_eq!(remove_extra_whitespace("a \t  b\nc"), "a b c");
        let tokens = tokenize_text("a   b");
        assert_eq!((tokens[1].start_index, tokens[1].end_index), (4, 5));
    }

    #[test]
    fn preserves_quoted_phrases_and_unclosed_quotes() {
        let tokens = tokenize_text("Create a folder named \"AI Projects\"");
        assert!(
            tokens
                .iter()
                .any(|token| token.original == "\"AI Projects\""
                    && token.token_type == TokenType::QuotedPhrase)
        );
        assert_eq!(
            originals("say \"unfinished phrase"),
            ["say", "\"unfinished phrase"]
        );
    }

    #[test]
    fn preserves_windows_paths_and_filenames() {
        let tokens = tokenize_text(r#"Create "AI Projects" in D:\Documents report.pdf"#);
        assert!(
            tokens.iter().any(|token| token.original == r"D:\Documents"
                && token.token_type == TokenType::WindowsPath)
        );
        assert!(
            tokens
                .iter()
                .any(|token| token.original == "report.pdf"
                    && token.token_type == TokenType::FileName)
        );
        assert_eq!(
            originals(r"D:\dir(name)\file.txt"),
            [r"D:\dir(name)\file.txt"]
        );
    }

    #[test]
    fn preserves_valid_urls_and_email_addresses_but_not_invalid_urls() {
        assert_eq!(
            originals("Open https://google.com, email a@b.com"),
            ["Open", "https://google.com", ",", "email", "a@b.com"]
        );
        assert_eq!(
            originals("go to https://"),
            ["go", "to", "https", ":", "/", "/"]
        );
        assert_eq!(
            originals("visit https://example.com/a_(b)."),
            ["visit", "https://example.com/a_(b)", "."]
        );
    }

    #[test]
    fn detects_numbers_dates_and_times() {
        let tokens = tokenize_text("12 3.5 2025-12-25 10:30");
        assert!(
            tokens
                .iter()
                .any(|token| token.original == "12" && token.token_type == TokenType::Number)
        );
        assert!(
            tokens
                .iter()
                .any(|token| token.original == "3.5" && token.token_type == TokenType::Number)
        );
        assert!(
            tokens
                .iter()
                .any(|token| token.original == "2025-12-25"
                    && token.token_type == TokenType::DateTime)
        );
        assert!(
            tokens
                .iter()
                .any(|token| token.original == "10:30" && token.token_type == TokenType::DateTime)
        );
    }

    #[test]
    fn keeps_unicode_offsets_safe_and_distinguishes_characters_from_bytes() {
        let tokens = tokenize_text("café 猫");
        assert_eq!(tokens[0].original, "café");
        assert_eq!((tokens[1].start_index, tokens[1].start_char), (6, 5));
        assert_eq!(tokens[1].original, "猫");
        assert_eq!(originals("cafe\u{301}"), ["cafe\u{301}"]);
    }

    #[test]
    fn handles_empty_repeated_punctuation_and_long_input() {
        assert!(tokenize_text("").is_empty());
        assert!(tokenize_text(" \t\n").is_empty());
        assert_eq!(originals("wow!!!"), ["wow", "!", "!", "!"]);
        let long = format!("{} end", "word ".repeat(20_000));
        assert_eq!(tokenize_text(&long).len(), 20_001);
    }

    #[test]
    fn records_original_positions_and_initial_classification() {
        let input = r#"Create a folder named "AI Projects" in D:\Documents"#;
        let tokens = tokenize_text(input);
        let phrase = tokens
            .iter()
            .find(|token| token.original == "\"AI Projects\"")
            .unwrap();
        let path = tokens
            .iter()
            .find(|token| token.original == r"D:\Documents")
            .unwrap();
        assert_eq!(
            &input[phrase.start_index..phrase.end_index],
            phrase.original
        );
        assert_eq!(&input[path.start_index..path.end_index], path.original);
        assert_eq!(phrase.position, 4);
        assert_eq!(phrase.label, TokenLabel::Unknown);
        assert_eq!(phrase.confidence, 0.0);
    }

    #[test]
    fn detects_entities_in_mixed_input() {
        assert_eq!(
            originals("Open D:\\Work and https://example.com now"),
            ["Open", "D:\\Work", "and", "https://example.com", "now"]
        );
    }
}
