use crate::token::{Token, TokenType, normalize_text, remove_extra_whitespace, tokenize_text};

pub const FEATURE_SIZE: usize = 4096;

fn hash_feature(text: &str) -> usize {
    let mut hash: u64 = 14695981039346656037;

    for byte in text.bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(1099511628211);
    }

    (hash as usize) % FEATURE_SIZE
}

fn add_feature(features: &mut [f32], name: &str, weight: f32) {
    let index = hash_feature(name);
    features[index] += weight;
}

fn is_context_word(token: &Token) -> bool {
    !matches!(
        token.token_type,
        TokenType::Punctuation | TokenType::SpecialCharacter
    )
}

fn infer_token_type(token: &str) -> Option<TokenType> {
    let tokens = tokenize_text(token);
    if tokens.len() == 1 && tokens[0].original == token {
        Some(tokens[0].token_type)
    } else {
        None
    }
}

fn case_pattern(token: &str) -> String {
    token
        .chars()
        .map(|ch| {
            if ch.is_uppercase() {
                'U'
            } else if ch.is_lowercase() {
                'L'
            } else if ch.is_ascii_digit() {
                'D'
            } else if ch == '_' {
                '_'
            } else {
                'S'
            }
        })
        .collect()
}

fn numeric_pattern(token: &str) -> &'static str {
    if token.is_empty() || !token.chars().any(char::is_numeric) {
        "none"
    } else if token.chars().all(|ch| ch.is_ascii_digit()) {
        "integer"
    } else if is_numeric_surface(token) {
        "decimal_or_signed"
    } else if token.contains(':') {
        "time_or_colon"
    } else if token.contains('-') || token.contains('/') {
        "date_or_path"
    } else {
        "mixed"
    }
}

fn is_numeric_surface(token: &str) -> bool {
    let unsigned = token
        .strip_prefix('+')
        .or_else(|| token.strip_prefix('-'))
        .unwrap_or(token);
    let mut parts = unsigned.split('.');
    let integer = parts.next().unwrap_or_default();
    let fraction = parts.next();
    let has_digit = integer.bytes().any(|byte| byte.is_ascii_digit())
        || fraction.is_some_and(|digits| digits.bytes().any(|byte| byte.is_ascii_digit()));
    let integer_valid = integer.bytes().all(|byte| byte.is_ascii_digit());
    let fraction_valid = fraction.is_none_or(|digits| {
        !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
    });
    has_digit && integer_valid && fraction_valid && parts.next().is_none()
}

fn symbol_pattern(token: &str) -> String {
    token
        .chars()
        .filter(|ch| !ch.is_alphanumeric() && *ch != '_')
        .map(|ch| format!("U+{:04X}", ch as u32))
        .collect::<Vec<_>>()
        .join("_")
}

fn length_bucket(length: usize) -> &'static str {
    match length {
        0 => "empty",
        1..=4 => "short",
        5..=8 => "medium",
        9..=16 => "long",
        _ => "very_long",
    }
}

fn collect_named_features(
    token: &str,
    token_type: Option<TokenType>,
    context: &str,
) -> Vec<(String, f32)> {
    let normalized = normalize_text(token);
    let characters: Vec<char> = token.chars().collect();
    let normalized_characters: Vec<char> = normalized.chars().collect();
    let mut named = Vec::new();
    let mut push = |name: String, weight: f32| named.push((name, weight));

    push(format!("TOKEN_UNIGRAM={normalized}"), 3.0);
    push(format!("TOKEN_ORIGINAL={token}"), 1.5);
    push(format!("TOKEN_CASE_PATTERN={}", case_pattern(token)), 0.5);
    push(
        format!("TOKEN_NUMERIC_PATTERN={}", numeric_pattern(token)),
        0.5,
    );
    push(
        format!("TOKEN_SYMBOL_PATTERN={}", symbol_pattern(token)),
        0.5,
    );
    push(format!("WORD_LENGTH={}", characters.len()), 0.5);
    push(
        format!("WORD_LENGTH_BUCKET={}", length_bucket(characters.len())),
        0.5,
    );

    let token_type = token_type.or_else(|| infer_token_type(token));
    let type_name = token_type
        .map(|kind| format!("{kind:?}"))
        .unwrap_or_else(|| "Unknown".to_string());
    push(format!("TOKEN_TYPE={type_name}"), 1.0);
    let quoted = token_type == Some(TokenType::QuotedPhrase)
        || (token.starts_with('"') && token.ends_with('"'))
        || (token.starts_with('\'') && token.ends_with('\''));
    push(format!("CONTEXT_QUOTED={quoted}"), 0.5);

    for width in 1..=4 {
        if characters.len() >= width {
            push(
                format!(
                    "PREFIX_{width}={}",
                    characters[..width].iter().collect::<String>()
                ),
                0.75,
            );
            push(
                format!(
                    "SUFFIX_{width}={}",
                    characters[characters.len() - width..]
                        .iter()
                        .collect::<String>()
                ),
                0.75,
            );
        }
        if normalized_characters.len() >= width {
            push(
                format!(
                    "PREFIX_NORMALIZED_{width}={}",
                    normalized_characters[..width].iter().collect::<String>()
                ),
                0.5,
            );
            push(
                format!(
                    "SUFFIX_NORMALIZED_{width}={}",
                    normalized_characters[normalized_characters.len() - width..]
                        .iter()
                        .collect::<String>()
                ),
                0.5,
            );
        }
    }

    for n in 2..=4 {
        for window in normalized_characters.windows(n) {
            push(
                format!("TOKEN_CHAR_{n}={}", window.iter().collect::<String>()),
                0.5,
            );
        }
        for window in characters.windows(n) {
            push(
                format!("TOKEN_CHAR_CASE_{n}={}", window.iter().collect::<String>()),
                0.25,
            );
        }
    }

    let normalized_context = remove_extra_whitespace(&normalize_text(context));
    let preserved_context = remove_extra_whitespace(context);
    push(format!("CONTEXT={normalized_context}"), 0.5);
    push(format!("CONTEXT_ORIGINAL={preserved_context}"), 0.25);

    let all_context_tokens = tokenize_text(context);
    let context_words: Vec<&Token> = all_context_tokens
        .iter()
        .filter(|context_token| is_context_word(context_token))
        .collect();

    for context_token in &context_words {
        push(
            format!("CONTEXT_UNIGRAM={}", context_token.normalized),
            0.75,
        );
    }
    for pair in context_words.windows(2) {
        push(
            format!(
                "CONTEXT_BIGRAM={}|{}",
                pair[0].normalized, pair[1].normalized
            ),
            0.5,
        );
    }
    for triple in context_words.windows(3) {
        push(
            format!(
                "CONTEXT_TRIGRAM={}|{}|{}",
                triple[0].normalized, triple[1].normalized, triple[2].normalized
            ),
            0.5,
        );
    }

    let target_position = context_words
        .iter()
        .position(|context_token| context_token.normalized == normalized);
    if let Some(position) = target_position {
        let previous = position.checked_sub(1).map(|index| context_words[index]);
        let next = context_words.get(position + 1).copied();
        let previous_text = previous.map_or("<BOS>", |item| item.normalized.as_str());
        let next_text = next.map_or("<EOS>", |item| item.normalized.as_str());
        let target_type = token_type
            .map(|kind| format!("{kind:?}"))
            .unwrap_or_else(|| "Unknown".to_string());
        let previous_type = previous.map_or("Boundary", |item| match item.token_type {
            TokenType::Word => "Word",
            TokenType::QuotedPhrase => "QuotedPhrase",
            TokenType::Url => "Url",
            TokenType::Domain => "Domain",
            TokenType::EmailAddress => "EmailAddress",
            TokenType::WindowsPath => "WindowsPath",
            TokenType::FileName => "FileName",
            TokenType::DateTime => "DateTime",
            TokenType::Number => "Number",
            TokenType::Punctuation => "Punctuation",
            TokenType::SpecialCharacter => "SpecialCharacter",
        });
        let next_type = next.map_or("Boundary", |item| match item.token_type {
            TokenType::Word => "Word",
            TokenType::QuotedPhrase => "QuotedPhrase",
            TokenType::Url => "Url",
            TokenType::Domain => "Domain",
            TokenType::EmailAddress => "EmailAddress",
            TokenType::WindowsPath => "WindowsPath",
            TokenType::FileName => "FileName",
            TokenType::DateTime => "DateTime",
            TokenType::Number => "Number",
            TokenType::Punctuation => "Punctuation",
            TokenType::SpecialCharacter => "SpecialCharacter",
        });
        push(format!("CONTEXT_PREVIOUS={previous_text}"), 1.0);
        push(format!("CONTEXT_NEXT={next_text}"), 1.0);
        push(
            format!("CONTEXT_POSITION={}/{}", position, context_words.len()),
            0.5,
        );
        push(format!("CONTEXT_PREV_TYPE={previous_type}"), 0.5);
        push(format!("CONTEXT_NEXT_TYPE={next_type}"), 0.5);
        push(
            format!("CONTEXT_RELATION={previous_type}|{target_type}|{next_type}"),
            0.75,
        );
        push(
            format!("CONTEXT_PREV_BIGRAM={previous_text}|{normalized}"),
            0.75,
        );
        push(
            format!("CONTEXT_NEXT_BIGRAM={normalized}|{next_text}"),
            0.75,
        );

        let nearby_start = position.saturating_sub(2);
        let nearby_end = (position + 3).min(context_words.len());
        let nearby = context_words[nearby_start..nearby_end]
            .iter()
            .map(|item| item.normalized.as_str())
            .collect::<Vec<_>>()
            .join("|");
        push(format!("CONTEXT_NEARBY={nearby}"), 0.5);
    } else {
        push("CONTEXT_PREVIOUS=<BOS>".to_string(), 0.5);
        push("CONTEXT_NEXT=<EOS>".to_string(), 0.5);
        push("CONTEXT_POSITION=unknown".to_string(), 0.25);
    }

    named
}

fn vectorize(named_features: Vec<(String, f32)>) -> Vec<f32> {
    let mut features = vec![0.0; FEATURE_SIZE];
    for (name, weight) in named_features {
        add_feature(&mut features, &name, weight);
    }
    features
}

pub fn extract_features(token: &str, context: &str) -> Vec<f32> {
    vectorize(collect_named_features(
        token,
        infer_token_type(token),
        context,
    ))
}

pub fn extract_token_features(token: &Token, context: &str) -> Vec<f32> {
    vectorize(collect_named_features(
        &token.original,
        Some(token.token_type),
        context,
    ))
}

pub fn extract_structured_token_features(tokens: &[Token], index: usize) -> Option<Vec<f32>> {
    let token = tokens.get(index)?;
    let context = tokens
        .iter()
        .map(|item| item.original.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    Some(vectorize(collect_named_features(
        &token.original,
        Some(token.token_type),
        &context,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::token::tokenize_text;
    use std::collections::HashSet;

    #[test]
    fn extracts_linguistic_and_neighbor_features_deterministically() {
        let context = "Open Chrome and visit github.com";
        let tokens = tokenize_text(context);
        let token = tokens
            .iter()
            .find(|token| token.original == "github.com")
            .expect("domain token should be present");
        let named = collect_named_features(&token.original, Some(token.token_type), context);
        let names: HashSet<_> = named.iter().map(|(name, _)| name.as_str()).collect();

        for feature in [
            "TOKEN_UNIGRAM=github.com",
            "CONTEXT_PREVIOUS=visit",
            "CONTEXT_POSITION=4/5",
            "PREFIX_1=g",
            "SUFFIX_3=com",
            "WORD_LENGTH=10",
            "TOKEN_TYPE=Domain",
            "CONTEXT_QUOTED=false",
        ] {
            assert!(names.contains(feature), "missing feature: {feature}");
        }
        assert!(
            names
                .iter()
                .any(|feature| feature.starts_with("CONTEXT_TRIGRAM="))
        );

        assert_eq!(
            extract_token_features(token, context),
            extract_token_features(token, context)
        );
    }

    #[test]
    fn retains_case_sensitive_surfaces_and_token_metadata() {
        let upper_path = tokenize_text(r"C:\Apps\Paint.exe");
        let lower_path = tokenize_text(r"c:\apps\paint.exe");
        let upper = &upper_path[0];
        let lower = &lower_path[0];

        assert_eq!(upper.token_type, TokenType::WindowsPath);
        assert_eq!(upper.normalized, lower.normalized);
        assert_ne!(
            extract_token_features(upper, &upper.original),
            extract_token_features(lower, &lower.original)
        );

        let features = extract_token_features(upper, &upper.original);
        assert_eq!(features.len(), FEATURE_SIZE);
        assert!(features.iter().any(|value| *value != 0.0));
    }

    #[test]
    fn derives_full_context_from_structured_tokens_without_panicking() {
        let tokens = tokenize_text("Open Chrome and visit github.com");
        let target = tokens
            .iter()
            .position(|token| token.original == "github.com")
            .expect("domain token should be present");

        assert!(extract_structured_token_features(&tokens, target).is_some());
        assert!(extract_structured_token_features(&tokens, tokens.len()).is_none());
    }
}
