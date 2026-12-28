use crate::nlp;
use crate::token::{Token, tokenize_text};
use std::io::{self, Write};

#[derive(Debug, Clone, PartialEq)]
pub struct ProcessingResult {
    pub tokens: Vec<Token>,
    pub classifications: Vec<nlp::ClassificationResult>,
    pub ml_error: Option<nlp::PythonPredictionError>,
    pub nlu: nlp::nlu::NLUResult,
}

pub fn process_input(input: &str) -> io::Result<ProcessingResult> {
    let mut tokens = tokenize_text(input);
    let classification_batch = nlp::classify_tokens_with_ml(&mut tokens, input);
    writeln!(io::stdout().lock(), "Processed tokens: {tokens:#?}")?;
    writeln!(
        io::stdout().lock(),
        "Classification results: {:#?}",
        classification_batch.results
    )?;
    let nlu = nlp::nlu::process_nlu(input, tokens.clone(), &nlp::nlu::NLUContext::default());
    writeln!(io::stdout().lock(), "NLU result: {}", serde_json::to_string_pretty(&nlu).unwrap_or_else(|_| "{}".to_string()))?;
    Ok(ProcessingResult {
        tokens,
        classifications: classification_batch.results,
        ml_error: classification_batch.ml_error,
        nlu,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nlp::TokenLabel;
    use crate::token::TokenType;

    #[test]
    fn processes_empty_and_plain_text_input() {
        assert!(
            process_input("")
                .expect("writing processed tokens should succeed")
                .tokens
                .is_empty()
        );

        let result =
            process_input("Open Calculator").expect("writing processed tokens should succeed");
        assert_eq!(result.tokens[0].label, TokenLabel::Action);
        assert_eq!(result.tokens[1].label, TokenLabel::Application);
    }

    #[test]
    fn classifies_structured_tokens_and_preserves_mixed_case() {
        let result = process_input(
            "Visit HTTPS://Example.com, email User@example.com, open D:\\Work\\Report.pdf café D:\\Work\\",
        )
        .expect("writing processed tokens should succeed");

        let find = |original: &str| {
            result
                .tokens
                .iter()
                .find(|token| token.original == original)
                .expect("expected token should be present")
        };
        assert_eq!(find("HTTPS://Example.com").token_type, TokenType::Url);
        assert_eq!(find("HTTPS://Example.com").label, TokenLabel::WebsiteLink);
        assert_eq!(find("User@example.com").label, TokenLabel::EmailAddress);
        assert_eq!(find(r"D:\Work\Report.pdf").label, TokenLabel::FilePath);
        assert!(
            result
                .tokens
                .iter()
                .any(|token| token.original == "D:\\Work\\" && token.label == TokenLabel::FilePath)
        );
        assert_eq!(find("café").normalized, "café");
        assert_eq!(find("Visit").normalized, "visit");
    }
}
