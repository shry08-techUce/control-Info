pub mod classifier;
mod classify_label;
pub mod features;
pub mod label_manager;
pub mod model_loader;
pub mod training;
pub use self::classify_label::TokenLabel;

use self::classify_label::classify_token;
use crate::token::Token;

pub fn label_tokens(tokens: &mut [Token]) {
    for token in tokens {
        token.label = classify_token(&token.normalized);
        println!(
            "Token: {} | normalized: {} | label: {:?}",
            token.original, token.normalized, token.label
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::token::tokenize_text;

    #[test]
    fn labels_structured_url_email_and_datetime_tokens() {
        let mut tokens =
            tokenize_text("Open https://google.com mail a@b.com at 10:30 visit google.com");
        label_tokens(&mut tokens);

        assert_eq!(
            tokens
                .iter()
                .find(|token| token.original == "https://google.com")
                .unwrap()
                .label,
            TokenLabel::WebsiteLink
        );
        assert_eq!(
            tokens
                .iter()
                .find(|token| token.original == "a@b.com")
                .unwrap()
                .label,
            TokenLabel::EmailAddress
        );
        assert_eq!(
            tokens
                .iter()
                .find(|token| token.original == "10:30")
                .unwrap()
                .label,
            TokenLabel::DateTime
        );
        assert_eq!(
            tokens
                .iter()
                .rev()
                .find(|token| token.original == "google.com")
                .unwrap()
                .label,
            TokenLabel::Domain
        );
    }
}
