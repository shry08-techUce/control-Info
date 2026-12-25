mod classify_label;
pub mod features;
pub mod classifier;
pub mod label_manager;
pub mod model_loader;
pub mod training;
use self::classify_label::{classify_token, TokenLabel};
pub fn label_tokens(tokens: Vec<String>) {
    for token in tokens {
        let label = classify_token(&token);
        println!("Token: {}, Label: {:?}", token, label);
    }
}