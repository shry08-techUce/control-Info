use crate::nlp::features::{FEATURE_SIZE, extract_features, extract_token_features};

use crate::nlp::classify_label::TokenLabel;
use crate::token::Token;
use serde::{Deserialize, Serialize};

const CLASS_COUNT: usize = 18;

#[derive(Debug, Clone)]
pub struct DerivedToken {
    pub text: String,
    pub context: String,
}

#[derive(Debug, Clone)]
pub struct TrainingExample {
    pub token: String,
    pub context: String,
    pub label: TokenLabel,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AlternativePrediction {
    pub label: TokenLabel,
    pub confidence: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ClassificationSource {
    PythonMl,
    RuleBasedFallback,
    LegacyRust,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ClassificationStatus {
    Classified,
    Unknown,
    Fallback,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ClassificationError {
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ClassificationResult {
    pub token: String,
    pub original: String,
    pub position: Option<usize>,
    pub start_index: Option<usize>,
    pub end_index: Option<usize>,
    pub start_char: Option<usize>,
    pub end_char: Option<usize>,
    pub label: TokenLabel,
    pub confidence: f32,
    pub alternatives: Vec<AlternativePrediction>,
    pub source: ClassificationSource,
    pub status: ClassificationStatus,
    pub error: Option<ClassificationError>,
}

pub struct MLClassifier {
    weights: Vec<Vec<f32>>,
    bias: Vec<f32>,
    labels: Vec<TokenLabel>,
}

impl MLClassifier {
    // Initialize model
    pub fn new() -> Self {
        Self {
            weights: vec![vec![0.0; FEATURE_SIZE]; CLASS_COUNT],
            bias: vec![0.0; CLASS_COUNT],
            labels: vec![TokenLabel::Unknown; CLASS_COUNT],
        }
    }

    // Softmax calculation
    fn softmax(logits: &[f32]) -> Vec<f32> {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);

        let exp_values: Vec<f32> = logits.iter().map(|x| (x - max).exp()).collect();

        let sum: f32 = exp_values.iter().sum();

        exp_values.iter().map(|x| x / sum).collect()
    }

    // Predict probabilities
    fn predict_probabilities(&self, features: &[f32]) -> Vec<f32> {
        let mut logits = vec![0.0; CLASS_COUNT];

        for class in 0..CLASS_COUNT {
            let mut score = self.bias[class];

            for feature in 0..FEATURE_SIZE {
                score += self.weights[class][feature] * features[feature];
            }

            logits[class] = score;
        }

        Self::softmax(&logits)
    }

    // Train the model
    pub fn train(&mut self, dataset: &[TrainingExample], epochs: usize, learning_rate: f32) {
        let regularization = 0.0001;

        for epoch in 0..epochs {
            let mut total_loss = 0.0;

            for example in dataset {
                let features = extract_features(&example.token, &example.context);

                let probabilities = self.predict_probabilities(&features);

                let correct_class = example.label.legacy_class_index();
                self.labels[correct_class] = example.label.clone();

                total_loss -= probabilities[correct_class].max(1e-9).ln();

                // Gradient descent
                for class in 0..CLASS_COUNT {
                    let target = if class == correct_class { 1.0 } else { 0.0 };

                    let error = probabilities[class] - target;

                    for feature in 0..FEATURE_SIZE {
                        let gradient = error * features[feature]
                            + regularization * self.weights[class][feature];

                        self.weights[class][feature] -= learning_rate * gradient;
                    }

                    self.bias[class] -= learning_rate * error;
                }
            }

            if (epoch + 1) % 10 == 0 {
                println!(
                    "Epoch {} | Average Loss: {:.4}",
                    epoch + 1,
                    total_loss / dataset.len() as f32
                );
            }
        }
    }

    // Classify one token
    pub fn classify(&self, token: &DerivedToken) -> ClassificationResult {
        let features = extract_features(&token.text, &token.context);
        self.classify_with_features(&token.text, &features)
    }

    pub fn classify_structured_token(&self, token: &Token, context: &str) -> ClassificationResult {
        let features = extract_token_features(token, context);
        self.classify_with_features(&token.original, &features)
    }

    fn classify_with_features(&self, token_text: &str, features: &[f32]) -> ClassificationResult {
        let probabilities = self.predict_probabilities(features);

        let (best_index, confidence) = probabilities
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(index, value)| (index, *value))
            .unwrap();

        let label = if confidence < 0.45 {
            TokenLabel::Unknown
        } else {
            self.labels[best_index].clone()
        };
        let status = if label == TokenLabel::Unknown {
            ClassificationStatus::Unknown
        } else {
            ClassificationStatus::Classified
        };

        ClassificationResult {
            token: token_text.to_string(),
            original: token_text.to_string(),
            position: None,
            start_index: None,
            end_index: None,
            start_char: None,
            end_char: None,
            label,
            confidence,
            alternatives: Vec::new(),
            source: ClassificationSource::LegacyRust,
            status,
            error: None,
        }
    }

    // Classify an array of derived tokens
    pub fn classify_tokens(&self, tokens: &[DerivedToken]) -> Vec<ClassificationResult> {
        tokens.iter().map(|token| self.classify(token)).collect()
    }
}

impl Default for MLClassifier {
    fn default() -> Self {
        Self::new()
    }
}
