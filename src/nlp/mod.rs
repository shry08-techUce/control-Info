pub mod classifier;
mod classify_label;
pub mod features;
pub mod label_manager;
pub mod model_loader;
pub mod nlu;
pub mod training;
pub use self::classifier::{
    AlternativePrediction, ClassificationError, ClassificationResult, ClassificationSource,
    ClassificationStatus,
};
pub use self::classify_label::TokenLabel;
pub use self::model_loader::{
    FeedbackSubmissionResponse, PredictionFeedback, PredictionMetrics, PredictionRequest,
    PredictionResponse, PythonPredictionError, PythonPredictor, PythonPredictorConfig,
    PythonTokenInfo, PythonTokenPrediction, PythonTokenRequest, ResponseError, ResponseStatus,
    TokenResponseStatus,
};

use self::classify_label::classify_token;
use self::model_loader::{predict_structured_tokens, submit_prediction_feedback};
use crate::token::Token;

#[derive(Debug, Clone)]
pub struct ClassificationBatch {
    pub results: Vec<ClassificationResult>,
    pub ml_error: Option<PythonPredictionError>,
}

pub fn label_tokens(tokens: &mut [Token]) {
    for token in tokens {
        token.label = classify_token(&token.normalized);
    }
}

pub fn classify_tokens_with_ml(tokens: &mut [Token], text: &str) -> ClassificationBatch {
    match predict_structured_tokens(tokens, text) {
        Ok(response) => classify_response(tokens, response),
        Err(error) => fallback_batch(tokens, error),
    }
}

pub fn classify_tokens_with_predictor(
    tokens: &mut [Token],
    text: &str,
    predictor: &PythonPredictor,
) -> ClassificationBatch {
    match predictor.predict_tokens(tokens, text) {
        Ok(response) => classify_response(tokens, response),
        Err(error) => fallback_batch(tokens, error),
    }
}

pub fn submit_feedback(
    feedback: PredictionFeedback,
) -> Result<FeedbackSubmissionResponse, PythonPredictionError> {
    submit_prediction_feedback(feedback)
}

fn fallback_batch(tokens: &mut [Token], error: PythonPredictionError) -> ClassificationBatch {
    let results = tokens
        .iter_mut()
        .map(|token| fallback_result(token, Some(&error)))
        .collect();
    ClassificationBatch {
        results,
        ml_error: Some(error),
    }
}

fn classify_response(tokens: &mut [Token], response: PredictionResponse) -> ClassificationBatch {
    let mut results = Vec::with_capacity(tokens.len());
    let mut ml_error = response.errors.first().map(|error| PythonPredictionError {
        code: error.code.clone(),
        message: error.message.clone(),
        diagnostics: None,
    });

    for (token, prediction) in tokens.iter_mut().zip(response.predictions) {
        let prediction_error = prediction
            .error
            .as_ref()
            .map(|error| PythonPredictionError {
                code: error.code.clone(),
                message: error.message.clone(),
                diagnostics: None,
            });
        match (prediction.status, prediction.label, prediction.confidence) {
            (Some(TokenResponseStatus::Success), Some(label), Some(confidence))
                if label == TokenLabel::Unknown =>
            {
                let rule_label = classify_token(&token.normalized);
                if rule_label != TokenLabel::Unknown {
                    results.push(fallback_result_with_alternatives(
                        token,
                        rule_label,
                        prediction.alternatives,
                        None,
                    ));
                } else {
                    apply_prediction(token, label, confidence);
                    results.push(result_for_token(
                        token,
                        prediction.alternatives,
                        ClassificationSource::PythonMl,
                        ClassificationStatus::Unknown,
                        None,
                    ));
                }
            }
            (Some(TokenResponseStatus::Success), Some(label), Some(confidence)) => {
                let status = if label == TokenLabel::Unknown {
                    ClassificationStatus::Unknown
                } else {
                    ClassificationStatus::Classified
                };
                apply_prediction(token, label, confidence);
                results.push(result_for_token(
                    token,
                    prediction.alternatives,
                    ClassificationSource::PythonMl,
                    status,
                    None,
                ));
            }
            (Some(TokenResponseStatus::Error), _, _) => {
                let error = prediction_error.as_ref();
                if ml_error.is_none() {
                    ml_error = prediction_error.clone();
                }
                results.push(fallback_result_with_alternatives(
                    token,
                    classify_token(&token.normalized),
                    prediction.alternatives,
                    error,
                ));
            }
            _ => {
                let error = PythonPredictionError {
                    code: "invalid_prediction".into(),
                    message: "Python prediction omitted required classification fields.".into(),
                    diagnostics: None,
                };
                if ml_error.is_none() {
                    ml_error = Some(error.clone());
                }
                results.push(fallback_result(token, Some(&error)));
            }
        }
    }

    ClassificationBatch { results, ml_error }
}

fn apply_prediction(token: &mut Token, label: TokenLabel, confidence: f32) {
    token.label = label;
    token.confidence = confidence;
}

fn fallback_result(
    token: &mut Token,
    error: Option<&PythonPredictionError>,
) -> ClassificationResult {
    let label = classify_token(&token.normalized);
    fallback_result_with_alternatives(token, label, Vec::new(), error)
}

fn fallback_result_with_alternatives(
    token: &mut Token,
    label: TokenLabel,
    alternatives: Vec<AlternativePrediction>,
    error: Option<&PythonPredictionError>,
) -> ClassificationResult {
    token.label = label.clone();
    token.confidence = 0.0;
    result_for_token(
        token,
        alternatives,
        ClassificationSource::RuleBasedFallback,
        ClassificationStatus::Fallback,
        error.map(|error| ClassificationError {
            code: error.code.clone(),
            message: error.message.clone(),
        }),
    )
}

fn result_for_token(
    token: &Token,
    alternatives: Vec<AlternativePrediction>,
    source: ClassificationSource,
    status: ClassificationStatus,
    error: Option<ClassificationError>,
) -> ClassificationResult {
    ClassificationResult {
        token: token.original.clone(),
        original: token.original.clone(),
        position: Some(token.position),
        start_index: Some(token.start_index),
        end_index: Some(token.end_index),
        start_char: Some(token.start_char),
        end_char: Some(token.end_char),
        label: token.label.clone(),
        confidence: token.confidence,
        alternatives,
        source,
        status,
        error,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nlp::model_loader::{
        PredictionResponse, PythonTokenPrediction, ResponseStatus, TokenResponseStatus,
    };
    use crate::token::tokenize_text;
    use std::path::PathBuf;
    use std::time::Duration;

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

    #[test]
    fn keeps_model_unknown_and_marks_rule_based_fallbacks() {
        let mut tokens = tokenize_text("Open mystery");
        let response = PredictionResponse {
            request_id: Some("rust-test-1".into()),
            model_version: Some(1),
            status: ResponseStatus::Success,
            predictions: tokens
                .iter()
                .map(|token| PythonTokenPrediction {
                    token: Some(token.original.clone()),
                    text: Some(token.original.clone()),
                    original: Some(token.original.clone()),
                    position: Some(token.position),
                    label: Some(TokenLabel::Unknown),
                    suggested_label: Some(TokenLabel::Action),
                    confidence: Some(0.4),
                    alternatives: vec![AlternativePrediction {
                        label: TokenLabel::Action,
                        confidence: 0.4,
                    }],
                    status: Some(TokenResponseStatus::Success),
                    error: None,
                    token_info: Some(crate::nlp::PythonTokenInfo {
                        text: token.original.clone(),
                        original: token.original.clone(),
                        position: token.position,
                        token_type: format!("{:?}", token.token_type),
                        start_index: token.start_index,
                        end_index: token.end_index,
                        start_char: token.start_char,
                        end_char: token.end_char,
                    }),
                })
                .collect(),
            results: Vec::new(),
            confidence_threshold: None,
            errors: Vec::new(),
            error: None,
        };

        let batch = classify_response(&mut tokens, response);

        assert_eq!(tokens[0].label, TokenLabel::Action);
        assert_eq!(tokens[0].confidence, 0.0);
        assert_eq!(
            batch.results[0].source,
            ClassificationSource::RuleBasedFallback
        );
        assert_eq!(batch.results[0].status, ClassificationStatus::Fallback);
        assert_eq!(batch.results[0].position, Some(tokens[0].position));
        assert_eq!(batch.results[0].start_index, Some(tokens[0].start_index));
        assert_eq!(batch.results[1].label, TokenLabel::Unknown);
        assert_eq!(batch.results[1].confidence, 0.4);
        assert_eq!(batch.results[1].source, ClassificationSource::PythonMl);
        assert_eq!(batch.results[1].status, ClassificationStatus::Unknown);
        assert!(batch.ml_error.is_none());
    }

    #[test]
    fn python_start_failure_returns_structured_error_and_rule_fallback() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let config = PythonPredictorConfig {
            python_executable: root.join("missing-python.exe").into_os_string(),
            script_path: root.join("scripts").join("predict_model.py"),
            working_directory: root,
            model_choice: "approved".into(),
            timeout: Duration::from_secs(1),
            expected_model_version: Some(1),
        };
        let predictor = PythonPredictor::new(config);
        let mut tokens = tokenize_text("Open unknownthing");

        let batch = classify_tokens_with_predictor(&mut tokens, "Open unknownthing", &predictor);

        assert_eq!(
            batch.ml_error.as_ref().map(|error| error.code.as_str()),
            Some("python_start_failed")
        );
        assert_eq!(batch.results[0].label, TokenLabel::Action);
        assert_eq!(
            batch.results[0].source,
            ClassificationSource::RuleBasedFallback
        );
        assert_eq!(batch.results[0].status, ClassificationStatus::Fallback);
        assert_eq!(
            batch.results[0].error.as_ref().unwrap().code,
            "python_start_failed"
        );
        assert_eq!(batch.results[1].label, TokenLabel::Unknown);
    }
}
