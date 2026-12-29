use crate::ai::{AiRouter, UnifiedPrediction};
use crate::nlp;
use crate::task::{ExecutionPlan, PlanError, create_plan};
use crate::token::{Token, tokenize_text};
use std::io::{self, Write};

#[derive(Debug, Clone, PartialEq)]
pub struct ProcessingResult {
    pub tokens: Vec<Token>,
    pub classifications: Vec<nlp::ClassificationResult>,
    pub ml_error: Option<nlp::PythonPredictionError>,
    pub nlu: nlp::nlu::NLUResult,
    pub ai_prediction: UnifiedPrediction,
    pub plan: Option<ExecutionPlan>,
    pub plan_error: Option<PlanError>,
    pub response: crate::core::UserResponse,
}

pub fn process_input(input: &str) -> io::Result<ProcessingResult> {
    process_input_with_context(input, &nlp::nlu::NLUContext::default())
}

pub fn process_input_with_context(
    input: &str,
    nlu_context: &nlp::nlu::NLUContext,
) -> io::Result<ProcessingResult> {
    let mut tokens = tokenize_text(input);
    let classification_batch = nlp::classify_tokens_with_ml(&mut tokens, input);
    if std::env::var("OG_VERBOSE")
        .is_ok_and(|value| matches!(value.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
    {
        writeln!(io::stdout().lock(), "Processed tokens: {tokens:#?}")?;
        writeln!(
            io::stdout().lock(),
            "Classification results: {:#?}",
            classification_batch.results
        )?;
    }
    let nlu = nlp::nlu::process_nlu(input, tokens.clone(), nlu_context);
    let ai_prediction = AiRouter::default().interpret(input, &nlu);
    if std::env::var("OG_VERBOSE")
        .is_ok_and(|value| matches!(value.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
    {
        writeln!(
            io::stdout().lock(),
            "NLU result: {}",
            serde_json::to_string_pretty(&nlu).unwrap_or_else(|_| "{}".to_string())
        )?;
        writeln!(
            io::stdout().lock(),
            "Unified AI prediction: {}",
            serde_json::to_string_pretty(&ai_prediction).unwrap_or_else(|_| "{}".to_string())
        )?;
    }
    let (plan, plan_error) = match create_plan(input, &nlu.intents) {
        Ok(plan) => (Some(plan), None),
        Err(error) => (None, Some(error)),
    };
    if let Some(error) = &plan_error {
        writeln!(
            io::stdout().lock(),
            "Task plan issue [{}]: {}",
            error.code,
            error.message
        )?;
    }
    let partial = ProcessingResult {
        tokens,
        classifications: classification_batch.results,
        ml_error: classification_batch.ml_error,
        nlu,
        ai_prediction,
        plan,
        plan_error,
        response: crate::core::UserResponse {
            status: crate::core::ResponseStatus::TaskFailed,
            message: "Not initialized".into(),
            plan_id: None,
            task_count: 0,
        },
    };
    let response = crate::core::ResponseEngine::from_result(&partial);
    Ok(ProcessingResult {
        response,
        ..partial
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

    #[test]
    fn natepad_flow_creates_normalized_notepad_launch_plan() {
        let result =
            process_input("open natepad").expect("writing processed tokens should succeed");
        assert_eq!(
            result.nlu.intents[0].action,
            crate::nlp::nlu::IntentAction::LaunchApplication
        );
        assert_eq!(
            result.nlu.intents[0].arguments[0].value.as_deref(),
            Some("notepad")
        );
        let plan = result.plan.expect("launch plan should be created");
        assert_eq!(
            plan.tasks[0].target,
            crate::task::TaskTarget::Application("notepad".into())
        );
        assert!(!plan.requires_approval);
    }
}
