use super::ollama_client::OllamaClient;
use super::prediction::{UnifiedOperation, UnifiedPrediction};
use super::response_parser;
use crate::nlp::nlu::NLUResult;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiPredictionSource {
    Ollama,
    RustFallback,
    PythonTokens,
    Reconciled,
}

#[derive(Debug, Clone)]
pub struct AiRouter {
    ollama: Option<OllamaClient>,
}

impl Default for AiRouter {
    fn default() -> Self {
        let ollama = OllamaClient::from_environment().ok().filter(|_| {
            std::env::var("OG_OLLAMA_ENABLED").is_ok_and(|value| {
                matches!(value.to_ascii_lowercase().as_str(), "1" | "true" | "yes")
            })
        });
        Self { ollama }
    }
}

impl AiRouter {
    pub fn interpret(&self, text: &str, rust_nlu: &NLUResult) -> UnifiedPrediction {
        if let Some(client) = &self.ollama
            && client.check_available().is_ok()
            && client.check_model().is_ok()
            && let Ok(raw) = client.interpret(text)
        {
            match response_parser::parse_command_response(&raw) {
                Ok(operations) if !operations.is_empty() => {
                    let reconciled = reconcile(rust_nlu, operations);
                    return UnifiedPrediction {
                        operations: reconciled,
                        requires_clarification: false,
                        unsupported: false,
                        ambiguity: None,
                    };
                }
                Ok(_) => {}
                Err(error) => return fallback(rust_nlu, error),
            }
        }
        fallback(rust_nlu, "ollama_unavailable".into())
    }
}

fn reconcile(rust_nlu: &NLUResult, ollama: Vec<UnifiedOperation>) -> Vec<UnifiedOperation> {
    if rust_nlu.intents.is_empty() {
        return ollama;
    }
    let rust_intents: Vec<String> = rust_nlu
        .intents
        .iter()
        .map(|intent| intent.action.as_str().to_string())
        .collect();
    ollama
        .into_iter()
        .filter(|operation| rust_intents.contains(&operation.intent))
        .collect()
}

fn fallback(rust_nlu: &NLUResult, reason: String) -> UnifiedPrediction {
    let operations = rust_nlu
        .intents
        .iter()
        .filter(|intent| intent.status == crate::nlp::nlu::IntentStatus::Identified)
        .map(|intent| UnifiedOperation {
            intent: intent.action.as_str().to_string(),
            entities: intent
                .arguments
                .iter()
                .filter_map(|argument| {
                    argument
                        .value
                        .clone()
                        .map(|value| (argument.name.clone(), value))
                })
                .collect(),
            confidence: intent.confidence,
        })
        .collect::<Vec<_>>();
    let unsupported = operations.is_empty();
    let ambiguity = if unsupported { Some(reason) } else { None };
    UnifiedPrediction {
        operations,
        requires_clarification: rust_nlu.clarification_required,
        unsupported,
        ambiguity,
    }
}
