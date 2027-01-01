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
        if let Some(client) = &self.ollama {
            if let Err(error) = client.check_available() {
                return fallback(rust_nlu, format!("ollama_health_check_failed: {error}"));
            }
            if let Err(error) = client.check_model() {
                return fallback(rust_nlu, format!("ollama_model_check_failed: {error}"));
            }
            let raw = match client.interpret(text) {
                Ok(raw) => raw,
                Err(error) => {
                    return fallback(rust_nlu, format!("ollama_inference_failed: {error}"));
                }
            };
            match response_parser::parse_command_response(&raw) {
                Ok(operations) if !operations.is_empty() => {
                    let reconciled = reconcile(rust_nlu, operations);
                    if reconciled.is_empty() {
                        return fallback(rust_nlu, "ollama_rust_intent_disagreement".into());
                    }
                    return UnifiedPrediction {
                        operations: reconciled,
                        requires_clarification: false,
                        unsupported: false,
                        ambiguity: None,
                    };
                }
                Ok(_) => {
                    return UnifiedPrediction {
                        operations: Vec::new(),
                        requires_clarification: true,
                        unsupported: false,
                        ambiguity: Some("Ollama requested clarification.".into()),
                    };
                }
                Err(error) => {
                    return fallback(rust_nlu, format!("ollama_response_parse_failed: {error}"));
                }
            }
        }
        fallback(rust_nlu, "ollama_disabled_or_misconfigured".into())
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
