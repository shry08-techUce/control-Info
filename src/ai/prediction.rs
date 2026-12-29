use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnifiedOperation {
    pub intent: String,
    pub entities: BTreeMap<String, String>,
    pub confidence: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnifiedPrediction {
    pub operations: Vec<UnifiedOperation>,
    pub requires_clarification: bool,
    pub unsupported: bool,
    pub ambiguity: Option<String>,
}
