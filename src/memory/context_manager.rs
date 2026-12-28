use crate::nlp::nlu::{Entity, NLUResult};
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextTurn {
    pub text: String,
    pub entities: Vec<Entity>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversationContext {
    pub turns: Vec<ContextTurn>,
    pub active_entities: Vec<Entity>,
}

pub struct ContextManager {
    context: ConversationContext,
    timeout: Duration,
    last_update: Option<Instant>,
}

impl ContextManager {
    pub fn new(timeout: Duration) -> Self {
        Self {
            context: ConversationContext {
                turns: Vec::new(),
                active_entities: Vec::new(),
            },
            timeout,
            last_update: None,
        }
    }

    pub fn expire_if_needed(&mut self) {
        if self
            .last_update
            .is_some_and(|last| last.elapsed() >= self.timeout)
        {
            self.context.turns.clear();
            self.context.active_entities.clear();
            self.last_update = None;
        }
    }

    pub fn update(&mut self, nlu: &NLUResult) {
        self.expire_if_needed();
        self.context.turns.push(ContextTurn {
            text: nlu.original_text.clone(),
            entities: nlu.entities.clone(),
        });
        self.context.active_entities = nlu
            .entities
            .iter()
            .filter(|entity| {
                !matches!(
                    entity.entity_type,
                    crate::nlp::nlu::EntityType::Unknown | crate::nlp::nlu::EntityType::Connector
                )
            })
            .cloned()
            .collect();
        self.last_update = Some(Instant::now());
        if self.context.turns.len() > 20 {
            self.context.turns.remove(0);
        }
    }

    pub fn resolve_reference(&mut self, reference: &str) -> Option<Entity> {
        self.expire_if_needed();
        let lower = reference.to_lowercase();
        if lower.contains("previous") || lower.contains("folder") {
            return self
                .context
                .active_entities
                .iter()
                .rev()
                .find(|entity| matches!(entity.entity_type, crate::nlp::nlu::EntityType::Folder))
                .cloned();
        }
        if lower.contains("browser") || lower.contains("opened") {
            return self
                .context
                .active_entities
                .iter()
                .rev()
                .find(|entity| {
                    matches!(
                        entity.entity_type,
                        crate::nlp::nlu::EntityType::Application
                            | crate::nlp::nlu::EntityType::Browser
                    )
                })
                .cloned();
        }
        if lower.contains("file") {
            return self
                .context
                .active_entities
                .iter()
                .rev()
                .find(|entity| {
                    matches!(
                        entity.entity_type,
                        crate::nlp::nlu::EntityType::File | crate::nlp::nlu::EntityType::FilePath
                    )
                })
                .cloned();
        }
        self.context.active_entities.iter().rev().next().cloned()
    }

    pub fn snapshot(&mut self) -> ConversationContext {
        self.expire_if_needed();
        self.context.clone()
    }
}
