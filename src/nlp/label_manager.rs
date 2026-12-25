use std::fs::OpenOptions;
use std::io::Write;

#[derive(Debug, Clone)]
pub struct Label {
    pub id: u32,
    pub name: String,
    pub description: String,
    pub status: String,
}

pub struct LabelManager {
    pub labels: Vec<Label>,
}

impl LabelManager {
    pub fn new() -> Self {
        Self {
            labels: Vec::new(),
        }
    }

    pub fn add_label(
        &mut self,
        name: &str,
        description: &str,
    ) -> Result<(), String> {
        let name = name.trim();

        if name.is_empty() {
            return Err("Label name cannot be empty".to_string());
        }

        if self.labels.iter().any(|label| {
            label.name.eq_ignore_ascii_case(name)
        }) {
            return Err("Label already exists".to_string());
        }

        let id = self.labels
            .iter()
            .map(|label| label.id)
            .max()
            .unwrap_or(0) + 1;

        let label = Label {
            id,
            name: name.to_string(),
            description: description.to_string(),
            status: "active".to_string(),
        };

        let mut file = OpenOptions::new()
            .append(true)
            .create(true)
            .open("dataset/labels.csv")
            .map_err(|e| e.to_string())?;

        writeln!(
            file,
            "{},{},{},{}",
            id, name, description, "active"
        )
        .map_err(|e| e.to_string())?;

        self.labels.push(label);

        Ok(())
    }
}