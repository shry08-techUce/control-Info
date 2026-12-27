use std::fs::OpenOptions;
use std::path::Path;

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

#[derive(serde::Deserialize)]
struct RegistryRow {
    label_id: String,
    label_name: String,
    description: String,
    status: String,
}

fn valid_label_name(name: &str) -> bool {
    let mut characters = name.chars();
    characters
        .next()
        .is_some_and(|first| first.is_ascii_uppercase())
        && name.len() <= 64
        && characters.all(|character| character.is_ascii_alphanumeric())
}

impl LabelManager {
    pub fn new() -> Self {
        Self { labels: Vec::new() }
    }

    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let mut reader = csv::Reader::from_path(path).map_err(|error| {
            format!("Unable to read label registry {}: {error}", path.display())
        })?;
        let mut manager = Self::new();
        for (index, row) in reader.deserialize::<RegistryRow>().enumerate() {
            let row = row.map_err(|error| {
                format!(
                    "Invalid label registry row {} in {}: {error}",
                    index + 2,
                    path.display()
                )
            })?;
            let id = row.label_id.parse::<u32>().map_err(|error| {
                format!(
                    "Invalid label id on row {} in {}: {error}",
                    index + 2,
                    path.display()
                )
            })?;
            manager.labels.push(Label {
                id,
                name: row.label_name,
                description: row.description,
                status: row.status,
            });
        }
        Ok(manager)
    }

    pub fn is_active_label(&self, name: &str) -> bool {
        self.labels
            .iter()
            .any(|label| label.name == name && label.status.eq_ignore_ascii_case("active"))
    }

    pub fn add_label(&mut self, name: &str, description: &str) -> Result<(), String> {
        let name = name.trim();

        if !valid_label_name(name) {
            return Err(
                "Label name must be a PascalCase identifier of at most 64 ASCII letters or digits."
                    .to_string(),
            );
        }
        if description.trim().len() < 8 || description.len() > 1000 {
            return Err(
                "Label description must contain between 8 and 1000 characters.".to_string(),
            );
        }

        if self
            .labels
            .iter()
            .any(|label| label.name.eq_ignore_ascii_case(name))
        {
            return Err("Label already exists".to_string());
        }

        let id = self.labels.iter().map(|label| label.id).max().unwrap_or(0) + 1;

        let label = Label {
            id,
            name: name.to_string(),
            description: description.to_string(),
            status: "active".to_string(),
        };

        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("dataset")
            .join("labels.csv");
        let is_new_file = match std::fs::metadata(&path) {
            Ok(metadata) => metadata.len() == 0,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => true,
            Err(error) => {
                return Err(format!(
                    "Unable to inspect label registry {}: {error}",
                    path.display()
                ));
            }
        };
        let file = OpenOptions::new()
            .append(true)
            .create(true)
            .open(&path)
            .map_err(|error| format!("Unable to open {}: {error}", path.display()))?;
        let mut writer = csv::WriterBuilder::new()
            .has_headers(false)
            .from_writer(file);
        if is_new_file {
            writer
                .write_record(["label_id", "label_name", "description", "status"])
                .map_err(|error| error.to_string())?;
        }
        writer
            .write_record([
                id.to_string(),
                name.to_string(),
                description.to_string(),
                "active".into(),
            ])
            .map_err(|error| error.to_string())?;
        writer.flush().map_err(|error| error.to_string())?;

        self.labels.push(label);

        Ok(())
    }
}

impl Default for LabelManager {
    fn default() -> Self {
        Self::new()
    }
}
