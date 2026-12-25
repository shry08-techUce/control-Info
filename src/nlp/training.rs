use crate::nlp::classifier::TrainingExample;
use crate::nlp::classify_label::TokenLabel;

pub fn load_training_data() -> Vec<TrainingExample> {

    vec![
        // Action
        TrainingExample {
            token: "open".into(),
            context: "open chrome browser".into(),
            label: TokenLabel::Action,
        },
        TrainingExample {
            token: "launch".into(),
            context: "launch calculator application".into(),
            label: TokenLabel::Action,
        },

        // Application
        TrainingExample {
            token: "notepad".into(),
            context: "open notepad application".into(),
            label: TokenLabel::Application,
        },
        TrainingExample {
            token: "calculator".into(),
            context: "start calculator application".into(),
            label: TokenLabel::Application,
        },

        // Browser
        TrainingExample {
            token: "chrome".into(),
            context: "launch chrome browser".into(),
            label: TokenLabel::Browser,
        },
        TrainingExample {
            token: "firefox".into(),
            context: "open firefox browser".into(),
            label: TokenLabel::Browser,
        },

        // WebsiteLink
        TrainingExample {
            token: "https://google.com".into(),
            context: "open https://google.com".into(),
            label: TokenLabel::WebsiteLink,
        },
        TrainingExample {
            token: "https://github.com".into(),
            context: "visit https://github.com".into(),
            label: TokenLabel::WebsiteLink,
        },

        // Domain
        TrainingExample {
            token: "youtube.com".into(),
            context: "open youtube.com website".into(),
            label: TokenLabel::Domain,
        },
        TrainingExample {
            token: "github.com".into(),
            context: "visit github.com domain".into(),
            label: TokenLabel::Domain,
        },

        // File
        TrainingExample {
            token: "report.pdf".into(),
            context: "open report.pdf document".into(),
            label: TokenLabel::File,
        },
        TrainingExample {
            token: "notes.txt".into(),
            context: "read notes.txt file".into(),
            label: TokenLabel::File,
        },

        // Folder
        TrainingExample {
            token: "documents".into(),
            context: "open documents folder".into(),
            label: TokenLabel::Folder,
        },
        TrainingExample {
            token: "downloads".into(),
            context: "open downloads folder".into(),
            label: TokenLabel::Folder,
        },

        // FilePath
        TrainingExample {
            token: "D:\\projects\\main.rs".into(),
            context: "open file at D drive projects".into(),
            label: TokenLabel::FilePath,
        },
        TrainingExample {
            token: "/home/user/project".into(),
            context: "access project directory path".into(),
            label: TokenLabel::FilePath,
        },

        // SystemResource
        TrainingExample {
            token: "cpu".into(),
            context: "check cpu usage".into(),
            label: TokenLabel::SystemResource,
        },
        TrainingExample {
            token: "memory".into(),
            context: "monitor system memory".into(),
            label: TokenLabel::SystemResource,
        },

        // Location
        TrainingExample {
            token: "office".into(),
            context: "navigate to office location".into(),
            label: TokenLabel::Location,
        },
        TrainingExample {
            token: "home".into(),
            context: "find my home location".into(),
            label: TokenLabel::Location,
        },

        // DateTime
        TrainingExample {
            token: "2026-12-25".into(),
            context: "schedule task on 2026-12-25".into(),
            label: TokenLabel::DateTime,
        },
        TrainingExample {
            token: "10:30:00".into(),
            context: "execute task at 10:30:00".into(),
            label: TokenLabel::DateTime,
        },

        // Number
        TrainingExample {
            token: "500".into(),
            context: "show 500 files".into(),
            label: TokenLabel::Number,
        },
        TrainingExample {
            token: "100".into(),
            context: "set volume to 100".into(),
            label: TokenLabel::Number,
        },

        // Person
        TrainingExample {
            token: "alice".into(),
            context: "send message to alice".into(),
            label: TokenLabel::Person,
        },
        TrainingExample {
            token: "david".into(),
            context: "contact david".into(),
            label: TokenLabel::Person,
        },

        // Connector
        TrainingExample {
            token: "and".into(),
            context: "open chrome and calculator".into(),
            label: TokenLabel::Connector,
        },
        TrainingExample {
            token: "or".into(),
            context: "open chrome or firefox".into(),
            label: TokenLabel::Connector,
        },

        // ProgrammingLanguage
        TrainingExample {
            token: "rust".into(),
            context: "write code using rust".into(),
            label: TokenLabel::ProgrammingLanguage,
        },
        TrainingExample {
            token: "python".into(),
            context: "execute python script".into(),
            label: TokenLabel::ProgrammingLanguage,
        },

        // Unknown
        TrainingExample {
            token: "xyzabc".into(),
            context: "process xyzabc".into(),
            label: TokenLabel::Unknown,
        },
        TrainingExample {
            token: "qwerty".into(),
            context: "find qwerty".into(),
            label: TokenLabel::Unknown,
        },
    ]
}