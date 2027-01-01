use contrl::ai::OllamaClient;
use contrl::nlp::nlu::NLUContext;
use contrl::process::process_input_with_context;
use contrl::task::Orchestrator;
use std::io::{self, Write};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|arg| arg == "--gui") {
        return contrl::gui::run();
    }
    if std::env::var("OG_OLLAMA_ENABLED")
        .is_ok_and(|value| matches!(value.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
    {
        match OllamaClient::from_environment() {
            Ok(client) => match client.check_available().and_then(|_| client.check_model()) {
                Ok(_) => println!(
                    "OG: Local Ollama model '{}' is available.",
                    client.config.model
                ),
                Err(error) => {
                    println!("OG: Ollama unavailable; Rust/Python fallback enabled ({error}).")
                }
            },
            Err(error) => println!("OG: Ollama configuration error; fallback enabled ({error})."),
        }
    }
    let mut context = NLUContext::default();
    loop {
        print!("OG> ");
        io::stdout().flush()?;

        let mut input = String::new();
        if io::stdin().read_line(&mut input)? == 0 {
            break;
        }
        if input.trim().eq_ignore_ascii_case("exit") {
            break;
        }

        let result = process_input_with_context(&input, &context)?;
        if let Some(error) = result.ml_error {
            eprintln!("ML prediction issue [{}]: {}", error.code, error.message);
        }
        println!("OG: {}", result.response.message);
        if let Some(plan) = &result.plan {
            let approved = if plan.requires_approval {
                print!("Approve this potentially sensitive operation? [y/N]: ");
                io::stdout().flush()?;
                let mut answer = String::new();
                io::stdin().read_line(&mut answer)?;
                matches!(answer.trim().to_lowercase().as_str(), "y" | "yes")
            } else {
                false
            };
            if plan.requires_approval && !approved {
                println!("Operation cancelled. No commands were executed.");
            } else {
                let audit_path = PathBuf::from("reports").join("task_audit.jsonl");
                let mut orchestrator = Orchestrator::new(audit_path);
                let execution = orchestrator.execute_plan(plan.clone(), approved);
                println!("{}", serde_json::to_string_pretty(&execution)?);
            }
        }
        context.previous_text = Some(result.nlu.original_text.clone());
        context.resolved_entities = result.nlu.entities.clone();
    }
    Ok(())
}
