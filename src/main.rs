use contrl::nlp::nlu::NLUContext;
use contrl::process::process_input_with_context;
use contrl::task::Orchestrator;
use std::io::{self, Write};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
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
        println!("{}", serde_json::to_string_pretty(&result.response)?);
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
