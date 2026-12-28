use contrl::process::process_input_with_context;
use contrl::nlp::nlu::NLUContext;
use std::io::{self, Write};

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
        context.previous_text = Some(result.nlu.original_text.clone());
        context.resolved_entities = result.nlu.entities.clone();
    }
    Ok(())
}
