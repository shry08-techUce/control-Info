use contrl::process::process_input;
use std::io::{self, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    print!("Please enter some text: ");
    io::stdout().flush()?;

    let mut input = String::new();
    io::stdin().read_line(&mut input)?;
    let result = process_input(&input)?;
    if let Some(error) = result.ml_error {
        eprintln!("ML prediction issue [{}]: {}", error.code, error.message);
    }
    Ok(())
}
