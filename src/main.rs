mod nlp;
mod token;

use std::io::{self, Write};

fn main() -> io::Result<()> {
    print!("Please enter some text: ");
    io::stdout().flush()?;

    let mut input = String::new();
    io::stdin().read_line(&mut input)?;

    let mut tokens = token::token(input);
    nlp::label_tokens(&mut tokens);

    println!("Structured tokens: {tokens:#?}");
    Ok(())
}
