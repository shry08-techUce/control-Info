pub fn token(text: String) -> Vec<String> {
    let tokens: Vec<String> = text
        .to_lowercase()
        .trim()
        .split_whitespace()
        .map(str::to_string)
        .collect();

    println!("Tokens: {:?}", tokens);
    tokens
}