mod token;
mod nlp;
mod powershell;
use std::io;
use powershell::command_generator::generate_command;
use powershell::command_validator::validate_command;
use powershell::permission_checker::check_permission;
use powershell::executor::execute_command;
use powershell::intent_mapper::understand_task;
fn process() {
    let _tokens = token::token(print_text());
    nlp::label_tokens(_tokens);
    let task = powershell::models::Task::GetSystemProcesses;
    let script = generate_command(&task);
    println!("\nGenerated command: {}", script);
}
fn print_text() -> String {
    let mut text = String::new();
    println!("Please enter some text: ");
    io::stdin()
        .read_line(&mut text)
        .expect("Failed to read line");

    println!("You entered: {}", text);
    text
}