pub mod app;
pub mod bridge;
pub mod state;

slint::include_modules!();

pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    app::run_native_window()
}
