$ErrorActionPreference = "Stop"

Write-Host "OG Windows setup"
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "Rust/Cargo is required. Install Rust from https://rustup.rs/"
}
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Warning "Python was not found. OG can run with Rust rule fallback, but ML prediction will be unavailable."
}

rustup default stable
cargo build --release
New-Item -ItemType Directory -Force -Path "reports" | Out-Null
New-Item -ItemType Directory -Force -Path "dataset\versions" | Out-Null
New-Item -ItemType Directory -Force -Path "models\versions" | Out-Null

Write-Host "Setup complete. Start OG with: cargo run --release"
