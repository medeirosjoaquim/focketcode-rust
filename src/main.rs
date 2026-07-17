//! focketcode-rs — CLI binary. All logic lives in the library (`cli` module).

#[tokio::main]
async fn main() {
    std::process::exit(focketcode_rs::cli::run().await);
}
