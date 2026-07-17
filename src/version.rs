//! Single source of truth for the focketcode version (the crate version, kept
//! in parity with the TypeScript focketcode package).

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
