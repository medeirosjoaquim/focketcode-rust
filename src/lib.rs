//! focketcode-rs — a minimal agentic coding harness (Rust port of the
//! TypeScript `focketcode`) built on the `focket-rs` node-graph engine.
//!
//! The agent loop is a two-node cycle (`Decide` ⇄ `RunTools`) expressed as a
//! focket-rs `Flow`; parallel sub-agent swarms run on a focket-rs `ForkJoin`.
//!
//! Library entry point: [`harness::Harness`] (drive one user turn at a time).
//! CLI entry point: [`cli::run`].

pub mod cli;
pub mod config;
pub mod flow;
pub mod harness;
pub mod llm;
pub mod menu_history;
pub mod model_listing;
pub mod picker;
pub mod providers;
pub mod render;
pub mod request_prep;
pub mod sessions;
pub mod skills;
pub mod statusline;
pub mod tasks;
pub mod tools;
pub mod types;
pub mod version;

pub use harness::Harness;
