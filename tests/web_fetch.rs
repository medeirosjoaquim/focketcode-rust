//! `web_fetch` tests: HTML→markdown conversion (pure, offline) and the full
//! fetch pipeline against a one-shot local HTTP server (mirrors tests/wire.rs).

use focketcode_rs::tools::default_tools;
use focketcode_rs::types::{ToolContext, ToolDef};
use focketcode_rs::web::html_to_markdown;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/* ------------------------- pure conversion ------------------------------ */

const ARTICLE_HTML: &str = r#"<!DOCTYPE html>
<html><head><title>Tokio tutorial</title>
<style>body { color: red; }</style>
<script>track();</script></head>
<body>
<nav><a href="/">Home</a> | <a href="/docs">Docs</a> | <a href="/blog">Blog</a></nav>
<article>
<h1>Getting started with Tokio</h1>
<p>Tokio is an asynchronous runtime for Rust. It provides the building blocks
needed for writing network applications.</p>
<h2>Spawning tasks</h2>
<p>Use <code>tokio::spawn</code> to run a task concurrently.</p>
<ul><li>non-blocking</li><li>cheap to create</li></ul>
</article>
<footer>© 2026 Example Corp — cookies — privacy — terms</footer>
<script>moreTracking();</script>
</body></html>"#;

#[test]
fn readability_strips_boilerplate_and_keeps_the_article() {
    let md = html_to_markdown(ARTICLE_HTML, "https://example.com/tokio");
    // Note: the article <h1> duplicates the page <title>, so Readability
    // drops it (standard behavior) — the body is what matters.
    assert!(md.contains("asynchronous runtime for Rust"), "got:\n{md}");
    assert!(md.contains("tokio::spawn"), "got:\n{md}");
    for junk in ["track()", "moreTracking()", "color: red", "Example Corp"] {
        assert!(!md.contains(junk), "junk {junk:?} survived:\n{md}");
    }
}

#[test]
fn markdown_keeps_structure() {
    let md = html_to_markdown(ARTICLE_HTML, "https://example.com/tokio");
    assert!(md.contains("Spawning tasks"), "heading lost:\n{md}");
    assert!(md.contains("* non-blocking"), "list markers lost:\n{md}");
}

#[test]
fn whole_document_fallback_for_non_article_pages() {
    let html = "<html><body><p>plain page without article structure</p></body></html>";
    let md = html_to_markdown(html, "https://example.com/");
    assert!(md.contains("plain page without article structure"), "got:\n{md}");
}

#[test]
fn whitespace_is_collapsed() {
    let html = "<html><body><article><p>one</p>\n\n\n\n\n<p>two</p></article></body></html>";
    let md = html_to_markdown(html, "https://example.com/");
    assert!(!md.contains("\n\n\n"), "blank runs survived: {md:?}");
}

/* --------------------------- live fetch path ---------------------------- */

/// Serve exactly one HTTP response; returns the base URL.
async fn serve_once(status: &str, content_type: &str, body: String) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let status = status.to_string();
    let content_type = content_type.to_string();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 4096];
        let _ = socket.read(&mut buf).await; // drain the request; contents ignored
        let resp = format!(
            "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len(),
        );
        let _ = socket.write_all(resp.as_bytes()).await;
    });
    format!("http://127.0.0.1:{port}")
}

fn web_fetch() -> ToolDef {
    default_tools()
        .into_iter()
        .find(|t| t.name == "web_fetch")
        .expect("web_fetch registered")
}

async fn run_fetch(url: &str) -> Result<String, String> {
    let tool = web_fetch();
    (tool.run)(json!({"url": url}), ToolContext::default()).await
}

#[tokio::test]
async fn fetches_html_and_returns_markdown() {
    let base = serve_once("200 OK", "text/html; charset=utf-8", ARTICLE_HTML.to_string()).await;
    let out = run_fetch(&format!("{base}/tokio")).await.unwrap();
    assert!(out.contains("asynchronous runtime for Rust"), "got:\n{out}");
    assert!(!out.contains("track()"), "got:\n{out}");
}

#[tokio::test]
async fn plain_text_passes_through_raw() {
    let base = serve_once("200 OK", "text/plain", "hello raw text".to_string()).await;
    let out = run_fetch(&format!("{base}/a.txt")).await.unwrap();
    assert_eq!(out, "hello raw text");
}

#[tokio::test]
async fn http_error_is_a_tool_error() {
    let base = serve_once("404 Not Found", "text/html", "<h1>nope</h1>".to_string()).await;
    let err = run_fetch(&format!("{base}/missing")).await.unwrap_err();
    assert!(err.contains("HTTP 404"), "got: {err}");
}

#[tokio::test]
async fn non_http_urls_are_rejected() {
    let err = run_fetch("file:///etc/passwd").await.unwrap_err();
    assert!(err.contains("only http(s)"), "got: {err}");
}

#[tokio::test]
async fn unsupported_content_type_is_rejected() {
    let base = serve_once("200 OK", "application/octet-stream", "\u{1}\u{2}\u{3}".to_string()).await;
    let err = run_fetch(&format!("{base}/blob")).await.unwrap_err();
    assert!(err.contains("unsupported content type"), "got: {err}");
}

#[tokio::test]
async fn missing_url_argument_is_rejected() {
    let tool = web_fetch();
    let err = (tool.run)(json!({}), ToolContext::default())
        .await
        .unwrap_err();
    assert!(err.contains("url"), "got: {err}");
}
