//! `web_fetch` plumbing: fetch a URL and return its main content as markdown.
//!
//! Token-conscious pipeline:
//!   1. **Fetch** — http/https only, 20s timeout, redirect-following, and the
//!      download is cut at [`MAX_DOWNLOAD_BYTES`] so a multi-MB page never
//!      lands in memory (let alone in context).
//!   2. **Extract** — the `readability` crate (a Mozilla Readability port)
//!      isolates the article body, dropping nav/sidebars/ads/footers/scripts —
//!      the boilerplate that is most of the bytes on real pages.
//!   3. **Convert** — `html2md` turns that into compact markdown (headings,
//!      links, lists survive; markup noise dies), whitespace is collapsed, and
//!      the result is capped like every other tool output.
//!
//! Non-HTML payloads (plain text, JSON, XML, markdown) pass through raw.

use futures_util::StreamExt;

/// Hard ceiling on the downloaded payload (pre-conversion).
pub const MAX_DOWNLOAD_BYTES: usize = 3 * 1024 * 1024;
/// Cap on the returned markdown (mirrors `tools::MAX_READ_BYTES`).
pub const MAX_MARKDOWN_CHARS: usize = 50_000;
/// Below this many extracted chars the readability result is assumed to be a
/// miss (login walls, JS apps) and we fall back to converting the whole page.
const MIN_EXTRACTED_CHARS: usize = 200;

const USER_AGENT: &str = "Mozilla/5.0 (compatible; focketcode/1.0; +https://github.com/medeirosjoaquim/focketcode-rust)";

/// Fetch `url` and return markdown (or raw text for non-HTML payloads),
/// capped to [`MAX_MARKDOWN_CHARS`]. Errors are tool-result strings.
pub async fn fetch_and_convert(url: &str) -> Result<String, String> {
    let url = url.trim();
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err(format!(
            "only http(s) URLs can be fetched, got: {url:?}"
        ));
    }

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(20))
        .user_agent(USER_AGENT)
        .build()
        .map_err(|e| e.to_string())?;
    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("fetch failed: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(format!("fetch failed: HTTP {status} for {url}"));
    }
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let final_url = resp.url().to_string();

    // Stream the body, stopping at the ceiling — a huge page must never reach
    // the transcript.
    let mut bytes: Vec<u8> = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| format!("fetch failed mid-body: {e}"))?;
        let remaining = MAX_DOWNLOAD_BYTES.saturating_sub(bytes.len());
        if remaining == 0 {
            break;
        }
        bytes.extend_from_slice(&chunk[..chunk.len().min(remaining)]);
    }
    let body = String::from_utf8_lossy(&bytes).into_owned();

    let is_html = content_type.contains("html");
    let is_textual = content_type.starts_with("text/")
        || content_type.contains("json")
        || content_type.contains("xml")
        || content_type.is_empty();
    if !is_html && !is_textual {
        return Err(format!(
            "unsupported content type {content_type:?} at {final_url} (only HTML and text are fetchable)"
        ));
    }
    if !is_html {
        return Ok(crate::tools::cap(&body, MAX_MARKDOWN_CHARS));
    }

    let markdown = html_to_markdown(&body, &final_url);
    if markdown.trim().is_empty() {
        return Err(format!(
            "no readable content extracted from {final_url} (the page may require JavaScript or block automated fetches)"
        ));
    }
    Ok(crate::tools::cap(&markdown, MAX_MARKDOWN_CHARS))
}

/// HTML → compact markdown: readability extraction with a whole-document
/// fallback, then whitespace normalization. Pure and offline.
pub fn html_to_markdown(html: &str, url: &str) -> String {
    let cleaned = strip_script_style(html);
    let mut markdown = extract_main(&cleaned, url).unwrap_or_default();
    if markdown.trim().chars().count() < MIN_EXTRACTED_CHARS {
        markdown = html2md::parse_html(&cleaned);
    }
    normalize(&markdown)
}

/// Remove <script>/<style>/<noscript> blocks — html2md would otherwise emit
/// their text content (inline JS/CSS is pure token waste). Applied to both
/// the readability input and the whole-document fallback.
fn strip_script_style(html: &str) -> String {
    let re = regex::Regex::new(
        r"(?si)<script[^>]*>.*?</script>|<style[^>]*>.*?</style>|<noscript[^>]*>.*?</noscript>",
    )
    .unwrap();
    re.replace_all(html, "").into_owned()
}

/// Mozilla-readability main-content extraction → markdown.
fn extract_main(html: &str, url: &str) -> Option<String> {
    let parsed = url::Url::parse(url).ok()?;
    let product = readability::extractor::extract(&mut html.as_bytes(), &parsed).ok()?;
    if product.content.trim().is_empty() {
        return None;
    }
    Some(html2md::parse_html(&product.content))
}

/// Collapse blank-line runs and trailing spaces — html2md leaves plenty.
fn normalize(markdown: &str) -> String {
    let blank_runs = regex::Regex::new(r"\n{3,}").unwrap();
    let trailing = regex::Regex::new(r"[ \t]+\n").unwrap();
    let collapsed = blank_runs.replace_all(markdown, "\n\n");
    trailing
        .replace_all(&collapsed, "\n")
        .trim()
        .to_string()
}
