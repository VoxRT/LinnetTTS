//! Text normalizer as a line filter, for the differential test against the Python reference
//! (`tools/textnorm_diff.py`).
//!
//! ```text
//! cargo run --release --example textnorm -- <lang> [--digits-passthrough] < inputs.jsonl > outputs.jsonl
//! ```
//!
//! Every input line is one JSON string (so line breaks and quotes inside the text round-trip);
//! every output line is the normalized text as one JSON string, in input order. Blank lines are
//! skipped. A line that is not a JSON string is an error (exit code 2), an unknown language exit
//! code 1.

use std::io::{self, BufRead, Write};

use linnet_tts::textnorm::Normalizer;

fn main() {
    let mut lang: Option<String> = None;
    let mut passthrough = false;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--digits-passthrough" => passthrough = true,
            "-h" | "--help" => {
                println!("usage: textnorm <lang> [--digits-passthrough]  (JSON string per line on stdin and stdout)");
                return;
            }
            _ if lang.is_none() && !arg.starts_with('-') => lang = Some(arg),
            _ => {
                eprintln!("textnorm: unexpected argument {arg:?}");
                std::process::exit(2);
            }
        }
    }
    let Some(lang) = lang else {
        eprintln!("usage: textnorm <lang> [--digits-passthrough]  (JSON string per line on stdin and stdout)");
        std::process::exit(2);
    };
    let norm = Normalizer::new(&lang).unwrap_or_else(|e| {
        eprintln!("textnorm: {e}");
        std::process::exit(1)
    });

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for (n, line) in stdin.lock().lines().enumerate() {
        let line = line.unwrap_or_else(|e| {
            eprintln!("textnorm: stdin: {e}");
            std::process::exit(2)
        });
        if line.trim().is_empty() {
            continue;
        }
        let text: String = serde_json::from_str(&line).unwrap_or_else(|e| {
            eprintln!("textnorm: line {}: not a JSON string: {e}", n + 1);
            std::process::exit(2)
        });
        let spoken = norm.normalize(&text, passthrough);
        let encoded = serde_json::to_string(&spoken).expect("a String always serializes");
        if writeln!(out, "{encoded}").is_err() {
            // The reader went away (closed pipe); nothing left to do.
            return;
        }
    }
    let _ = out.flush();
}
