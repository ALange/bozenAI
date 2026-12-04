//! Server log for the dashboard: every line the process writes to stderr is kept in a ring buffer (and still reaches the real stderr),
//! so loads, evictions, calibration, sidecar builds and engine errors can be read in the browser without touching any `eprintln!`.
//! Implemented by pointing fd 2 at a pipe and copying the pipe's lines to the original stderr from a reader thread.
use std::collections::VecDeque;
use std::sync::Mutex;

const CAP: usize = 2000;
const MAX_LINE: usize = 2000;

struct Ring { next: u64, lines: VecDeque<(u64, u64, String)> }
static RING: Mutex<Ring> = Mutex::new(Ring { next: 1, lines: VecDeque::new() });

fn now_ms() -> u64 { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0) }

fn push_line(text: &str) {
    let mut t: String = text.trim_end_matches(['\r', '\n']).chars().take(MAX_LINE).collect();
    if t.is_empty() { t.push(' '); }
    let mut r = RING.lock().unwrap_or_else(|e| e.into_inner());
    let id = r.next; r.next += 1;
    r.lines.push_back((id, now_ms(), t));
    while r.lines.len() > CAP { r.lines.pop_front(); }
}

/// Lines with id >= `since` (at most `limit`, oldest first) and the id to ask for next.
pub fn since(since: u64, limit: usize) -> (Vec<serde_json::Value>, u64) {
    let r = RING.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    let mut next = since.max(1);
    for (id, t, text) in r.lines.iter().filter(|l| l.0 >= since).take(limit) {
        out.push(serde_json::json!({"id": id, "t": t, "text": text}));
        next = id + 1;
    }
    if out.is_empty() { next = next.max(r.next.min(since.max(r.lines.front().map(|l| l.0).unwrap_or(1)))); }
    (out, next)
}

/// Start capturing stderr (idempotent in effect: a second call captures the first one's pipe). Falls back to plain stderr when the pipe cannot be set up.
pub fn install() {
    use std::io::{Read, Write};
    use std::os::fd::FromRawFd;
    unsafe {
        let mut fds = [0i32; 2];
        if libc::pipe(fds.as_mut_ptr()) != 0 { return; }
        let saved = libc::dup(2);
        if saved < 0 { libc::close(fds[0]); libc::close(fds[1]); return; }
        if libc::dup2(fds[1], 2) < 0 { libc::close(fds[0]); libc::close(fds[1]); libc::close(saved); return; }
        libc::close(fds[1]);
        let mut rd = std::fs::File::from_raw_fd(fds[0]);
        let mut orig = std::fs::File::from_raw_fd(saved);
        let _ = std::thread::Builder::new().name("stderr-tee".into()).spawn(move || {
            let mut buf = vec![0u8; 16384];
            let mut line: Vec<u8> = Vec::new();
            loop {
                let n = match rd.read(&mut buf) { Ok(0) | Err(_) => break, Ok(n) => n };
                let _ = orig.write_all(&buf[..n]);
                for &b in &buf[..n] {
                    if b == b'\n' { push_line(&String::from_utf8_lossy(&line)); line.clear(); }
                    else if line.len() < 4 * MAX_LINE { line.push(b); }
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ring_returns_new_lines_in_order_and_is_bounded() {
        let first = RING.lock().unwrap().next;
        for i in 0..CAP + 50 { push_line(&format!("line {i}")); }
        let (lines, next) = since(first, 10_000);
        assert_eq!(lines.len(), CAP);                              // the oldest 50 were dropped
        assert_eq!(lines.last().unwrap()["text"], format!("line {}", CAP + 49));
        assert_eq!(next, lines.last().unwrap()["id"].as_u64().unwrap() + 1);
        push_line("tail");
        let (more, next2) = since(next, 10);
        assert_eq!(more.len(), 1); assert_eq!(more[0]["text"], "tail"); assert_eq!(next2, next + 1);
        assert!(since(next2, 10).0.is_empty());
    }
}
