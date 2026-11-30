//! Embeds a fixed calibration corpus (this repository's own sources) into the binary, so the one-time calibration does not
//! depend on the working directory or on any files being installed next to the binary.
use std::path::{Path, PathBuf};

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        let name = p.file_name().and_then(|x| x.to_str()).unwrap_or("");
        if p.is_dir() { if !name.starts_with('.') && name != "target" { walk(&p, out); } }
        else if p.extension().and_then(|x| x.to_str()).is_some_and(|x| matches!(x, "rs" | "metal" | "md")) { out.push(p); }
    }
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut files = vec![root.join("README.md"), root.join("PLAN.md")];
    walk(&root.join("crates"), &mut files);
    let mut text = String::new();
    for f in &files {
        if let Ok(t) = std::fs::read_to_string(f) { text.push_str(&format!("// {}\n{t}\n", f.display())); }
        if text.len() > 1 << 20 { break; }   // more than the 65k-token default; keeps the binary small
    }
    if text.is_empty() { text.push_str("// calibration corpus unavailable\n"); }
    let out = Path::new(&std::env::var("OUT_DIR").expect("OUT_DIR")).join("calib_corpus.txt");
    std::fs::write(out, text).expect("write calibration corpus");
    println!("cargo:rerun-if-changed=../../crates");
    println!("cargo:rerun-if-changed=../../README.md");
    println!("cargo:rerun-if-changed=../../PLAN.md");
}
