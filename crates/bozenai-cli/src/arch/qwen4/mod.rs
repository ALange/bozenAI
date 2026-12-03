//! Qwen4 (dense): gated-delta-net + QSA-indexed attention layers with 4-stream hyper-connections and a dense SwiGLU MLP.
pub mod attn;
pub mod dims;
pub mod gdn;
pub mod hc;
pub mod mlp;
pub mod model;
pub mod plain;
pub mod prompt;
