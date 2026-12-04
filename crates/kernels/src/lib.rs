//! Metal kernels (MSL embedded) + Rust launchers.
//! All launchers *encode* into a `Pass` (one command buffer + one serial compute encoder);
//! nothing is committed or waited on until `Pass::finish`.
use metal_rt::{Buffer, Device, Pipeline};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::collections::HashMap;
use std::ptr::NonNull;

pub mod inkling2;
pub mod egemma2;
pub mod qwen4;
pub mod qwen4_exp;
pub mod qwen4_exp_vision;
pub mod qwen4_moe;
pub mod qwen4_moe_vision;
pub mod qwen35;
pub mod qwen35_vision;
pub mod inkling2_vision;

/// A tensor view: buffer + byte offset.
#[derive(Clone, Copy)]
pub struct View<'a> { pub buf: &'a Buffer, pub offset: usize }
impl<'a> View<'a> {
    pub fn new(buf: &'a Buffer) -> Self { Self { buf, offset: 0 } }
}

/// A quantized linear weight (MLX affine layout), rows = output features.
/// `w` may sit at any byte offset (zero-copy mmap); `scales`/`biases` must be 2-byte aligned (we use an aligned arena).
#[derive(Clone, Copy)]
pub struct QWeight<'a> {
    pub w: View<'a>, pub scales: View<'a>, pub biases: View<'a>,
    pub bits: u32, pub group_size: u32, pub n: usize, pub k: usize,
}

pub struct Pending { cb: Retained<ProtocolObject<dyn MTLCommandBuffer>> }
impl Pending {
    pub fn wait(&self) -> Result<f64, String> {
        self.cb.waitUntilCompleted();
        if std::env::var("BOZEN_TRACE").is_ok() {
            eprintln!("    cb times: kernelStart->GPUStart {:.1} ms, GPU busy {:.1} ms, GPUEnd->kernelEnd {:.1} ms", (self.cb.GPUStartTime() - self.cb.kernelStartTime()) * 1e3,
                      (self.cb.GPUEndTime() - self.cb.GPUStartTime()) * 1e3, (self.cb.kernelEndTime() - self.cb.GPUEndTime()) * 1e3);
        }
        match self.cb.error() { Some(e) => Err(format!("GPU error: {e}")), None => Ok(self.cb.GPUEndTime() - self.cb.GPUStartTime()) }
    }
}

/// Weights to stream into cache during the latency-bound levels of a decode layer (consumption order).
pub struct PrefetchPlan { pso: Pipeline, sink: Buffer, segs: std::collections::VecDeque<(Buffer, usize, usize)>, chunk: usize }

/// Number of compute dispatches encoded so far (diagnostics: dispatches per decode step).
pub static DISPATCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub struct Pass {
    prefetch: std::cell::RefCell<Option<PrefetchPlan>>,
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    /// When true (default) every dispatch is preceded by a buffer barrier (serial semantics on a concurrent encoder).
    auto_barrier: std::cell::Cell<bool>,
}

impl Pass {
    /// Wait for all previously encoded kernels (memory + execution) before anything encoded after this call.
    /// Make a buffer accessible to kernels that reach it only through raw GPU addresses.
    pub fn use_resource(&self, b: &Buffer) { self.enc.useResource_usage(ProtocolObject::from_ref(&**b), MTLResourceUsage::Read); }
    fn hw_barrier(&self) { self.enc.memoryBarrierWithScope(MTLBarrierScope::Buffers); }
    /// Explicit level barrier; also issues the next prefetch chunk so it runs concurrently with the level that follows.
    pub fn barrier(&self) { self.hw_barrier(); self.issue_prefetch(); }
    pub fn set_prefetch(&self, plan: Option<PrefetchPlan>) { *self.prefetch.borrow_mut() = plan; }
    fn issue_prefetch(&self) {
        let mut g = self.prefetch.borrow_mut();
        let Some(plan) = g.as_mut() else { return };
        let Some((buf, off, len)) = plan.segs.front().cloned() else { return };
        let take = len.min(plan.chunk) / 16 * 16;
        if take == 0 { plan.segs.pop_front(); return; }
        self.enc.setComputePipelineState(&plan.pso);
        unsafe {
            self.enc.setBuffer_offset_atIndex(Some(&buf), off, 0);
            self.enc.setBuffer_offset_atIndex(Some(&plan.sink), 0, 1);
            let n16 = (take / 16) as u32;
            self.enc.setBytes_length_atIndex(NonNull::new(&n16 as *const u32 as *mut _).unwrap(), 4, 2);
        }
        let threads = (take / 16 / 4).clamp(32, 65536) / 32 * 32;
        self.enc.dispatchThreads_threadsPerThreadgroup(size(threads, 1), size(256.min(threads), 1));
        if take >= len { plan.segs.pop_front(); } else { plan.segs[0] = (buf, off + take, len - take); }
    }
    /// Called by every launcher before its dispatch.
    fn pre(&self) { DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed); if self.auto_barrier.get() { self.hw_barrier(); } }
    /// Switch between implicit per-dispatch barriers (safe default) and explicit `barrier()` placement (concurrent kernels).
    pub fn set_auto_barrier(&self, on: bool) { if !on { self.hw_barrier(); } self.auto_barrier.set(on); }
    /// Like `set_auto_barrier(false)` for a named region, but `BOZEN_SERIAL=<name>[,<name>..]` (or `all`) keeps it serial (debug bisecting).
    pub fn concurrent(&self, name: &str) {
        let off = std::env::var("BOZEN_SERIAL").map(|v| v.split(',').any(|x| x == name || x == "all")).unwrap_or(false);
        self.hw_barrier(); // everything encoded before the region must finish before its first kernel
        self.auto_barrier.set(off);
    }

    /// Commit without waiting; the returned handle can be waited on later (pipelined decode).
    pub fn commit(self) -> Pending { self.enc.endEncoding(); self.cb.commit(); Pending { cb: self.cb } }

    /// Commit, wait, and return GPU execution time in seconds.
    pub fn finish_timed(self) -> Result<f64, String> {
        self.enc.endEncoding();
        self.cb.commit();
        self.cb.waitUntilCompleted();
        if let Some(e) = self.cb.error() { return Err(format!("GPU error: {e}")); }
        Ok(self.cb.GPUEndTime() - self.cb.GPUStartTime())
    }

    /// Commit and wait for completion.
    pub fn finish(self) -> Result<(), String> {
        self.enc.endEncoding();
        self.cb.commit();
        self.cb.waitUntilCompleted();
        match self.cb.error() { Some(e) => Err(format!("GPU error: {e}")), None => Ok(()) }
    }
}

fn set_view(p: &Pass, v: View, idx: usize) {
    unsafe { p.enc.setBuffer_offset_atIndex(Some(v.buf), v.offset, idx) }
}
/// Bind packed weights at the 4-byte-aligned-down offset (the kernel applies the residual byte shift).
fn set_wview(p: &Pass, wt: &QWeight, idx: usize) {
    unsafe { p.enc.setBuffer_offset_atIndex(Some(wt.w.buf), wt.w.offset & !3, idx) }
}
fn set_u32(p: &Pass, v: u32, idx: usize) {
    unsafe { p.enc.setBytes_length_atIndex(NonNull::new(&v as *const u32 as *mut _).unwrap(), 4, idx) }
}
fn set_f32(p: &Pass, v: f32, idx: usize) {
    unsafe { p.enc.setBytes_length_atIndex(NonNull::new(&v as *const f32 as *mut _).unwrap(), 4, idx) }
}
fn size(w: usize, h: usize) -> MTLSize { MTLSize { width: w, height: h, depth: 1 } }

    fn begin(dev: &Device) -> Result<Pass, String> {
        let cb = dev.queue.commandBuffer().ok_or("cb")?;
        let enc = cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent).ok_or("enc")?;
        Ok(Pass { cb, enc, auto_barrier: std::cell::Cell::new(true), prefetch: std::cell::RefCell::new(None) })
    }

fn pipeline(
    dev: &Device,
    cache: &mut HashMap<String, Pipeline>,
    key: String,
    src: &str,
    func: &str,
) -> Result<Pipeline, String> {
    if let Some(p) = cache.get(&key) { return Ok(p.clone()); }
    let p = dev.pipeline(src, func)?;
    cache.insert(key, p.clone());
    Ok(p)
}

