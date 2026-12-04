//! Thin Metal runtime: device, queue, runtime-compiled pipelines.
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;

#[derive(Clone)]
pub struct Device {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}

impl Device {
    pub fn new() -> Result<Self, String> {
        let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
        let queue = device.newCommandQueue().ok_or("no command queue")?;
        Ok(Self { device, queue })
    }

    /// Same device, a second command queue (work on different queues may run concurrently on the GPU).
    pub fn with_new_queue(&self) -> Result<Self, String> {
        Ok(Self { device: self.device.clone(), queue: self.device.newCommandQueue().ok_or("no command queue")? })
    }

    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    /// Compile MSL source at runtime (no Xcode needed) and build a pipeline.
    pub fn pipeline(
        &self,
        src: &str,
        func: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version4_0);
        let lib = self
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(src), Some(&opts))
            .map_err(|e| format!("MSL compile: {e}"))?;
        let f = lib
            .newFunctionWithName(&NSString::from_str(func))
            .ok_or_else(|| format!("function {func} not found"))?;
        self.device
            .newComputePipelineStateWithFunction_error(&f)
            .map_err(|e| format!("pipeline: {e}"))
    }
}

impl Device {
    /// Wrap existing page-aligned memory as a shared MTLBuffer without copying.
    /// # Safety
    /// `ptr` must be page-aligned, `len` a multiple of the page size, and the memory
    /// must outlive the returned buffer.
    pub unsafe fn buffer_no_copy(
        &self,
        ptr: *mut u8,
        len: usize,
    ) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>> {
        unsafe {
            self.device.newBufferWithBytesNoCopy_length_options_deallocator(
                std::ptr::NonNull::new(ptr as *mut _)?,
                len,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        }
    }

    pub fn max_buffer_length(&self) -> usize {
        self.device.maxBufferLength()
    }
}

pub type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

impl Device {
    pub fn alloc(&self, len: usize) -> Result<Buffer, String> {
        self.device
            .newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| format!("alloc {len} failed"))
    }

    pub fn buffer_from_bytes(&self, data: &[u8]) -> Result<Buffer, String> {
        let b = self.alloc(data.len())?;
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), b.contents().as_ptr() as *mut u8, data.len()) };
        Ok(b)
    }
}

pub fn read_bytes(b: &Buffer, len: usize) -> &[u8] {
    unsafe { std::slice::from_raw_parts(b.contents().as_ptr() as *const u8, len) }
}

pub fn contents_ptr(b: &Buffer) -> *mut u8 { b.contents().as_ptr() as *mut u8 }

pub fn buffer_len(b: &Buffer) -> usize { b.length() }

impl Device {
    /// What Metal recommends as the GPU working-set limit of this device (bytes).
    pub fn recommended_working_set_bytes(&self) -> u64 { self.device.recommendedMaxWorkingSetSize() }
    pub fn max_threadgroup_memory(&self) -> usize { self.device.maxThreadgroupMemoryLength() }
    pub fn max_threads_per_threadgroup(&self) -> usize { self.device.maxThreadsPerThreadgroup().width }
}

pub fn gpu_address(b: &Buffer) -> u64 { b.gpuAddress() }

/// A residency set attached to a device's command queue: the buffers stay resident for every command buffer submitted on that queue
/// until this handle is dropped (which detaches the set and releases the wiring), so a model can be unloaded.
#[must_use = "dropping the handle immediately detaches the residency set"]
pub struct Residency {
    set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}
impl Drop for Residency {
    fn drop(&mut self) {
        self.queue.removeResidencySet(&self.set);
        self.set.endResidency();
        self.set.removeAllAllocations();
        self.set.commit();
    }
}

impl Device {
    /// Keep `buffers` resident for every command buffer submitted on this device's queue (macOS 15+ residency sets) while the
    /// returned handle lives.
    pub fn make_resident(&self, buffers: &[Buffer]) -> Result<Residency, String> {
        let desc = MTLResidencySetDescriptor::new();
        let set = self.device.newResidencySetWithDescriptor_error(&desc).map_err(|e| format!("residency set: {e}"))?;
        for b in buffers {
            let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&**b);
            set.addAllocation(alloc);
        }
        set.commit();
        set.requestResidency();
        self.queue.addResidencySet(&set);
        Ok(Residency { set, queue: self.queue.clone() })
    }
}
