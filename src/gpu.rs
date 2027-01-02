use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::ptr::NonNull;

use anyhow::{Context, Result, anyhow, ensure};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;

use crate::weights::{Entry, Weights};

type Object<T> = Retained<ProtocolObject<T>>;

const PAGE: usize = 16384;
const PARAMETERS: usize = 16;

#[derive(Clone)]
pub struct Buffer {
    inner: Object<dyn MTLBuffer>,
    offset: usize,
}

impl Buffer {
    pub fn at(&self, bytes: usize) -> Self {
        Self { inner: self.inner.clone(), offset: self.offset + bytes }
    }

    pub fn size(&self) -> usize {
        self.inner.length() - self.offset
    }

    pub fn floats(&self, count: usize) -> &[f32] {
        let bytes = self.bytes(count * size_of::<f32>());
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), count) }
    }

    pub fn read<T: Copy>(&self, count: usize) -> Vec<T> {
        assert!(count * size_of::<T>() <= self.size());
        unsafe { std::slice::from_raw_parts(self.inner.contents().as_ptr().byte_add(self.offset).cast::<T>(), count).to_vec() }
    }

    pub fn bytes(&self, count: usize) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.pointer(0, count), count) }
    }

    pub fn write<T: Copy>(&self, values: &[T]) {
        assert!(size_of_val(values) <= self.size());
        unsafe {
            std::ptr::copy_nonoverlapping(values.as_ptr(), self.inner.contents().as_ptr().byte_add(self.offset).cast::<T>(), values.len())
        }
    }

    pub fn pointer(&self, offset: usize, bytes: usize) -> *mut u8 {
        assert!(offset + bytes <= self.size());
        unsafe { self.inner.contents().as_ptr().byte_add(self.offset + offset).cast() }
    }

    pub fn slide(&self, from: usize, count: usize) {
        unsafe { std::ptr::copy(self.pointer(from, count), self.pointer(0, count), count) }
    }

    pub fn clear(&self) {
        unsafe { std::ptr::write_bytes(self.inner.contents().as_ptr().byte_add(self.offset).cast::<u8>(), 0, self.size()) }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Shape {
    pub bits: u32,
    pub group: u32,
    pub gather: bool,
    pub sparse: bool,
    pub plain: bool,
    pub rows: u32,
    pub squash: u32,
    pub whole: bool,
}

unsafe extern "C" {
    fn sysctlbyname(name: *const std::ffi::c_char, old: *mut c_void, length: *mut usize, new: *mut c_void, size: usize) -> i32;
}

pub struct Gpu {
    device: Object<dyn MTLDevice>,
    queue: Object<dyn MTLCommandQueue>,
    resident: Object<dyn MTLResidencySet>,
    added: Cell<bool>,
    library: Object<dyn MTLLibrary>,
    pipelines: HashMap<(&'static str, Shape), Object<dyn MTLComputePipelineState>>,
    scratch: HashMap<&'static str, Buffer>,
    left: RefCell<Vec<Object<dyn MTLCommandBuffer>>>,
}

impl Gpu {
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().context("this machine has no Metal GPU")?;
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version3_2);
        let source = NSString::from_str(include_str!("kernels.metal"));
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .map_err(|e| anyhow!("the kernels do not compile: {}", e.localizedDescription()))?;
        let queue = device.newCommandQueue().context("Metal gave no command queue")?;
        let resident = device
            .newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new())
            .map_err(|e| anyhow!("Metal cannot keep weights resident: {}", e.localizedDescription()))?;
        queue.addResidencySet(&resident);
        Ok(Self { device, queue, resident, added: Cell::new(false), library, pipelines: HashMap::new(), scratch: HashMap::new(), left: RefCell::default() })
    }

    pub fn beside(&self) -> Result<Self> {
        let resident = self.device
            .newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new())
            .map_err(|e| anyhow!("Metal cannot keep buffers resident: {}", e.localizedDescription()))?;
        self.queue.addResidencySet(&resident);
        Ok(Self {
            device: self.device.clone(),
            queue: self.queue.clone(),
            resident,
            added: Cell::new(false),
            library: self.library.clone(),
            pipelines: self.pipelines.clone(),
            scratch: HashMap::new(),
            left: RefCell::default(),
        })
    }

    pub fn rest(&self) {
        self.left.borrow().iter().for_each(|c| c.waitUntilCompleted());
    }

    pub fn wait(&self) -> Result<()> {
        self.rest();
        succeeded(self.left.take().iter())
    }

    pub fn buffer(&self, bytes: usize) -> Result<Buffer> {
        let inner = self
            .device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .with_context(|| format!("Metal cannot allocate {bytes} bytes"))?;
        Ok(self.keep(inner, 0))
    }

    pub fn grow(&self, buffer: &mut Buffer, held: usize, bytes: usize) -> Result<()> {
        if bytes > buffer.size() {
            self.wait()?;
            let made = self.buffer(bytes)?;
            made.write(buffer.bytes(held));
            self.resident.removeAllocation(ProtocolObject::from_ref(&*buffer.inner));
            *buffer = made;
        }
        Ok(())
    }

    pub fn forget(&self, buffer: &Buffer) {
        self.resident.removeAllocation(ProtocolObject::from_ref(&*buffer.inner));
        self.added.set(true);
    }

    pub fn used(&self) -> usize {
        self.device.currentAllocatedSize()
    }

    pub fn most(&self) -> usize {
        self.device.recommendedMaxWorkingSetSize() as usize
    }

    pub fn physical() -> Result<usize> {
        let (mut bytes, mut length) = (0u64, size_of::<u64>());
        let failed = unsafe { sysctlbyname(c"hw.memsize".as_ptr(), (&raw mut bytes).cast(), &mut length, std::ptr::null_mut(), 0) };
        ensure!(failed == 0 && bytes > 0, "this Mac does not say how much memory it has");
        Ok(bytes as usize)
    }

    pub fn release(&mut self) {
        self.rest();
        for (_, old) in self.scratch.drain() {
            self.resident.removeAllocation(ProtocolObject::from_ref(&*old.inner));
        }
        self.resident.commit();
    }

    pub fn scratch(&mut self, name: &'static str, bytes: usize) -> Result<Buffer> {
        if let Some(found) = self.scratch.get(name).filter(|b| b.size() >= bytes) {
            return Ok(found.clone());
        }
        self.wait()?;
        let made = self.buffer(bytes)?;
        if let Some(old) = self.scratch.insert(name, made.clone()) {
            self.resident.removeAllocation(ProtocolObject::from_ref(&*old.inner));
        }
        Ok(made)
    }

    pub fn tensor(&self, weights: &Weights, entry: &Entry) -> Result<Buffer> {
        let bytes = weights.bytes(entry);
        let alignment = if entry.dtype == "U32" { 4 } else { 2 };
        let address = bytes.as_ptr() as usize;
        if !address.is_multiple_of(alignment) || !entry.offset.is_multiple_of(4) {
            let copy = self.buffer(bytes.len())?;
            copy.write(bytes);
            return Ok(copy);
        }
        let start = address / PAGE * PAGE;
        let length = (address + bytes.len()).div_ceil(PAGE) * PAGE - start;
        let pointer = NonNull::new(start as *mut c_void).context("tensor has no address")?;
        let inner = unsafe {
            self.device.newBufferWithBytesNoCopy_length_options_deallocator(
                pointer, length, MTLResourceOptions::StorageModeShared, None)
        }
        .context("Metal cannot map a tensor")?;
        Ok(self.keep(inner, address - start))
    }

    fn keep(&self, inner: Object<dyn MTLBuffer>, offset: usize) -> Buffer {
        self.resident.addAllocation(ProtocolObject::from_ref(&*inner));
        self.added.set(true);
        Buffer { inner, offset }
    }

    fn settle(&self) {
        if self.added.replace(false) {
            self.resident.commit();
            self.resident.requestResidency();
        }
    }

    fn pipeline(&mut self, name: &'static str, shape: Shape) -> Result<Object<dyn MTLComputePipelineState>> {
        if let Some(found) = self.pipelines.get(&(name, shape)) {
            return Ok(found.clone());
        }
        let constants = MTLFunctionConstantValues::new();
        unsafe {
            constants.setConstantValue_type_atIndex(NonNull::from(&shape.bits).cast(), MTLDataType::UInt, 0);
            constants.setConstantValue_type_atIndex(NonNull::from(&shape.group).cast(), MTLDataType::UInt, 1);
            constants.setConstantValue_type_atIndex(NonNull::from(&shape.gather).cast(), MTLDataType::Bool, 2);
            constants.setConstantValue_type_atIndex(NonNull::from(&shape.sparse).cast(), MTLDataType::Bool, 3);
            constants.setConstantValue_type_atIndex(NonNull::from(&shape.plain).cast(), MTLDataType::Bool, 4);
            constants.setConstantValue_type_atIndex(NonNull::from(&shape.rows).cast(), MTLDataType::UInt, 5);
            constants.setConstantValue_type_atIndex(NonNull::from(&shape.squash).cast(), MTLDataType::UInt, 6);
            constants.setConstantValue_type_atIndex(NonNull::from(&shape.whole).cast(), MTLDataType::Bool, 7);
        }
        let function = self
            .library
            .newFunctionWithName_constantValues_error(&NSString::from_str(name), &constants)
            .map_err(|e| anyhow!("kernel {name}: {}", e.localizedDescription()))?;
        let made = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| anyhow!("kernel {name}: {}", e.localizedDescription()))?;
        ensure!(made.threadExecutionWidth() == 32, "this GPU runs {} lanes at a time, not 32", made.threadExecutionWidth());
        self.pipelines.insert((name, shape), made.clone());
        Ok(made)
    }

    pub fn pass(&mut self) -> Result<Pass<'_>> {
        let commands = self.queue.commandBuffer().context("Metal gave no command buffer")?;
        let encoder = commands.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent).context("Metal gave no encoder")?;
        Ok(Pass { gpu: self, commands, encoder, open: true, started: Vec::new(), read: HashSet::new(), written: HashSet::new() })
    }
}

pub struct Pass<'a> {
    pub gpu: &'a mut Gpu,
    commands: Object<dyn MTLCommandBuffer>,
    encoder: Object<dyn MTLComputeCommandEncoder>,
    open: bool,
    started: Vec<Object<dyn MTLCommandBuffer>>,
    read: HashSet<usize>,
    written: HashSet<usize>,
}

pub struct Call<'a> {
    pub kernel: &'static str,
    pub shape: Shape,
    pub buffers: &'a [&'a Buffer],
    pub parameters: &'a [u32],
    pub local: &'a [usize],
}

fn succeeded<'a>(mut commands: impl Iterator<Item = &'a Object<dyn MTLCommandBuffer>>) -> Result<()> {
    match commands.find_map(|c| c.error()) {
        Some(error) => Err(anyhow!("the GPU stopped: {}", error.localizedDescription())),
        None => Ok(()),
    }
}

fn outputs(kernel: &str) -> &'static [usize] {
    match kernel {
        "write_norm" => &[0, 4],
        "squash" | "gelu" | "hyper_write" | "unit_norm" | "gated_norm" | "gate_units" | "loop_blend" => &[0],
        "to_neural" | "from_neural" | "copy_floats" | "add_bias" | "copy_columns" | "store_half" | "add_floats" | "pool_blocks" | "select_blocks" | "join_attention" => &[1],
        "dense_matmul" | "pick_rows" | "centered_norm" | "hyper_mix" | "causal_conv" | "head_norm_rotate" | "score_blocks" | "score_tiles" | "loop_norm" => &[2],
        "recall" | "layer_norm" | "attention" | "attention_tiles" | "local_conv" => &[3],
        "quantized_matmul" | "quantized_matmul_parts" | "quantized_matmul_rows" | "quantized_matmul_tiles" | "quantized_matmul_wide" | "quantized_matmul_team" | "quantized_matmul_shares" | "quantized_matmul_fours" | "quantized_matmul_split" | "blend_experts" => &[4],
        "turn_patches" => &[2, 3, 4],
        "gated_delta" => &[5, 6],
        "delta_tiles" => &[1],
        "delta_plan" => &[5],
        "delta_memory" => &[2, 3],
        "hyper_blend" | "hyper_blend_tiles" | "loop_enter" => &[5],
        "expert_units" => &[8],
        "route" | "route_few" => &[1, 2],
        other => panic!("kernel {other} does not say what it writes"),
    }
}

fn size(of: [usize; 3]) -> MTLSize {
    MTLSize { width: of[0], height: of[1], depth: of[2] }
}

impl Pass<'_> {
    fn order(&mut self, call: &Call) {
        let writes = outputs(call.kernel);
        let name = |buffer: &Buffer| Retained::as_ptr(&buffer.inner).cast::<c_void>() as usize;
        let waits = call.buffers.iter().enumerate().any(|(i, buffer)| {
            self.written.contains(&name(buffer)) || writes.contains(&i) && self.read.contains(&name(buffer))
        });
        if waits {
            self.encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            self.read.clear();
            self.written.clear();
        }
        for (i, buffer) in call.buffers.iter().enumerate() {
            if writes.contains(&i) { &mut self.written } else { &mut self.read }.insert(name(buffer));
        }
    }

    fn bind(&mut self, call: &Call) -> Result<Object<dyn MTLComputePipelineState>> {
        self.order(call);
        let pipeline = self.gpu.pipeline(call.kernel, call.shape)?;
        self.encoder.setComputePipelineState(&pipeline);
        unsafe {
            for (index, buffer) in call.buffers.iter().enumerate() {
                self.encoder.setBuffer_offset_atIndex(Some(&buffer.inner), buffer.offset, index);
            }
            if let Some(first) = call.parameters.first() {
                self.encoder.setBytes_length_atIndex(NonNull::from(first).cast(), size_of_val(call.parameters), PARAMETERS);
            }
            for (index, bytes) in call.local.iter().enumerate() {
                self.encoder.setThreadgroupMemoryLength_atIndex(*bytes, index);
            }
        }
        Ok(pipeline)
    }

    pub fn groups(&mut self, call: Call, groups: [usize; 3], threads: usize) -> Result<()> {
        let pipeline = self.bind(&call)?;
        ensure!(threads <= pipeline.maxTotalThreadsPerThreadgroup(), "kernel {} cannot run {threads} threads a group", call.kernel);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size([threads, 1, 1]));
        Ok(())
    }

    pub fn rows(&mut self, kernel: &'static str, shape: Shape, weights: &[&Buffer], [inputs, outputs]: [usize; 2], x: &Buffer, y: &Buffer,
                rows: usize) -> Result<()> {
        let together = match (inputs, outputs) {
            (_, ..=256) => 1,
            (..=512, _) => 4,
            _ => 2,
        };
        let full = rows / together * together;
        for (from, count, each) in [(0, full, together), (full, rows - full, rows - full)] {
            if count > 0 {
                let (x, y) = (x.at(from * inputs * size_of::<f32>()), y.at(from * outputs * size_of::<f32>()));
                let buffers: Vec<&Buffer> = weights.iter().copied().chain([&x, &y]).collect();
                let shape = Shape { rows: each as u32, ..shape };
                let parameters = [inputs as u32, outputs as u32];
                self.groups(Call { kernel, shape, buffers: &buffers, parameters: &parameters, local: &[] },
                    [outputs.div_ceil(8), count / each, 1], 256)?;
            }
        }
        Ok(())
    }

    pub fn threads(&mut self, call: Call, grid: [usize; 3]) -> Result<()> {
        self.bind(&call)?;
        let group = if grid[1] * grid[2] == 1 { [grid[0].min(256), 1, 1] } else { [grid[0].min(32), grid[1].min(8), 1] };
        self.encoder.dispatchThreads_threadsPerThreadgroup(size(grid), size(group));
        Ok(())
    }

    pub fn start(&mut self) -> Result<()> {
        let commands = self.gpu.queue.commandBuffer().context("Metal gave no command buffer")?;
        let encoder = commands.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent).context("Metal gave no encoder")?;
        self.encoder.endEncoding();
        self.gpu.settle();
        self.commands.commit();
        self.started.push(std::mem::replace(&mut self.commands, commands));
        self.encoder = encoder;
        self.read.clear();
        self.written.clear();
        Ok(())
    }

    pub fn flush(&mut self, committed: impl FnOnce()) -> Result<()> {
        self.start()?;
        committed();
        let started = std::mem::take(&mut self.started);
        started.iter().for_each(|c| c.waitUntilCompleted());
        succeeded(started.iter())
    }

    pub fn finish(mut self) -> Result<()> {
        self.encoder.endEncoding();
        self.open = false;
        self.gpu.settle();
        self.commands.commit();
        self.commands.waitUntilCompleted();
        self.gpu.wait()?;
        succeeded(self.started.iter().chain([&self.commands]))
    }

    pub fn leave(mut self) -> Result<()> {
        self.encoder.endEncoding();
        self.open = false;
        self.gpu.settle();
        self.commands.commit();
        let mut left = self.gpu.left.borrow_mut();
        left.append(&mut self.started);
        left.push(self.commands.clone());
        Ok(())
    }
}

impl Drop for Pass<'_> {
    fn drop(&mut self) {
        if self.open {
            self.encoder.endEncoding();
            self.started.iter().for_each(|c| c.waitUntilCompleted());
        }
    }
}
