use super::ffi::*;
use wgpu_hal as hal;

/// A buffer is CPU-uncached memory, so mappings are coherent: a chunk of a shared block when small (`Pool`), a memory
/// block of its own when large. Upload blocks may be reused after HAL retirement.
#[derive(Debug)]
pub struct Buffer {
    pub(crate) memory: Memory,
    pub(crate) gpu: DkGpuAddr,
    pub(crate) cpu: *mut u8,
    pub(crate) size: u64,
    pub(crate) _shared: std::sync::Arc<super::Shared>,
    _counted: super::Counted,
}

#[derive(Debug)]
pub(crate) enum Memory {
    Own {
        block: DkMemBlock,
        upload_size: Option<u32>,
    },
    Pooled {
        class: usize,
        chunk: Chunk,
    },
}

// SAFETY: the memory is only freed by `Device::destroy_buffer`; wgpu-core orders access to it.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    pub(crate) unsafe fn new(
        shared: &std::sync::Arc<super::Shared>,
        desc: &hal::BufferDescriptor,
    ) -> Result<Self, hal::DeviceError> {
        let size = desc.size.max(1);
        let (memory, gpu, cpu) = match Pool::class(size) {
            Some(class) => {
                let chunk =
                    unsafe { shared.buffers.lock().take(shared.device, class) }.ok_or(hal::DeviceError::OutOfMemory)?;
                (Memory::Pooled { class, chunk }, chunk.gpu, chunk.cpu)
            }
            None => {
                let size = super::align_up(size, DK_MEMBLOCK_ALIGNMENT as u64);
                let size = u32::try_from(size).map_err(|_| hal::DeviceError::OutOfMemory)?;
                // wgpu's staging buffers are fully populated by the CPU. Keep
                // device, uniform and readback allocations on their usual paths.
                let upload_size = (desc.usage
                    == (wgpu_types::BufferUses::MAP_WRITE | wgpu_types::BufferUses::COPY_SRC)
                    && size <= UPLOAD_BUDGET)
                    .then_some(size);
                let cached = upload_size.and_then(|n| shared.buffers.lock().take_upload(n));
                let block = cached
                    .or_else(|| unsafe { super::mem_block(shared.device, size, BUFFER_MEMORY) })
                    .or_else(|| unsafe {
                        shared.buffers.lock().release_uploads();
                        super::mem_block(shared.device, size, BUFFER_MEMORY)
                    })
                    .ok_or(hal::DeviceError::OutOfMemory)?;
                let (gpu, cpu) = unsafe { (dkMemBlockGetGpuAddr(block), dkMemBlockGetCpuAddr(block).cast()) };
                (Memory::Own { block, upload_size }, gpu, cpu)
            }
        };
        Ok(Buffer {
            memory,
            gpu,
            cpu,
            size: desc.size,
            _shared: shared.clone(),
            _counted: super::Counted::new(&super::live::BUFFERS),
        })
    }

    /// HAL destroy_buffer runs after all GPU uses of this allocation have retired.
    pub(crate) unsafe fn free(self) {
        match self.memory {
            Memory::Own {
                block,
                upload_size: Some(size),
            } => unsafe {
                self._shared.buffers.lock().give_upload(size, block);
            },
            Memory::Own {
                block,
                upload_size: None,
            } => unsafe { dkMemBlockDestroy(block) },
            Memory::Pooled { class, chunk } => self._shared.buffers.lock().give(class, chunk),
        }
    }

    pub(crate) fn ptr(&self, range: &hal::MemoryRange) -> *mut u8 {
        assert!(
            range.start <= range.end && range.end <= self.size,
            "range out of bounds"
        );
        // SAFETY: bounds checked against the buffer's size just above.
        unsafe { self.cpu.add(range.start as usize) }
    }
}

const BUFFER_MEMORY: u32 = DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached;

/// One piece of a pool block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Chunk {
    gpu: DkGpuAddr,
    cpu: *mut u8,
}

/// Small buffers in shared blocks, by power-of-two size class, each chunk aligned to its size. Every memory block is
/// a few kernel calls to make and to free, and wgpu makes a staging buffer for each `write_buffer`: Bevy's frames
/// made and freed dozens of blocks. Blocks stay for the device's life; their chunks go round the free lists.
#[derive(Debug, Default)]
pub(crate) struct Pool {
    blocks: std::vec::Vec<DkMemBlock>,
    free: [std::vec::Vec<Chunk>; CLASSES],
    uploads: std::collections::VecDeque<(u32, DkMemBlock)>,
    upload_bytes: u32,
}

/// 256 bytes (WebGPU's uniform offset alignment) to 1 MiB, in 4 MiB blocks.
const SMALLEST: u32 = 8;
const CLASSES: usize = 13;
const POOL_BLOCK: u32 = 4 << 20;
// A 1024x768 RGBA frame is 3 MiB. Bound retained memory across all upload sizes.
const UPLOAD_BUDGET: u32 = 12 << 20;

// SAFETY: the pool is only used under `Shared::buffers`' lock.
unsafe impl Send for Pool {}

impl Pool {
    /// The size class of a buffer, or none when it is too large to pool.
    fn class(size: u64) -> Option<usize> {
        let bits = size.next_power_of_two().trailing_zeros().max(SMALLEST);
        let class = (bits - SMALLEST) as usize;
        (class < CLASSES).then_some(class)
    }

    unsafe fn take(&mut self, device: DkDevice, class: usize) -> Option<Chunk> {
        if self.free[class].is_empty() {
            let block = unsafe { super::mem_block(device, POOL_BLOCK, BUFFER_MEMORY) }.or_else(|| unsafe {
                self.release_uploads();
                super::mem_block(device, POOL_BLOCK, BUFFER_MEMORY)
            })?;
            self.blocks.push(block);
            let (gpu, cpu) = unsafe { (dkMemBlockGetGpuAddr(block), dkMemBlockGetCpuAddr(block).cast::<u8>()) };
            let size = 1u32 << (class as u32 + SMALLEST);
            for offset in (0..POOL_BLOCK).step_by(size as usize).rev() {
                // SAFETY: inside the block just made.
                self.free[class].push(Chunk {
                    gpu: gpu + offset as u64,
                    cpu: unsafe { cpu.add(offset as usize) },
                });
            }
        }
        self.free[class].pop()
    }

    fn give(&mut self, class: usize, chunk: Chunk) {
        self.free[class].push(chunk);
    }

    fn take_upload(&mut self, size: u32) -> Option<DkMemBlock> {
        let pos = self.uploads.iter().rposition(|(bytes, _)| *bytes == size)?;
        let (bytes, block) = self.uploads.remove(pos)?;
        self.upload_bytes -= bytes;
        Some(block)
    }

    unsafe fn give_upload(&mut self, size: u32, block: DkMemBlock) {
        self.uploads.push_back((size, block));
        self.upload_bytes += size;
        while self.upload_bytes > UPLOAD_BUDGET {
            let (bytes, old) = self.uploads.pop_front().expect("over budget");
            self.upload_bytes -= bytes;
            unsafe { dkMemBlockDestroy(old) };
        }
    }

    unsafe fn release_uploads(&mut self) {
        for (_, block) in self.uploads.drain(..) {
            unsafe { dkMemBlockDestroy(block) };
        }
        self.upload_bytes = 0;
    }

    /// Frees the blocks; the device goes next (`Shared`'s drop).
    pub(crate) unsafe fn destroy(&mut self) {
        unsafe { self.release_uploads() };
        for block in self.blocks.drain(..) {
            unsafe { dkMemBlockDestroy(block) };
        }
    }
}
