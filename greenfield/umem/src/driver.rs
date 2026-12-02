//! What differs per driver.
use crate::{os_err, Error, Result, BIAS_REQUEST, EXPORT, KIB, PAGE};
use ash::vk;

/// What differs per driver, chosen once in [`Memory::new`] (docs/learnings/nvidia.md).
#[derive(Clone, Copy)]
pub(crate) struct Driver {
    /// The device address asked for title address 0. NVIDIA: vertex fetch reads below 2^40 only.
    pub bias: u64,
    /// Sparse binds are multiples of this.
    pub grain: u64,
    /// Chunks are memfd pages imported with VK_EXT_external_memory_host, all of them system RAM
    /// (`placed`): the driver's dma-bufs map at offset 0 only, and without Resizable BAR
    /// 246 MiB of its VRAM is CPU-visible.
    pub host: bool,
}
impl Driver {
    /// `UMEM_HOST_CHUNKS=1` (test): NVIDIA's chunk source and bind grain on another driver (rule 38).
    pub fn of(id: vk::DriverId) -> Result<Driver> {
        let nvidia = id == vk::DriverId::NVIDIA_PROPRIETARY;
        let host = match std::env::var("UMEM_HOST_CHUNKS").as_deref() {
            Err(_) | Ok("0") => nvidia,
            Ok("1") => true,
            Ok(v) => return Err(Error::Setup(format!("UMEM_HOST_CHUNKS={v}: 0 or 1"))),
        };
        Ok(Driver { bias: if nvidia { 1 << 37 } else { BIAS_REQUEST }, grain: if host { 64 * KIB } else { PAGE }, host })
    }
    /// The external memory handle type of the chunks, declared on the windows that bind them.
    pub fn handle(self) -> vk::ExternalMemoryHandleTypeFlags {
        if self.host { vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT } else { EXPORT }
    }
    /// The device extension the chunks come through.
    pub fn ext(self) -> &'static std::ffi::CStr {
        if self.host { ash::ext::external_memory_host::NAME } else { ash::khr::external_memory_fd::NAME }
    }
}

/// `size` bytes of memfd pages, mapped once for their import (`Driver::host`): (fd, address).
pub(crate) fn host_pages(size: u64) -> Result<(i32, usize)> {
    // SAFETY: syscalls on an fd made here; the kernel places the new mapping.
    unsafe {
        let fd = libc::memfd_create(c"umem".as_ptr(), libc::MFD_CLOEXEC);
        if fd < 0 { return Err(os_err()); }
        let p = if libc::ftruncate(fd, size as libc::off_t) != 0 { libc::MAP_FAILED } else {
            libc::mmap(std::ptr::null_mut(), size as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0)
        };
        if p == libc::MAP_FAILED { let e = os_err(); libc::close(fd); return Err(e); }
        Ok((fd, p as usize))
    }
}
