# NVIDIA's driver

What differs from RADV for umem and vkback, measured on an RTX 5080 (16 GB), driver 620.73.04
(Vulkan 1.4.357), Linux 7.3, 31 GB of RAM. Probe: `greenfield/umem/tests/host_probe.rs`
(`cargo test -p umem --release --test host_probe -- --ignored --nocapture`), units as in `greenfield/README.md`.

## Current state (2026-12-02)

- umem runs on it with a second chunk source (`umem/src/driver.rs` `Driver`): memfd pages imported
  with `VK_EXT_external_memory_host`, every kind placed in system RAM, windows from device address
  2^37, mappings the GPU sees in multiples of 64 KiB. Its tests pass on the card.
  `UMEM_HOST_CHUNKS=1` chooses the chunk source and the 64 KiB on another driver (rule 38); *not run
  on RADV yet*, there was no AMD card beside this one.
- vkback runs the title on it: start, menus, the world loads and the opening cutscene plays (300 s
  runs, headless). That needs more than this file's change, each a change of its own: the
  translation for 32-lane subgroups (shaders-dxil-spirv.md), a stand-in for D16_UNORM_S8_UINT
  (parity.md), the compile line's read kept inside its buffer (present.md), buffer views aligned by
  their own kind (vkback-pitfalls.md).
- Open: the windows bind memory of a type they do not name ("Memory"); a colour target format the
  card cannot render to ("Formats"); descriptor counts over the device's limits ("Descriptors");
  one device loss without a driver account in 10 world runs ("Faults"); the GPU reads title memory
  over PCIe.

## Memory (solid)

| | RADV (RX 9070 XT) | NVIDIA (RTX 5080) |
| --- | --- | --- |
| CPU-visible VRAM | the whole heap | Resizable BAR off (this machine): a heap of its own, 246 MiB (type 4). On: the whole heap (*reported* for an RTX 5090, #168) |
| mmap of an exported dma-buf | any page offset | offset 0 only (`EINVAL`), 1 GiB of VRAM `ENOMEM` |
| host pointer import (memfd pages) | not used | types 2 and 3, `minImportedHostPointerAlignment` 4 KiB, 128 MiB in 5-36 ms |
| sparse bind offset and size | 4 KiB accepted (reported: 64 KiB) | 64 KiB, less is `ERROR_VALIDATION_FAILED_EXT` |
| one `vkQueueBindSparse` and its wait | 0.1 ms | 0.65-0.74 ms; 1,024 binds in one call 17 ms |
| GPU read of the memory | 203 GB/s (VRAM) | 37-42 GB/s, ~0.4 ms a dependent read (system RAM) |

- A dma-buf of the driver maps at file offset 0 only, so one chunk cannot back views at other
  offsets, which is umem's whole mechanism. memfd pages can: the chunk's fd is the memfd, the
  import is the same pages, and CPU and GPU see the same bytes through a view at a 4 KiB offset.
- The windows and the images bound over a chunk declare the chunks' handle type
  (`Memory::chunk_handle`: host allocation here, the opaque fd on RADV); 53 linear textures were in
  place in a run.
- Imported memory is system RAM: `Kind::Vram` and `Kind::GttWriteCombined` do not exist there
  (`Memory::placed`), and no CPU read of title memory is slow. Nothing of the title's is in VRAM
  except vkback's own copies.
- **Outside the specification:** a sparse window reports `memoryTypeBits` 0x2 (type 1, device-local),
  also when it declares the host handle type (which the driver offers for sparse buffers). The
  imported pages are type 3 and bind and read through it all the same; no failure seen, and the
  validation layer does not check it. umem says so once at the first window ("the sparse windows
  take memory types"). Nothing conformant is left on this driver: device-local memory has no CPU
  mapping at an offset, and without sparse windows a view cannot span chunks.
- vkback's direct descriptors need the descriptor buffer in CPU-visible VRAM: without Resizable BAR
  240 MiB do not fit the 246 MiB heap ("direct descriptors unavailable (staged writes stay)").

## Window addresses (solid)

- Vertex and index fetch read device addresses below 2^40 only; a window at 2^48 serves buffer views
  but not vertex fetch. Hence `Driver::bias` 2^37: the title window (window 0, every address a
  shader reaches, `TITLE_ADDRESS_BITS`) is device 0x20_0000_0000..0x40_0000_0000.
- A bare device accepts a 128 GiB window starting at 0x2_0000_0000..0xbf_0000_0000 and from
  0x100_0000_0000 on (4 GiB steps to 2^41, the same in 25 processes). The driver's own buffers go
  downwards from 0xdf_0000_0000 (a sparse buffer without a requested address: 0xdeff320000, 128 GiB
  ones 0xbeff320000 and 0x9eff320000). Windows 5 and 6 (title addresses 0xa0_0000_0000 to
  0xe0_0000_0000) therefore cannot be made; the title maps nothing there (0 in the runs), umem's
  tests did (`tests/common` `window_low` now steps over them).
- RADV's `BIAS_REQUEST` is refused (`ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS`).
- Capture addresses are the process's, not the device's: a second device in the process is refused
  a window the first one holds, until that one is destroyed. umem's test harness therefore destroys
  its device itself (`tests/common`), where a bind sender thread could hold it into the next test.
- `residencyNonResidentStrict` is true: unbound window pages read 0.

## Sparse binds

- The bind queue is family 1 (transfer and sparse, 2 queues), the renderer's family 0.
- A chained wait and 4.6 million binds from 1-8 threads (host memory, a 128 GiB window, threads
  reading and waiting on the semaphore, memory allocated and freed beside it) do not hang.
- **Correction:** two of umem's bind tests hung in 1-5 % of their runs, most with Xid 32, read first
  as "a chained `vkQueueBindSparse` loses its signal" and then left inconclusive. It was the test
  harness: `vkDeviceWaitIdle` under the bind sender thread (umem-binds.md).

## Descriptors (solid)

- Sizes: sampled image, storage image and sampler 4 bytes (indices), storage buffer 16, uniform
  buffer 8, texel buffers 16. Storage buffer: address (64 bits, exact), size (32 bits). Uniform
  buffer: address >> 6, size / 64 from bit 53. Texel buffer: address >> 2, element count, a format
  code. Null descriptors are zeros.
- `minUniformBufferOffsetAlignment` 64, `minStorageBufferOffsetAlignment` 16, texel 16: a constant
  view not on 64 bytes gets a copy (1,829,166 in a 300 s run).
- `maxPerStageDescriptor*` and `maxDescriptorSet*` are 2^20; set 0 asks for 1,245,184 and more per
  binding (`desc_counts`). The descriptor buffer takes it, no failure seen; the validation layer
  reports it at every pipeline layout (`VUID-VkPipelineLayoutCreateInfo-descriptorType-03017`,
  `-03018`, `-03020`, `-03023` to `-03026`, `-03029`, `-03031`, `-03033`, `-03034`, `-06939`,
  `-pSetLayouts-03037`, `-03039`, `-03041`, `-03042`). Same cause as RADV's
  `maxPerStageResources` errors (TASKS.md "Descriptor heap as one array, not seven typed ones").
- `maxSamplerAllocationCount` is 4,000.

## Formats

- No D16_UNORM_S8_UINT (DXGI 118): 2 images in the world; without them 19,392 draws in 300 s lost
  their depth target.
- A4R4G4B4_UNORM_PACK16 (DXGI 115) and E5B9G9R9_UFLOAT_PACK32 (67) are not colour attachments.
  The title renders to one 115 image in the world (attachment 1 of mesh draws, blended): vkback
  makes it without COLOR_ATTACHMENT ("census: render target image without COLOR_ATTACHMENT") and
  draws into a view of it all the same, which is invalid
  (`VUID-VkImageViewCreateInfo-pNext-02662`, `-usage-08931`,
  `VUID-VkGraphicsPipelineCreateInfo-renderPass-06582`, `-06062`,
  `VUID-vkCmdDrawMeshTasksEXT-blendEnable-04727`). What the driver draws there is not known.
  Open: a stand-in for render targets (the D3D12 path had one for 86 and 115).

## Faults

- A read off a buffer through its device address is an MMU fault and a lost device (Xid 13 "Graphics
  SM Warp Exception ... MMU Fault", Xid 109, Xid 31), where RADV reads on.
- *Inconclusive:* 1 of 10 world runs lost the device after 157 s without a driver account or an Xid
  ("submit failed"; kernel: `memoryMapperWorker`, in another run `NV_ERR_NO_MEMORY` from
  `system_mem.c`). Another process's headless session was on the card from just before it. Not
  seen again in the 9 runs after it.

## Validation run (2026-12-02)

- The layer: `vulkan-validation-layers` 1.4.363, core, thread safety and shader checks, errors only.
  Scene: start to the opening cutscene, 480 s (0.2-7 fps under the layer). Past ~530 s the title
  stops on its own pool assert there (TASKS.md "Pool-empty asserts patched away": the cutscene on a
  host this slow).
- Distinct errors: the descriptor counts ("Descriptors"), the 115 render target ("Formats"), and
  `VUID-vkCmdCopyBuffer-pRegions-12482` in one of two runs (two regions of one copy with the same
  destination range). `VUID-vkCreateInstance-ppEnabledExtensionNames-01388` is another instance of
  the process (VK_KHR_wayland_surface without VK_KHR_surface; umem's has xcb).

## Compile times

- A first-seen compute pipeline takes the driver's compiler 0.83 s on average (41 of the store's
  compute programs, one job, `__GL_SHADER_DISK_CACHE=0`, vk-xlcost; 12 jobs: 8.5 s for the 41).
  In a run's first world load, with every core busy, stacks showed `pipejob::make_with` in
  `_nv002nvvm` for ~2.7 s a pipeline, one after the other as draws meet them: 620 s of pipeline
  waits in the first run ever, 23-37 s once the store knows the run's pipelines.

## Running headless

- A nested `gamescope --backend headless` with `WAYLAND_DISPLAY` and `DISPLAY` unset. With every
  Wine audio driver off the title stays on its loading screen: disable only `winepulse.drv` and give
  ALSA a null device (`ALSA_CONFIG_PATH` to a file with `pcm.!default { type null }`).
