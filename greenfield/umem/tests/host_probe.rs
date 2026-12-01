//! Probe: memfd pages imported as host memory behind a sparse window (umem's chunks on NVIDIA's driver), against
//! VRAM and dma-buf system RAM there: what binds, what the CPU sees, shader read speed by where the pages live
//! (docs/learnings/nvidia.md). Own device: it asks for both external memory kinds.
use ash::vk;
use std::time::Instant;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
const KIB: u64 = 1 << 10;

const STREAM: &str = r#"#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
layout(buffer_reference, std430) buffer B { uint d[]; };
layout(push_constant) uniform P { uvec2 base; uvec2 out_; uint words; uint steps; } p;
layout(local_size_x = 256) in;
void main() {
    B b = B(p.base); B o = B(p.out_);
    uint n = gl_NumWorkGroups.x * 256u;
    uint i = gl_GlobalInvocationID.x;
    uint s = 0;
    for (uint k = i; k < p.words; k += n) s += b.d[k];
    o.d[i] = s;
}"#;
const CHASE: &str = r#"#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
layout(buffer_reference, std430) buffer B { uint d[]; };
layout(push_constant) uniform P { uvec2 base; uvec2 out_; uint words; uint steps; } p;
layout(local_size_x = 256) in;
void main() {
    B b = B(p.base); B o = B(p.out_);
    uint i = gl_GlobalInvocationID.x;
    uint lines = p.words / 16u;
    uint idx = (i * 2654435761u) % lines;
    for (uint k = 0; k < p.steps; k++) idx = b.d[idx * 16u];
    o.d[i] = idx;
}"#;

struct D { _e: ash::Entry, inst: ash::Instance, pd: vk::PhysicalDevice, d: ash::Device, q: vk::Queue, pool: vk::CommandPool }

fn dev() -> D {
    // SAFETY: the probe's own device; every handle used here is made by it and outlives the call.
    unsafe {
        let e = ash::Entry::load().unwrap();
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let inst = e.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap();
        let pd = inst.enumerate_physical_devices().unwrap().into_iter().find(|p| inst.get_physical_device_properties(*p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU).unwrap();
        let exts = [ash::khr::external_memory_fd::NAME.as_ptr(), ash::ext::external_memory_dma_buf::NAME.as_ptr(), ash::ext::external_memory_host::NAME.as_ptr()];
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true).buffer_device_address_capture_replay(true).timeline_semaphore(true);
        let feats = vk::PhysicalDeviceFeatures::default().sparse_binding(true).sparse_residency_buffer(true).shader_int64(true);
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&prio)];
        let d = inst.create_device(pd, &vk::DeviceCreateInfo::default().enabled_features(&feats).queue_create_infos(&qci).enabled_extension_names(&exts).push_next(&mut f12), None).unwrap();
        let q = d.get_device_queue(0, 0);
        let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(0), None).unwrap();
        D { _e: e, inst, pd, d, q, pool }
    }
}

impl D {
    fn gpu(&self, f: impl FnOnce(vk::CommandBuffer)) {
        // SAFETY: the probe's own device; every handle used here is made by it and outlives the call.
        unsafe {
            let d = &self.d;
            let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)).unwrap()[0];
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            f(cb);
            d.end_command_buffer(cb).unwrap();
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            let cbs = [cb];
            d.queue_submit(self.q, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).unwrap();
            d.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            d.destroy_fence(fence, None);
            d.free_command_buffers(self.pool, &cbs);
        }
    }
    fn bind(&self, buf: vk::Buffer, at: u64, mem: vk::DeviceMemory, moff: u64, len: u64) -> Result<(), String> {
        // SAFETY: the probe's own device; every handle used here is made by it and outlives the call.
        unsafe {
            let binds = [vk::SparseMemoryBind { resource_offset: at, size: len, memory: mem, memory_offset: moff, flags: vk::SparseMemoryBindFlags::empty() }];
            let bi = [vk::SparseBufferMemoryBindInfo::default().buffer(buf).binds(&binds)];
            let info = [vk::BindSparseInfo::default().buffer_binds(&bi)];
            let fence = self.d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            let r = self.d.queue_bind_sparse(self.q, &info, fence).map_err(|e| format!("{e:?}"));
            if r.is_ok() { self.d.wait_for_fences(&[fence], true, u64::MAX).unwrap(); }
            self.d.destroy_fence(fence, None);
            r
        }
    }
    fn pipe(&self, src: &str, name: &str) -> (vk::Pipeline, vk::PipelineLayout) {
        // SAFETY: the probe's own device; every handle used here is made by it and outlives the call.
        unsafe {
            let dir = std::env::temp_dir().join(format!("umem-nvp-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let (c, o) = (dir.join(format!("{name}.comp")), dir.join(format!("{name}.spv")));
            std::fs::write(&c, src).unwrap();
            assert!(std::process::Command::new("glslc").args(["--target-env=vulkan1.3", "-fshader-stage=compute", "-o"]).arg(&o).arg(&c).status().unwrap().success());
            let bytes = std::fs::read(&o).unwrap();
            std::fs::remove_dir_all(&dir).ok();
            let words: Vec<u32> = bytes.chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            let module = self.d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).unwrap();
            let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(24)];
            let layout = self.d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc), None).unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            (self.d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).unwrap()[0], layout)
        }
    }
    fn run(&self, p: (vk::Pipeline, vk::PipelineLayout), base: u64, out: u64, words: u32, steps: u32, groups: u32) -> f64 {
        // SAFETY: the probe's own device; every handle used here is made by it and outlives the call.
        unsafe {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = Instant::now();
                self.gpu(|cb| {
                    self.d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.0);
                    let pc = [base as u32, (base >> 32) as u32, out as u32, (out >> 32) as u32, words, steps];
                    let bytes: Vec<u8> = pc.iter().flat_map(|x| x.to_le_bytes()).collect();
                    self.d.cmd_push_constants(cb, p.1, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                    self.d.cmd_dispatch(cb, groups, 1, 1);
                });
                best = best.min(t.elapsed().as_secs_f64());
            }
            best
        }
    }
}

const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::TRANSFER_SRC.as_raw() | vk::BufferUsageFlags::TRANSFER_DST.as_raw() | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw()
        | vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::UNIFORM_BUFFER.as_raw() | vk::BufferUsageFlags::VERTEX_BUFFER.as_raw()
        | vk::BufferUsageFlags::INDEX_BUFFER.as_raw() | vk::BufferUsageFlags::INDIRECT_BUFFER.as_raw());

#[test]
#[ignore = "GPU probe, prints measurements"]
fn host_import_and_read_speed() {
    // SAFETY: the probe's own device; every handle and mapping used is made here and lives to the end.
    unsafe {
        let x = dev();
        let d = &x.d;
        let mp = x.inst.get_physical_device_memory_properties(x.pd);
        // What the driver says of external handle types on sparse and plain buffers.
        for (name, ht) in [("dma_buf", vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT), ("host_allocation", vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT), ("host_mapped_foreign", vk::ExternalMemoryHandleTypeFlags::HOST_MAPPED_FOREIGN_MEMORY_EXT), ("opaque_fd", vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD)] {
            for (fl, fname) in [(vk::BufferCreateFlags::empty(), "plain"), (vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY, "sparse")] {
                let mut p = vk::ExternalBufferProperties::default();
                x.inst.get_physical_device_external_buffer_properties(x.pd, &vk::PhysicalDeviceExternalBufferInfo::default().flags(fl).usage(USAGE).handle_type(ht), &mut p);
                println!("  external {name} on a {fname} buffer: features {:?} compatible {:?}", p.external_memory_properties.external_memory_features, p.external_memory_properties.compatible_handle_types);
            }
        }
        let mut cap = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(0x1_0000_0000_0000);
        let win = d.create_buffer(&vk::BufferCreateInfo::default().size(128 * GIB)
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY | vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY)
            .usage(USAGE).push_next(&mut cap), None).unwrap();
        let wda = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(win));
        println!("  window da {wda:#x}, requirements {:?}", d.get_buffer_memory_requirements(win));
        // As umem's windows: the chunks' handle type declared.
        let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let hwin = d.create_buffer(&vk::BufferCreateInfo::default().size(128 * GIB)
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY).usage(USAGE).push_next(&mut ext), None).unwrap();
        println!("  window declaring host_allocation: requirements {:?}", d.get_buffer_memory_requirements(hwin));
        d.destroy_buffer(hwin, None);
        const LEN: u64 = 128 * MIB;
        // out buffer: plain host-visible cached
        let ob = d.create_buffer(&vk::BufferCreateInfo::default().size(MIB).usage(USAGE), None).unwrap();
        let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let om = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(MIB).memory_type_index(3).push_next(&mut fl), None).unwrap();
        d.bind_buffer_memory(ob, om, 0).unwrap();
        let out = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(ob));
        // staging with the chase chain
        let sb = d.create_buffer(&vk::BufferCreateInfo::default().size(LEN).usage(USAGE), None).unwrap();
        let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let sm = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(LEN).memory_type_index(3).push_next(&mut fl), None).unwrap();
        d.bind_buffer_memory(sb, sm, 0).unwrap();
        let sp = d.map_memory(sm, 0, LEN, vk::MemoryMapFlags::empty()).unwrap() as usize;
        let lines = (LEN / 64) as usize;
        let mut order: Vec<u32> = (0..lines as u32).collect();
        let mut r = 0x1234_5678_9abc_def0u64;
        for i in (1..lines).rev() { r ^= r << 13; r ^= r >> 7; r ^= r << 17; order.swap(i, (r % i as u64) as usize); }
        for i in 0..lines { std::ptr::write((sp + order[i] as usize * 64) as *mut u32, order[(i + 1) % lines]); }
        let (stream, chase) = (x.pipe(STREAM, "stream"), x.pipe(CHASE, "chase"));
        let measure = |name: &str, base: u64| {
            let words = (LEN / 4) as u32;
            let ts = x.run(stream, base, out, words, 0, 1024);
            let steps = 128;
            let tc = x.run(chase, base, out, words, steps, 256);
            println!("  {name:<46} stream {:7.1} GB/s   chase step {:7.1} us", LEN as f64 / ts / 1e9, tc * 1e6 / steps as f64);
        };

        // 1. device-local memory (VRAM), no CPU mapping, bound into the window
        let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let vm = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(LEN).memory_type_index(1).push_next(&mut fl), None).unwrap();
        let at1 = 4 * GIB;
        println!("  bind VRAM into window: {:?}", x.bind(win, at1, vm, 0, LEN));
        x.gpu(|cb| d.cmd_copy_buffer(cb, sb, win, &[vk::BufferCopy { src_offset: 0, dst_offset: at1, size: LEN }]));
        measure("VRAM (type 1) through the window", wda + at1);

        // 2. the staging buffer itself (plain cached system memory, not sparse)
        measure("system RAM, plain buffer (type 3)", d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(sb)));

        // 3. system RAM (type 3) exported as dma-buf, bound into the window
        let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut exp = vk::ExportMemoryAllocateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let gm = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(LEN).memory_type_index(3).push_next(&mut exp).push_next(&mut fl), None).unwrap();
        let at3 = 8 * GIB;
        println!("  bind dma-buf system RAM into window: {:?}", x.bind(win, at3, gm, 0, LEN));
        x.gpu(|cb| d.cmd_copy_buffer(cb, sb, win, &[vk::BufferCopy { src_offset: 0, dst_offset: at3, size: LEN }]));
        measure("system RAM (type 3, dma-buf) through the window", wda + at3);

        // 4. our own pages (memfd), imported by host pointer, bound into the window
        let hx = ash::ext::external_memory_host::Device::new(&x.inst, d);
        let fd = libc::memfd_create(c"umem-probe".as_ptr(), libc::MFD_CLOEXEC);
        assert!(fd >= 0 && libc::ftruncate(fd, LEN as i64) == 0);
        let hp = libc::mmap(std::ptr::null_mut(), LEN as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
        assert!(hp != libc::MAP_FAILED);
        for (hname, ht) in [("host_allocation", vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT), ("host_mapped_foreign", vk::ExternalMemoryHandleTypeFlags::HOST_MAPPED_FOREIGN_MEMORY_EXT)] {
            let mut hprops = vk::MemoryHostPointerPropertiesEXT::default();
            let pr = (hx.fp().get_memory_host_pointer_properties_ext)(d.handle(), ht, hp, &mut hprops).result();
            println!("  memfd pages as {hname}: {pr:?} memory types {:#x}", hprops.memory_type_bits);
            if pr.is_err() || hprops.memory_type_bits == 0 { continue; }
            for ty in (0..mp.memory_type_count).filter(|t| hprops.memory_type_bits & (1 << t) != 0) {
                let mut imp = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(ht).host_pointer(hp);
                let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                let t = Instant::now();
                let hm = match d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(LEN).memory_type_index(ty).push_next(&mut imp).push_next(&mut fl), None) {
                    Ok(m) => m,
                    Err(e) => { println!("    import as type {ty}: {e:?}"); continue; }
                };
                let import_ms = t.elapsed().as_secs_f64() * 1e3;
                let at4 = 12 * GIB + ty as u64 * GIB;
                let b = x.bind(win, at4, hm, 0, LEN);
                println!("    import as type {ty}: ok in {import_ms:.2} ms; bind into window: {b:?}");
                if b.is_err() { d.free_memory(hm, None); continue; }
                std::ptr::copy_nonoverlapping(sp as *const u8, hp as *mut u8, LEN as usize);
                measure(&format!("our pages ({hname}, type {ty}) through the window"), wda + at4);
                // CPU alias of the same pages at a 4 KiB file offset; GPU write through the window seen there, and back
                let alias = libc::mmap(std::ptr::null_mut(), 8192, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 4096) as usize;
                x.gpu(|cb| d.cmd_fill_buffer(cb, win, at4 + 4096, 4096, 0xfeed_beef));
                let seen = std::ptr::read_volatile(alias as *const u32) == 0xfeed_beef;
                std::ptr::write_volatile((alias + 4096) as *mut u32, 0x1357_9bdf);
                x.gpu(|cb| d.cmd_copy_buffer(cb, win, ob, &[vk::BufferCopy { src_offset: at4 + 8192, dst_offset: 0, size: 4096 }]));
                let op = d.map_memory(om, 0, MIB, vk::MemoryMapFlags::empty()).unwrap() as usize;
                let back = std::ptr::read_volatile(op as *const u32) == 0x1357_9bdf;
                d.unmap_memory(om);
                // a second view of the pages (64 KiB) elsewhere in the window, and timing of binds
                let v2 = x.bind(win, at4 + 512 * MIB, hm, 64 * KIB, 64 * KIB);
                x.gpu(|cb| d.cmd_fill_buffer(cb, win, at4 + 512 * MIB, 4096, 0x2468_ace0));
                let seen2 = std::ptr::read_volatile((hp as usize + 65536) as *const u32) == 0x2468_ace0;
                println!("    GPU fill seen through a 4 KiB-offset CPU alias: {seen}; CPU write through it seen by GPU: {back}; second window view {v2:?} seen: {seen2}");
                libc::munmap(alias as *mut _, 8192);
                let n = 200u64;
                let t = Instant::now();
                for i in 0..n { x.bind(win, at4 + 768 * MIB, hm, (i % 32) * 64 * KIB, 64 * KIB).unwrap(); }
                println!("    64 KiB bind + wait: {:.0} us; ", t.elapsed().as_secs_f64() * 1e6 / n as f64);
                // many binds in one call
                let binds: Vec<vk::SparseMemoryBind> = (0..1024u64).map(|i| vk::SparseMemoryBind { resource_offset: at4 + 800 * MIB + i * 64 * KIB, size: 64 * KIB, memory: hm, memory_offset: ((i * 7) % 1024) * 64 * KIB, flags: vk::SparseMemoryBindFlags::empty() }).collect();
                let bi = [vk::SparseBufferMemoryBindInfo::default().buffer(win).binds(&binds)];
                let info = [vk::BindSparseInfo::default().buffer_binds(&bi)];
                let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
                let t = Instant::now();
                let r = d.queue_bind_sparse(x.q, &info, fence);
                d.wait_for_fences(&[fence], true, u64::MAX).unwrap();
                println!("    1024 scattered 64 KiB binds in one call: {r:?} {:.0} us ({:.1} us a bind)", t.elapsed().as_secs_f64() * 1e6, t.elapsed().as_secs_f64() * 1e6 / 1024.0);
                d.destroy_fence(fence, None);
                d.device_wait_idle().unwrap();
                x.bind(win, at4, vk::DeviceMemory::null(), 0, 2 * GIB - 64 * KIB).unwrap();
                d.free_memory(hm, None);
            }
        }
        d.device_wait_idle().unwrap();
    }
}
