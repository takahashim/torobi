//! The one GPU this process computes on: its device and queue, the pool
//! its buffers come from, the kernels compiled so far, and the command
//! encoder dispatches are recorded into until something has to be read.
//!
//! Recording is eager and submission lazy: a prim records its dispatches
//! and returns; `submit` sends what has accumulated, and `wait` is what a
//! download or a `sync` does. wgpu puts the barriers between dependent
//! dispatches of one pass, so a pass may hold a whole step.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{bail, Context, Result};

use super::pool::{Pool, Slab};

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    pub limits: wgpu::Limits,
    /// Whether the device runs 16 × 16 × 16 f16 → f32 cooperative matrices
    /// (and so the GEMM of `wgsl::matmul_coop`).
    pub coop: bool,
    pub pool: Arc<Pool>,
    kernels: Mutex<HashMap<String, Arc<Kernel>>>,
    state: Mutex<State>,
    /// What the device reported asynchronously: a validation failure, an
    /// allocation that failed. Read at `wait`, where it becomes an error.
    fault: Arc<Mutex<Option<String>>>,
    timing: Option<Timing>,
}

/// A compiled compute pipeline and the layout its bind groups follow:
/// `inputs` read-only storage buffers, then the output, then `meta`.
pub struct Kernel {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    pub inputs: usize,
    name: String,
}

/// `TOROBI_WGPU_TRACE`: `1` prints every dispatch (kernel, grid, the head
/// of its meta) to stderr; `sync` also waits for each one, so a kernel
/// that hangs or faults the device is the last line printed; `gpu` times
/// each one on the device's own clock (`TIMESTAMP_QUERY`, a pass per
/// dispatch, read back once per submit), which is the honest breakdown:
/// `sync` adds a round trip to every dispatch and doubles a step.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Trace {
    Print,
    Sync,
    Gpu,
}

fn trace() -> Option<Trace> {
    static TRACE: OnceLock<Option<Trace>> = OnceLock::new();
    *TRACE.get_or_init(
        || match std::env::var("TOROBI_WGPU_TRACE").ok().as_deref() {
            None | Some("") | Some("0") => None,
            Some("sync") => Some(Trace::Sync),
            Some("gpu") => Some(Trace::Gpu),
            Some(_) => Some(Trace::Print),
        },
    )
}

/// The device-side clock for `TOROBI_WGPU_TRACE=gpu`: two timestamps per
/// dispatch of a submit, resolved into `resolve`, copied to `staging` and
/// read after the submit.
struct Timing {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    staging: wgpu::Buffer,
    /// Nanoseconds per tick.
    period: f32,
}

#[derive(Default)]
struct State {
    encoder: Option<wgpu::CommandEncoder>,
    pass: Option<wgpu::ComputePass<'static>>,
    dispatches: usize,
    /// The bytes of the buffers the recorded dispatches bind.
    bytes: u64,
    /// Buffers a recorded dispatch reads that nothing else holds (the
    /// `meta` of each): alive until the recording is submitted.
    held: Vec<Slab>,
    /// One line per timed dispatch of this submit (`TOROBI_WGPU_TRACE=gpu`).
    timed: Vec<String>,
}

/// How many workgroups a dispatch wants.
pub enum Launch {
    /// One thread each, 256 to a workgroup.
    Threads(usize),
    /// One workgroup each.
    Groups(usize),
    /// Exactly these.
    Grid(u32, u32, u32),
}

/// Dispatches recorded before the encoder is submitted on its own, so
/// what it holds (the `meta` buffers) stays bounded.
const DISPATCHES_PER_SUBMIT: usize = 512;

/// How many bytes the dispatches of one submission may touch before it is
/// sent. The kernel driver gives a submission about ten seconds before it
/// declares the GPU hung and resets it (amdgpu's ring timeout), and 512
/// dispatches over a 0.5 GB embedding gradient are more than that on an
/// integrated GPU. A gigabyte is tens of milliseconds of traffic: far
/// under the timeout, and far over the cost of a submit.
const BYTES_PER_SUBMIT: u64 = 1 << 30;

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Which adapters `TOROBI_SOFTWARE_GPU` admits: unset, hardware only;
/// `1`, a software one too (CI's lavapipe); `only`, a software one first.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Software {
    Refused,
    Allowed,
    Preferred,
}

fn software_policy() -> Software {
    match std::env::var("TOROBI_SOFTWARE_GPU").as_deref() {
        Ok("only") => Software::Preferred,
        Ok("1") | Ok("true") | Ok("yes") => Software::Allowed,
        _ => Software::Refused,
    }
}

fn rank(kind: wgpu::DeviceType, policy: Software) -> i32 {
    use wgpu::DeviceType::*;
    match (kind, policy) {
        (Cpu, Software::Preferred) => 10,
        (Cpu, Software::Allowed) => 0,
        (Cpu, Software::Refused) => -1,
        (DiscreteGpu, _) => 3,
        (IntegratedGpu, _) => 2,
        (VirtualGpu, _) => 1,
        (Other, _) => 1,
    }
}

impl Gpu {
    /// Opens the platform's GPU: Vulkan here, Metal on macOS.
    pub fn open() -> Result<Arc<Gpu>> {
        let backends = if cfg!(target_os = "macos") {
            wgpu::Backends::METAL
        } else {
            wgpu::Backends::VULKAN
        };
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let policy = software_policy();
        let adapters = pollster::block_on(instance.enumerate_adapters(backends));
        let adapter = adapters
            .into_iter()
            .map(|a| (rank(a.get_info().device_type, policy), a))
            .filter(|(r, _)| *r >= 0)
            .max_by_key(|(r, _)| *r)
            .map(|(_, a)| a)
            .with_context(|| {
                let hint = if cfg!(target_os = "linux") {
                    " Check that a Vulkan driver is installed and that this user may open the \
                     render device (the `render` group). TOROBI_SOFTWARE_GPU=1 admits a software \
                     renderer (lavapipe)."
                } else {
                    ""
                };
                format!("no {backends:?} GPU found.{hint}")
            })?;
        let info = adapter.get_info();
        let adapter_limits = adapter.limits();
        let limits = wgpu::Limits {
            max_buffer_size: adapter_limits.max_buffer_size,
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
            max_storage_buffers_per_shader_stage: 8,
            max_compute_workgroup_storage_size: adapter_limits
                .max_compute_workgroup_storage_size
                .min(65536),
            ..wgpu::Limits::default()
        };
        // Matrix cores, where the adapter has them: 16 × 16 × 16 cooperative
        // matrices of f16 accumulating in f32, and the subgroups they run
        // on. Asked for only when all of it is there, so lavapipe (no
        // cooperative matrices) and a GPU without f16 open as before.
        let wanted = wgpu::Features::SHADER_F16
            | wgpu::Features::SUBGROUP
            | wgpu::Features::SUBGROUP_BARRIER
            | wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
        let coop = adapter.features().contains(wanted)
            && info.subgroup_min_size >= 32
            && adapter.cooperative_matrix_properties().iter().any(|p| {
                (p.m_size, p.n_size, p.k_size) == (16, 16, 16)
                    && p.ab_type == wgpu::CooperativeScalarType::F16
                    && p.cr_type == wgpu::CooperativeScalarType::F32
            })
            && std::env::var("TOROBI_WGPU_GEMM").ok().as_deref() != Some("nocoop");
        let timed = trace() == Some(Trace::Gpu)
            && adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        if trace() == Some(Trace::Gpu) && !timed {
            eprintln!("torobi: this device has no timestamp queries; TOROBI_WGPU_TRACE=gpu prints without times");
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("torobi"),
            required_features: {
                let mut features = if coop { wanted } else { wgpu::Features::empty() };
                if timed {
                    features |= wgpu::Features::TIMESTAMP_QUERY;
                }
                features
            },
            required_limits: limits.clone(),
            // SAFETY: the one experimental feature asked for is the cooperative
            // matrix, whose kernel is held against the f32 GEMM and the host
            // in the tests (`the_cooperative_gemm_agrees_with_the_f32_one`).
            experimental_features: if coop {
                unsafe { wgpu::ExperimentalFeatures::enabled() }
            } else {
                wgpu::ExperimentalFeatures::disabled()
            },
            ..Default::default()
        }))
        .with_context(|| format!("opening {} ({:?})", info.name, info.backend))?;
        let fault: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let sink = Arc::clone(&fault);
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            let mut slot = sink.lock().expect("the fault slot is not poisoned");
            if slot.is_none() {
                *slot = Some(format!("{error}"));
            }
        }));
        let pool = Pool::new(device.clone(), limits.max_buffer_size);
        // The cap a fresh process has, as MLX gives one: a share of the
        // memory the device draws on. Vulkan does not say how much that is
        // for a GPU; on the unified-memory machines this backend is for
        // (docs/wgpu.md 2) it is the host's, so 0.8 of that, which is what
        // MLX's CPU allocator takes as well. `Torobi::Memory.limit=` moves it.
        pool.set_limit(physical_memory().map_or(0, |bytes| bytes / 5 * 4));
        let timing = timed.then(|| {
            let queries = 2 * DISPATCHES_PER_SUBMIT as u32;
            Timing {
                set: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("trace"),
                    ty: wgpu::QueryType::Timestamp,
                    count: queries,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("trace resolve"),
                    size: 8 * queries as u64,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                staging: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("trace staging"),
                    size: 8 * queries as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                period: queue.get_timestamp_period(),
            }
        });
        Ok(Arc::new(Gpu {
            device,
            queue,
            info,
            limits,
            coop,
            pool,
            kernels: Mutex::new(HashMap::new()),
            state: Mutex::new(State::default()),
            fault,
            timing,
        }))
    }

    /// `Vulkan: AMD Radeon 780M Graphics (RADV PHOENIX)`, and the like.
    pub fn describe(&self) -> String {
        format!("{:?}: {}", self.info.backend, self.info.name)
    }

    /// The kernel named `name`, compiled from `source()` the first time.
    pub fn kernel(
        &self,
        name: &str,
        inputs: usize,
        source: impl FnOnce() -> Result<String>,
    ) -> Result<Arc<Kernel>> {
        if let Some(kernel) = self
            .kernels
            .lock()
            .expect("the kernel table is not poisoned")
            .get(name)
        {
            return Ok(Arc::clone(kernel));
        }
        let src = source()?;
        let kernel = Arc::new(self.compile(name, inputs, &src)?);
        self.kernels
            .lock()
            .expect("the kernel table is not poisoned")
            .insert(name.to_string(), Arc::clone(&kernel));
        Ok(kernel)
    }

    fn compile(&self, name: &str, inputs: usize, src: &str) -> Result<Kernel> {
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
        let mut entries: Vec<_> = (0..inputs as u32).map(|b| storage_entry(b, true)).collect();
        entries.push(storage_entry(inputs as u32, false));
        entries.push(storage_entry(inputs as u32 + 1, true));
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(name),
                entries: &entries,
            });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(name),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        if let Some(error) = pollster::block_on(scope.pop()) {
            let numbered: Vec<String> = src
                .lines()
                .enumerate()
                .map(|(i, line)| format!("{:4} {line}", i + 1))
                .collect();
            bail!(
                "kernel {name} did not compile: {error}\n{}",
                numbered.join("\n")
            );
        }
        Ok(Kernel {
            pipeline,
            layout,
            inputs,
            name: name.to_string(),
        })
    }

    /// Records one dispatch of `kernel` over `inputs`, writing `out`, with
    /// `meta` as its numbers.
    pub fn dispatch(
        &self,
        kernel: &Kernel,
        inputs: &[&wgpu::Buffer],
        out: &wgpu::Buffer,
        meta: &[u32],
        launch: Launch,
    ) -> Result<()> {
        if inputs.len() != kernel.inputs {
            bail!(
                "a kernel of {} inputs was given {}",
                kernel.inputs,
                inputs.len()
            );
        }
        let (x, y, z) = match launch {
            Launch::Threads(n) => split(n.div_ceil(256)),
            Launch::Groups(n) => split(n),
            Launch::Grid(x, y, z) => (x, y, z),
        };
        if x == 0 || y == 0 || z == 0 {
            return Ok(());
        }
        let cap = self.limits.max_compute_workgroups_per_dimension;
        if x > cap || y > cap || z > cap {
            bail!("a dispatch of {x} × {y} × {z} workgroups is more than this device runs ({cap} per dimension)");
        }
        let meta_slab = self.take((meta.len() * 4) as u64)?;
        self.queue
            .write_buffer(meta_slab.buffer(), 0, &super::host::bytes_of(meta));
        let mut entries: Vec<wgpu::BindGroupEntry> = inputs
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: inputs.len() as u32,
            resource: out.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: inputs.len() as u32 + 1,
            resource: meta_slab.buffer().as_entire_binding(),
        });
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &kernel.layout,
            entries: &entries,
        });
        let mut state = self
            .state
            .lock()
            .expect("the encoder state is not poisoned");
        let bytes: u64 = inputs.iter().map(|b| b.size()).sum::<u64>() + out.size();
        if let Some(timing) = &self.timing {
            // A pass of its own, bracketed by two timestamps.
            state.pass = None;
            let i = state.timed.len() as u32;
            let device = &self.device;
            let encoder = state
                .encoder
                .get_or_insert_with(|| device.create_command_encoder(&Default::default()));
            let pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: &timing.set,
                    beginning_of_pass_write_index: Some(2 * i),
                    end_of_pass_write_index: Some(2 * i + 1),
                }),
            });
            state.pass = Some(pass.forget_lifetime());
            state.timed.push(format!(
                "{:6} MB {} {x}x{y}x{z} meta {:?}",
                bytes >> 20,
                kernel.name,
                &meta[..meta.len().min(8)]
            ));
        }
        if state.pass.is_none() {
            let device = &self.device;
            let encoder = state
                .encoder
                .get_or_insert_with(|| device.create_command_encoder(&Default::default()));
            let pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            state.pass = Some(pass.forget_lifetime());
        }
        let pass = state.pass.as_mut().expect("a pass was just begun");
        pass.set_pipeline(&kernel.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(x, y, z);
        state.held.push(meta_slab);
        state.dispatches += 1;
        state.bytes += bytes;
        if state.dispatches >= DISPATCHES_PER_SUBMIT || state.bytes >= BYTES_PER_SUBMIT {
            self.flush(&mut state);
        }
        if let Some(mode) = trace() {
            if mode == Trace::Sync {
                self.flush(&mut state);
                drop(state);
                let started = std::time::Instant::now();
                self.wait()?;
                eprintln!(
                    "wgpu: {:8.3} ms {:6} MB {} {x}x{y}x{z} meta {:?}",
                    started.elapsed().as_secs_f64() * 1e3,
                    bytes >> 20,
                    kernel.name,
                    &meta[..meta.len().min(8)]
                );
            } else if mode == Trace::Print || self.timing.is_none() {
                eprintln!(
                    "wgpu: {:6} MB {} {x}x{y}x{z} meta {:?}",
                    bytes >> 20,
                    kernel.name,
                    &meta[..meta.len().min(8)]
                );
            }
        }
        Ok(())
    }

    /// The encoder, with any open pass ended: for the copy and clear
    /// commands, which are not dispatches.
    fn with_encoder(&self, f: impl FnOnce(&mut wgpu::CommandEncoder)) {
        let mut state = self
            .state
            .lock()
            .expect("the encoder state is not poisoned");
        state.pass = None;
        let device = &self.device;
        let encoder = state
            .encoder
            .get_or_insert_with(|| device.create_command_encoder(&Default::default()));
        f(encoder);
    }

    pub fn clear(&self, buffer: &wgpu::Buffer) {
        self.with_encoder(|encoder| encoder.clear_buffer(buffer, 0, None));
    }

    pub fn copy(&self, src: &wgpu::Buffer, dst: &wgpu::Buffer, bytes: u64) {
        self.with_encoder(|encoder| encoder.copy_buffer_to_buffer(src, 0, dst, 0, bytes));
    }

    /// Writes `bytes` into a buffer nothing recorded so far reads (one
    /// just taken from the pool): the write lands before the next submit.
    pub fn write(&self, buffer: &wgpu::Buffer, bytes: &[u8]) {
        self.queue.write_buffer(buffer, 0, bytes);
    }

    fn flush(&self, state: &mut State) {
        state.pass = None;
        let timed = state.timed.len() as u32;
        if let (Some(timing), true) = (&self.timing, timed > 0) {
            let encoder = state.encoder.as_mut().expect("timed dispatches were recorded");
            encoder.resolve_query_set(&timing.set, 0..2 * timed, &timing.resolve, 0);
            encoder.copy_buffer_to_buffer(&timing.resolve, 0, &timing.staging, 0, 16 * timed as u64);
        }
        if let Some(encoder) = state.encoder.take() {
            self.queue.submit([encoder.finish()]);
        }
        state.held.clear();
        state.dispatches = 0;
        state.bytes = 0;
        self.pool.release_pending();
        if let (Some(timing), true) = (&self.timing, timed > 0) {
            // Read the clock once per submit, after it has run.
            let size = 16 * timed as u64;
            timing.staging.map_async(wgpu::MapMode::Read, ..size, |_| {});
            if self.device.poll(wgpu::PollType::wait_indefinitely()).is_ok() {
                if let Ok(range) = timing.staging.get_mapped_range(..size) {
                    let ticks: Vec<u64> = range
                        .chunks_exact(8)
                        .map(|c| u64::from_le_bytes(c.try_into().expect("8 bytes")))
                        .collect();
                    for (i, line) in state.timed.iter().enumerate() {
                        let ns = ticks[2 * i + 1].saturating_sub(ticks[2 * i]) as f64 * timing.period as f64;
                        eprintln!("wgpu: {:8.3} ms {line}", ns / 1e6);
                    }
                }
                timing.staging.unmap();
            }
            state.timed.clear();
        }
    }

    /// A buffer from the pool. At the limit, with buffers freed since the
    /// last submit in the way, this sends what is recorded and waits, so
    /// that those go back to the driver and the request fits (pool.rs).
    /// Not to be called with the encoder state locked: `wait` takes it.
    pub fn take(&self, bytes: u64) -> Result<Slab> {
        self.pool.take(bytes, || self.wait())
    }

    /// Sends what has been recorded.
    pub fn submit(&self) {
        let mut state = self
            .state
            .lock()
            .expect("the encoder state is not poisoned");
        self.flush(&mut state);
    }

    /// Sends what has been recorded and waits for all of it.
    pub fn wait(&self) -> Result<()> {
        self.submit();
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("waiting for the GPU: {e}"))?;
        self.check()
    }

    /// Whether the device has reported a fault since the last check.
    pub fn check(&self) -> Result<()> {
        let fault = self
            .fault
            .lock()
            .expect("the fault slot is not poisoned")
            .take();
        match fault {
            Some(what) => bail!("the GPU reported: {what}"),
            None => Ok(()),
        }
    }

    /// The first `bytes` of `buffer`, after everything recorded has run.
    pub fn read(&self, buffer: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>> {
        if bytes == 0 {
            self.wait()?;
            return Ok(Vec::new());
        }
        let size = bytes.next_multiple_of(4);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.copy(buffer, &staging, size);
        self.submit();
        staging.map_async(wgpu::MapMode::Read, ..size, |r| {
            if let Err(e) = r {
                eprintln!("torobi: mapping a readback buffer failed: {e}");
            }
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow::anyhow!("waiting for the GPU: {e}"))?;
        self.check()?;
        let out = staging
            .get_mapped_range(..size)
            .map_err(|e| anyhow::anyhow!("reading back: {e}"))?
            .to_vec();
        staging.unmap();
        Ok(out[..bytes as usize].to_vec())
    }
}

/// `groups` workgroups over two dispatch dimensions, since one is capped
/// at 65535; the kernels number them `wg.y * nw.x + wg.x`.
fn split(groups: usize) -> (u32, u32, u32) {
    if groups == 0 {
        return (0, 0, 0);
    }
    let x = groups.min(65535);
    let y = groups.div_ceil(x);
    (x as u32, y as u32, 1)
}

impl std::fmt::Debug for Gpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Gpu({})", self.describe())
    }
}

/// The host's physical memory in bytes, if the platform says.
fn physical_memory() -> Option<usize> {
    // SAFETY: sysconf reads a system constant and touches nothing of ours.
    let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
    let page = unsafe { libc::sysconf(libc::_SC_PAGE_SIZE) };
    (pages > 0 && page > 0).then(|| pages as usize * page as usize)
}
