//! The CUDA device the GPU kernels run on.
//!
//! This is the plumbing the kernels sit on: opening a device, reporting what
//! it is, and compiling a kernel source into a callable function. Kernels
//! compile at run time with NVRTC rather than from `build.rs`, so no `nvcc`
//! has to run during the build; see `docs/inference.md` for why.
//!
//! Everything here needs the `cuda` feature, which is off by default. The
//! kernels themselves live in the submodules, one per block of the model.

pub mod attention;
pub mod elementwise;
pub mod embed;
pub mod matvec;
pub mod qk_norm_rope;
pub mod quantize;
pub mod rms_norm;

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

use crate::error::{Error, Result};

/// Most threads a kernel may be launched with, and the size a kernel declares
/// its reduction scratch at.
///
/// `NERVA_MAX_BLOCK` in `kernels/common.cu` must hold the same value: a kernel
/// sizes `__shared__ float red[NERVA_MAX_BLOCK]` from it while the launch
/// width comes from here. `nerva_block_reduce_sum` halves the block each
/// round, so a launch uses a power of two no larger than this.
pub(super) const MAX_BLOCK: u32 = 256;

/// Threads to give a block with `work_items` independent pieces of work: the
/// smallest power of two that covers them, one warp at least and
/// [`MAX_BLOCK`] at most.
///
/// A thread handles one item per round, so launching more threads than there
/// are items leaves them with nothing to do and still pays for their rounds of
/// the fold — a fixed 256 once cost about 7% of decode at hidden 1024. The
/// floor of one warp is because below it the rest of the warp is idle anyway.
///
/// Every kernel here reduces within a block, so every one of them needs this;
/// only what counts as an item differs. For [`matvec`] it is a quantised block
/// of a row, for [`qk_norm_rope`] a rotated pair, for [`attention`] an output
/// element of a head.
pub(super) fn block_threads(work_items: usize) -> u32 {
    let want = u32::try_from(work_items).unwrap_or(MAX_BLOCK);
    want.next_power_of_two().clamp(32, MAX_BLOCK)
}

/// Device-side helpers prepended to every kernel by [`Cuda::kernel`].
///
/// A `const` rather than a file read at run time, so the binary stays
/// self-contained; `include_str!` makes rustc rebuild when the `.cu` changes.
const COMMON: &str = include_str!("cuda/kernels/common.cu");

/// Wraps a driver or NVRTC failure as [`Error::Cuda`]. Only the message is
/// kept, so cudarc's error types stay out of this crate's public API, as the
/// tokenizer's and the chat template's do.
fn err(e: impl fmt::Display) -> Error {
    Error::Cuda(e.to_string())
}

/// Compiled modules by the address and length of the source they came from.
/// See [`Cuda::compiled`], which is the only one of these.
type Compiled = HashMap<(usize, usize), Arc<CudaModule>>;

/// One CUDA device, its context and the stream work is queued on.
///
/// Cheap to clone-by-`Arc` internally but not `Clone` itself: a model holds
/// one of these, and sharing it would hide which code queues onto the stream.
pub struct Cuda {
    context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    /// Modules already compiled on this device, so each source is compiled
    /// once however many operators and entry points use it.
    ///
    /// One NVRTC compile measured **40.2 ms** here, and a model has one
    /// operator per weight matrix: Qwen3-4B `Q4_0` has 253 of them, which
    /// without this is **10.2 seconds** of load time spent compiling the same
    /// two kernels over and over.
    ///
    /// The unit is the module, not the function: `elementwise.cu` holds `add`
    /// and `swiglu`, and keying on the entry point compiled it once for each.
    /// Pulling a second function out of a loaded module is
    /// [`CudaModule::load_function`], a symbol lookup, so the compile is what
    /// is worth caching and the function is not.
    ///
    /// Keyed by the source's address and length rather than its text: a
    /// pointer comparison costs nothing where hashing kilobytes of CUDA C
    /// would not, the length is there because a pointer alone cannot tell a
    /// source from a prefix of it, and `&'static str` is what makes the
    /// address a stable identity rather than a dangling one. Every caller's
    /// source is already a literal or an `include_str!`.
    compiled: Mutex<Compiled>,
}

impl Cuda {
    /// Opens CUDA device `ordinal` and takes its default stream.
    ///
    /// The ordinal is the caller's choice: cudarc needs one, and a machine
    /// can have more than one GPU, so this does not pick for them.
    ///
    /// Fails if no driver can be loaded (the library is absent, or too old)
    /// or if the machine has no device at `ordinal`.
    pub fn new(ordinal: usize) -> Result<Self> {
        let context = CudaContext::new(ordinal).map_err(err)?;
        let stream = context.default_stream();
        Ok(Self {
            context,
            stream,
            compiled: Mutex::new(Compiled::new()),
        })
    }

    /// The device's name as the driver reports it, e.g.
    /// `NVIDIA GeForce RTX 4050 Laptop GPU`.
    pub fn name(&self) -> Result<String> {
        self.context.name().map_err(err)
    }

    /// The device's compute capability as `(major, minor)`. The kernels
    /// target sm_80 and later.
    pub fn compute_capability(&self) -> Result<(i32, i32)> {
        self.context.compute_capability().map_err(err)
    }

    /// Free and total device memory in bytes, in that order. What the VRAM
    /// tier has to fit in.
    pub fn memory(&self) -> Result<(usize, usize)> {
        self.context.mem_get_info().map_err(err)
    }

    /// Peak memory bandwidth in bytes per second, with the memory clock in
    /// kHz and the bus width in bits it was derived from.
    ///
    /// `bytes/s = clock_khz · 1000 · 2 · bus_bits / 8` — the factor of two
    /// because GDDR transfers on both clock edges, which is the same formula
    /// CUDA's own `deviceQuery` sample prints.
    ///
    /// This exists because every roofline figure in
    /// `docs/inference-profiling.md` scales with this number, and until now it
    /// came from a third-party spec database rather than from the device. A
    /// measured kernel is only "at the memory roof" relative to a roof worth
    /// trusting.
    pub fn peak_bandwidth(&self) -> Result<(u32, u32, f64)> {
        let attr = |a| self.context.attribute(a).map_err(err);
        let khz = attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)?;
        let bits = attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)?;
        let (khz, bits) = (khz.unsigned_abs(), bits.unsigned_abs());
        let bytes = f64::from(khz) * 1e3 * 2.0 * f64::from(bits) / 8.0;
        Ok((khz, bits, bytes))
    }

    /// Compiles CUDA C `source` with NVRTC and loads the `__global__`
    /// function called `name` from it.
    ///
    /// The PTX is generated for this device's own compute capability.
    /// NVRTC's default is `compute_52`, two generations below what the
    /// kernels need: under it `__dp4a` and the bf16 intrinsics do not even
    /// compile, and the driver has to raise the PTX at module load. Asking
    /// the device rather than taking an argument keeps the caller from
    /// having to know what card it is on, and keeps a wrong answer from
    /// being possible.
    ///
    /// The returned function keeps the loaded module alive, so the caller
    /// only has to hold on to the function.
    pub fn function(&self, source: &str, name: &str) -> Result<CudaFunction> {
        self.load(source)?.load_function(name).map_err(err)
    }

    /// Compiles `source` and loads it as a module. See
    /// [`function`](Cuda::function) for what the compile options are for.
    fn load(&self, source: &str) -> Result<Arc<CudaModule>> {
        let (major, minor) = self.compute_capability()?;
        let opts = CompileOptions {
            // `CompileOptions::arch` is a `&'static str`, so the architecture
            // goes through the free-form list instead; cudarc spells the
            // flag the same way.
            options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(source, opts).map_err(err)?;
        self.context.load_module(ptx).map_err(err)
    }

    /// [`function`](Cuda::function) with [`COMMON`]'s device-side helpers
    /// prepended, which is how every kernel in this module is loaded.
    ///
    /// NVRTC compiles one source string and cudarc does not expose its
    /// in-memory headers, so sharing helpers between kernels is string
    /// composition rather than `#include`. A kernel's own source therefore
    /// never declares `nerva_f16_to_f32` or `nerva_block_reduce_sum`; it just
    /// calls them.
    ///
    /// Compiles `source` once and takes `name` out of the loaded module; see
    /// [`compiled`](Cuda::compiled).
    pub fn kernel(&self, source: &'static str, name: &str) -> Result<CudaFunction> {
        let key = (source.as_ptr() as usize, source.len());
        if let Some(hit) = self.lock_compiled()?.get(&key).cloned() {
            return hit.load_function(name).map_err(err);
        }
        // Compiled outside the lock: NVRTC takes tens of milliseconds, and
        // holding the lock across it would serialise every other operator's
        // construction behind one compile. Two threads missing at once both
        // compile and the second insert wins, which costs one wasted compile
        // and is still correct -- a module each thread loaded is as valid as
        // the other, and the functions they hand out keep their own alive.
        let module = self.load(&format!("{COMMON}\n{source}"))?;
        self.lock_compiled()?.insert(key, Arc::clone(&module));
        module.load_function(name).map_err(err)
    }

    /// The compile cache, or an error if a thread panicked while holding it.
    fn lock_compiled(&self) -> Result<MutexGuard<'_, Compiled>> {
        self.compiled
            .lock()
            .map_err(|_| Error::Cuda("the kernel cache is poisoned".into()))
    }

    /// The stream kernels are launched on and memory is copied over.
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The smallest kernel that still proves NVRTC ran and the module
    /// loaded: it is compiled and looked up, not launched.
    const NOOP: &str = r#"extern "C" __global__ void noop(float *out) { *out = 1.0f; }"#;

    /// Needs a real GPU and driver, so it is ignored like the real-model
    /// tests. Run it with
    /// `cargo test -p inference --features cuda -- --ignored`.
    /// A launch is never wider than the work, never narrower than a warp,
    /// and never wider than the scratch the kernels declare.
    #[test]
    fn block_threads_covers_the_work_without_idle_lanes() {
        // Below a warp the rest of the warp is idle regardless.
        assert_eq!(block_threads(1), 32);
        assert_eq!(block_threads(32), 32);
        // Rounded up to a power of two, because the fold halves the block.
        assert_eq!(block_threads(33), 64);
        assert_eq!(block_threads(64), 64);
        assert_eq!(block_threads(80), 128);
        // Capped, including where the count does not fit in a `u32` at all.
        assert_eq!(block_threads(257), MAX_BLOCK);
        assert_eq!(block_threads(usize::MAX), MAX_BLOCK);
    }

    /// Compiled once, however many callers ask for it.
    ///
    /// This is the whole point of the cache: an operator is created per weight
    /// matrix, and a 253-matrix model would otherwise pay 253 NVRTC compiles
    /// of the same two kernels.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn compiles_a_kernel_once_however_many_callers() {
        const K: &str = "extern \"C\" __global__ void once(float *o) { *o = 1.0f; }";
        let cuda = Cuda::new(0).expect("device 0");
        let first = cuda.kernel(K, "once").expect("first");
        let again = cuda.kernel(K, "once").expect("second");
        assert_eq!(
            cuda.lock_compiled().expect("lock").len(),
            1,
            "the second call must be a hit, not a second compile"
        );
        // Both are usable handles onto the same loaded module.
        drop((first, again));
    }

    /// Two entry points in one source share one compile.
    ///
    /// This is why the cache holds modules and not functions:
    /// `elementwise.cu` is one source with `add` and `swiglu` in it, and a
    /// cache keyed by entry point compiled it once for each.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn two_entry_points_in_one_source_share_one_compile() {
        const K: &str = "extern \"C\" __global__ void a(float *o) { *o = 1.0f; }\n\
                         extern \"C\" __global__ void b(float *o) { *o = 2.0f; }";
        let cuda = Cuda::new(0).expect("device 0");
        cuda.kernel(K, "a").expect("a");
        cuda.kernel(K, "b").expect("b");
        assert_eq!(
            cuda.lock_compiled().expect("lock").len(),
            1,
            "one source is one module, however many entry points come out of it"
        );
    }

    /// An entry point the source does not export is an error, not a panic.
    ///
    /// Worth a test because the lookup moved: it now happens on every call,
    /// including a cache hit, rather than once inside the compile.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn a_missing_entry_point_is_an_error() {
        const K: &str = "extern \"C\" __global__ void present(float *o) { *o = 1.0f; }";
        let cuda = Cuda::new(0).expect("device 0");
        cuda.kernel(K, "present").expect("present");
        // The second call hits the cache and still has to fail.
        let e = cuda.kernel(K, "absent").expect_err("absent");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");
    }

    /// Two sources exporting the same entry point are two modules.
    ///
    /// This is why the key is the source and not the entry point: keyed on the
    /// name alone, the second call here would hand back the first source's
    /// kernel.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn two_sources_with_the_same_entry_point_do_not_collide() {
        const ONE: &str = "extern \"C\" __global__ void same(float *o) { *o = 1.0f; }";
        const TWO: &str = "extern \"C\" __global__ void same(float *o) { *o = 2.0f; }";
        let cuda = Cuda::new(0).expect("device 0");
        cuda.kernel(ONE, "same").expect("one");
        cuda.kernel(TWO, "same").expect("two");
        assert_eq!(
            cuda.lock_compiled().expect("lock").len(),
            2,
            "same name, different source: two modules"
        );
    }

    /// The roofline denominator comes from the driver, not a spec sheet.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn reports_the_peak_memory_bandwidth() {
        let cuda = Cuda::new(0).expect("device 0");
        let (khz, bits, bytes) = cuda.peak_bandwidth().expect("attributes");
        assert!(khz > 0 && bits > 0, "{khz} kHz, {bits} bits");
        eprintln!(
            "{} kHz x {bits}-bit => {:.1} GB/s ({:.1} GiB/s)",
            khz,
            bytes / 1e9,
            bytes / f64::from(1u32 << 30)
        );
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn opens_a_device_and_compiles_a_kernel() {
        let cuda = Cuda::new(0).expect("device 0");
        assert!(!cuda.name().expect("name").is_empty());
        let (major, _) = cuda.compute_capability().expect("compute capability");
        assert!(
            major >= 8,
            "kernels target sm_80 and later, got sm_{major}x"
        );
        let (free, total) = cuda.memory().expect("memory");
        assert!(free <= total && total > 0);
        cuda.function(NOOP, "noop").expect("compile and load");
    }

    /// The default NVRTC target is `compute_52`, so a kernel using an
    /// instruction newer than that is the test: it compiles only because
    /// [`Cuda::function`] asks the device what it is.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn compiles_for_the_device_not_the_default_target() {
        const DP4A: &str = r#"extern "C" __global__ void d(const int *a, int *o) {
            *o = __dp4a(a[0], a[1], 0);
        }"#;
        let cuda = Cuda::new(0).expect("device 0");
        cuda.function(DP4A, "d")
            .expect("sm_61+ instruction must compile");
    }

    /// Fails if `kernel` stops prepending the shared helpers: the body below
    /// declares neither of the functions it calls.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn a_kernel_may_use_the_shared_helpers() {
        const USES_COMMON: &str = r#"extern "C" __global__ void h(const unsigned short *s, float *o) {
            __shared__ float red[NERVA_MAX_BLOCK];
            *o = nerva_block_reduce_sum(nerva_f16_to_f32(s[0]), red);
        }"#;
        let cuda = Cuda::new(0).expect("device 0");
        cuda.kernel(USES_COMMON, "h").expect("compile and load");
    }

    #[test]
    #[ignore = "needs a CUDA device"]
    fn reports_a_kernel_that_does_not_compile() {
        let cuda = Cuda::new(0).expect("device 0");
        let e = cuda.function("not cuda c", "noop").expect_err("must fail");
        assert!(matches!(e, Error::Cuda(_)), "{e:?}");
    }
}
