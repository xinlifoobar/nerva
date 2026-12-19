//! The CUDA device the GPU kernels run on.
//!
//! This is the plumbing the kernels sit on: opening a device, reporting what
//! it is, and compiling a kernel source into a callable function. Kernels
//! compile at run time with NVRTC rather than from `build.rs`, so no `nvcc`
//! has to run during the build; see `docs/inference.md` for why.
//!
//! Everything here needs the `cuda` feature, which is off by default. The
//! kernels themselves live in the submodules, one per block of the model.

pub mod lm_head;

use std::fmt;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaStream};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

use crate::error::{Error, Result};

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

/// One CUDA device, its context and the stream work is queued on.
///
/// Cheap to clone-by-`Arc` internally but not `Clone` itself: a model holds
/// one of these, and sharing it would hide which code queues onto the stream.
pub struct Cuda {
    context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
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
        Ok(Self { context, stream })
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
        let (major, minor) = self.compute_capability()?;
        let opts = CompileOptions {
            // `CompileOptions::arch` is a `&'static str`, so the architecture
            // goes through the free-form list instead; cudarc spells the
            // flag the same way.
            options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(source, opts).map_err(err)?;
        let module = self.context.load_module(ptx).map_err(err)?;
        module.load_function(name).map_err(err)
    }

    /// [`function`](Cuda::function) with [`COMMON`]'s device-side helpers
    /// prepended, which is how every kernel in this module is loaded.
    ///
    /// NVRTC compiles one source string and cudarc does not expose its
    /// in-memory headers, so sharing helpers between kernels is string
    /// composition rather than `#include`. A kernel's own source therefore
    /// never declares `nerva_f16_to_f32` or `nerva_block_reduce_sum`; it just
    /// calls them.
    pub fn kernel(&self, source: &str, name: &str) -> Result<CudaFunction> {
        self.function(&format!("{COMMON}\n{source}"), name)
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
