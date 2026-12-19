//! Where an operator runs, and how its weight gets there.
//!
//! An operator that can run on a device holds a [`Placement`] rather than one
//! `Option` per backend. The difference is not cosmetic. Two `Option`s make
//! four states of which three are legal, and `N` of them make `2^N` of which
//! `N + 1` are: both `Some` at once is a state nothing forbids and nothing
//! handles, resolved in practice by whichever `if let` happens to come first.
//! A sum type has exactly the legal states, costs one field however many
//! backends there are, and makes `match` exhaustiveness name every site a new
//! backend has to be handled at.
//!
//! The matching question — can the host and CUDA paths sit behind one trait? —
//! is answered in `docs/inference-kernels.md`: yes, but at the operator, not at
//! the device, because `ops::cpu`'s functions take the weight as an argument
//! while a device operator must own it. These types are that answer's Rust
//! side.

use crate::error::Result;
#[cfg(feature = "cuda")]
use crate::ops::cuda::Cuda;

/// A device the engine can place operators on.
///
/// One enum rather than one entry point per backend: a loader takes `&Device`
/// and does not have to know what kind it is, and adding a backend adds a
/// variant, after which the compiler lists every `match` that has to grow.
#[non_exhaustive]
pub enum Device {
    /// Everything runs on the host.
    Cpu,
    /// Operators whose kernels can take their weights run on this GPU.
    #[cfg(feature = "cuda")]
    Cuda(Cuda),
}

/// Written by hand because [`Cuda`] holds driver handles that have none,
/// and because the useful thing to print is which device this is, not the
/// handles.
impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Device::Cpu => f.write_str("Device::Cpu"),
            #[cfg(feature = "cuda")]
            Device::Cuda(cuda) => f
                .debug_tuple("Device::Cuda")
                .field(&cuda.name().unwrap_or_else(|_| "unavailable".into()))
                .finish(),
        }
    }
}

impl Device {
    /// Opens CUDA device `ordinal`.
    #[cfg(feature = "cuda")]
    pub fn cuda(ordinal: usize) -> Result<Self> {
        Ok(Device::Cuda(Cuda::new(ordinal)?))
    }

    /// A one-line description for a log: what the device is, and how much of
    /// its memory is free.
    ///
    /// Fallible because asking the driver is, and worth reporting before a
    /// long model load rather than after it.
    pub fn describe(&self) -> Result<String> {
        match self {
            Device::Cpu => Ok("CPU".into()),
            #[cfg(feature = "cuda")]
            Device::Cuda(cuda) => {
                let (major, minor) = cuda.compute_capability()?;
                let (free, total) = cuda.memory()?;
                const GIB: f64 = (1u64 << 30) as f64;
                let (_, _, peak) = cuda.peak_bandwidth()?;
                Ok(format!(
                    "CUDA device: {} (compute {major}.{minor}), {:.1} of {:.1} GiB free, \
                     {:.0} GB/s peak",
                    cuda.name()?,
                    free as f64 / GIB,
                    total as f64 / GIB,
                    peak / 1e9,
                ))
            }
        }
    }
}

/// Where one operator's weight lives, and therefore where it runs.
///
/// `C` is what the operator becomes on a CUDA device — for the LM head,
/// [`ops::cuda::matvec::Matvec`](crate::ops::cuda::matvec::Matvec).
#[derive(Debug)]
pub(crate) enum Placement<C> {
    /// On the host, reading the mapped weight directly.
    Host,
    /// In device memory, with its kernel compiled.
    #[cfg(feature = "cuda")]
    Cuda(C),
    /// Not constructible, and only present when no backend is compiled in.
    ///
    /// With every device variant cfg'd out, `C` would be an unused type
    /// parameter and the type ill-formed. `Infallible` makes this variant
    /// uninhabited, so it costs nothing at run time and no caller can observe
    /// it — the alternative, dropping the parameter without the feature, would
    /// make `Placement` a different type in the two builds.
    #[cfg(not(feature = "cuda"))]
    #[allow(dead_code, reason = "uninhabited on purpose; see the variant's doc")]
    Nowhere(std::convert::Infallible, std::marker::PhantomData<C>),
}

impl<C> Placement<C> {
    /// Moves this operator to `device`, or leaves it on the host when the
    /// device will not take it.
    ///
    /// `build` returns `Ok(None)` for a weight this device's kernel does not
    /// read — a quantisation it has no unpacking for — which is a **fallback,
    /// not a failure**: that one operator runs on the host and the rest of the
    /// model still runs on the device. Before this existed, a single
    /// unsupported weight failed the whole load. `Err` stays an error, because
    /// a device that refuses to allocate or compile is a real problem and
    /// silently running everything on the host would hide it.
    ///
    /// This is vLLM's capability contract (`can_implement` returning a reason
    /// rather than panicking) at the smallest size that is useful here; see
    /// `docs/inference-kernels.md`.
    #[cfg(feature = "cuda")]
    pub(crate) fn place(
        &mut self,
        device: &Device,
        build: impl FnOnce(&Cuda) -> Result<Option<C>>,
    ) -> Result<()> {
        *self = match device {
            Device::Cpu => Placement::Host,
            Device::Cuda(cuda) => match build(cuda)? {
                Some(on_device) => Placement::Cuda(on_device),
                None => Placement::Host,
            },
        };
        Ok(())
    }

    /// Whatever is on a device, if anything. Lets a caller write the dispatch
    /// as one `if let` without matching on backends it does not name.
    #[cfg(feature = "cuda")]
    pub(crate) fn on_device(&self) -> Option<&C> {
        match self {
            Placement::Host => None,
            Placement::Cuda(c) => Some(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without a device there is one legal state, and it is the host.
    #[test]
    fn a_cpu_device_describes_itself() {
        assert_eq!(Device::Cpu.describe().expect("infallible"), "CPU");
    }

    /// The point of the enum: a placement cannot be on two backends at once,
    /// so there is no priority rule to get wrong.
    #[test]
    fn a_placement_starts_on_the_host() {
        let p: Placement<()> = Placement::Host;
        assert!(matches!(p, Placement::Host));
    }
}
