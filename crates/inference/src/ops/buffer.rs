//! An activation buffer, on the host or on a device.
//!
//! This is the type that lets one forward pass run anywhere. Before it, an
//! operator's input was `&[f32]`, so keeping an activation in VRAM between two
//! operators was not expressible and a device needed its own copy of the whole
//! step: 351 lines of second forward pass for Qwen3 alone, and one more per
//! architecture per backend. With a handle, `Qwen3::step` names operators and
//! buffers and never names a device.
//!
//! **Deliberately not a tensor.** No shape, no strides, no dtype, no
//! arithmetic: the activations of a decode step are vectors whose length the
//! operator that writes them already knows, and every one of them is `f32`
//! except the two halves of a quantised activation. candle reaches the same
//! seam with `Tensor` over `enum Storage`, but it pays for an algebra of
//! shapes and broadcasts that this crate has no caller for. If `ops::cpu` ever
//! grows one, it grows here.
//!
//! **Why an enum and not a trait.** Every backend is named in this crate's own
//! `Cargo.toml`, so a `match` beats a vtable, and adding one makes the compiler
//! list every site that has to handle it. burn removed its `<B: Backend>`
//! parameter in favour of exactly this shape; see `docs/inference-kernels.md`.

#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use cudarc::driver::{CudaSlice, CudaStream, DeviceRepr, ValidAsZeroBits};

use crate::error::{Error, Result};
#[cfg(feature = "cuda")]
use crate::ops::cuda::err;
use crate::ops::placement::Device;

/// A vector of `T` that lives wherever the model was placed.
///
/// Created by [`Buffer::zeros`] for a [`Device`] and then only read and
/// written by operators, which take the arm matching their own placement.
#[derive(Debug)]
pub(crate) enum Buffer<T> {
    /// In this process's memory.
    Host(Vec<T>),
    /// In the memory of the CUDA device whose stream allocated it.
    ///
    /// The stream is kept beside the slice so that a buffer can be read back
    /// without asking an operator for its stream: `step` ends with
    /// [`to_host`](Buffer::to_host) on the logits and names no device to do
    /// it. candle's `CudaStorage` carries its device for the same reason.
    #[cfg(feature = "cuda")]
    Cuda {
        slice: CudaSlice<T>,
        stream: Arc<CudaStream>,
    },
}

/// What a buffer's element has to be: zeroable on both sides, and copyable to
/// a device on one of them.
///
/// Spelled as a trait alias of sorts so the bounds appear once rather than on
/// every method. The three elements a step uses are `f32` activations and the
/// `u16`/`u32` halves of a quantised one.
#[cfg(feature = "cuda")]
pub(crate) trait Element: Default + Clone + DeviceRepr + ValidAsZeroBits {}
#[cfg(feature = "cuda")]
impl<T: Default + Clone + DeviceRepr + ValidAsZeroBits> Element for T {}

/// Without a device there is nothing to copy to one, so the bound is only
/// what a `Vec` needs.
#[cfg(not(feature = "cuda"))]
pub(crate) trait Element: Default + Clone {}
#[cfg(not(feature = "cuda"))]
impl<T: Default + Clone> Element for T {}

impl<T: Element> Buffer<T> {
    /// `len` zeros on `device`.
    ///
    /// Fails only if the device refuses the allocation. A model's buffers are
    /// allocated once per session, not per token, so this is a load-time cost
    /// that a caller can report before generating anything.
    pub(crate) fn zeros(device: &Device, len: usize) -> Result<Self> {
        match device {
            Device::Cpu => Ok(Buffer::Host(vec![T::default(); len])),
            #[cfg(feature = "cuda")]
            Device::Cuda(cuda) => {
                let stream = cuda.stream().clone();
                let slice = stream.alloc_zeros::<T>(len).map_err(err)?;
                Ok(Buffer::Cuda { slice, stream })
            }
        }
    }

    /// Copies this buffer's contents to the host, waiting for the work that
    /// produced them.
    ///
    /// For a device buffer this is the **one synchronise of a token**: every
    /// launch of the step is still queued when it is called, and nothing else
    /// in `step` drains the stream. A host buffer copies and waits for
    /// nothing, which is why the step can end the same way on both.
    pub(crate) fn to_host(&self, out: &mut [T]) -> Result<()>
    where
        T: Copy,
    {
        if out.len() != self.len() {
            return Err(Error::Cuda(format!(
                "a buffer of {} read back into {} elements",
                self.len(),
                out.len()
            )));
        }
        match self {
            Buffer::Host(v) => {
                out.copy_from_slice(v);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            Buffer::Cuda { slice, stream } => {
                stream.memcpy_dtoh(slice, out).map_err(err)?;
                stream.synchronize().map_err(err)
            }
        }
    }
}

impl<T> Buffer<T> {
    /// How many elements it holds.
    pub(crate) fn len(&self) -> usize {
        match self {
            Buffer::Host(v) => v.len(),
            #[cfg(feature = "cuda")]
            Buffer::Cuda { slice, .. } => slice.len(),
        }
    }

    /// The host slice, or an error naming where this buffer actually is.
    ///
    /// An error rather than a copy: a host operator reading a device buffer
    /// means the model was placed inconsistently, which is a bug in `place`
    /// and not a case to paper over at run time. Copying here is what a
    /// partial-offload backend would do, and it would need the stream and a
    /// synchronise to do it; see `docs/inference-kernels.md`.
    pub(crate) fn host(&self) -> Result<&[T]> {
        match self {
            Buffer::Host(v) => Ok(v),
            #[cfg(feature = "cuda")]
            Buffer::Cuda { .. } => Err(Self::misplaced("host", "a CUDA device")),
        }
    }

    /// [`host`](Self::host), mutably.
    pub(crate) fn host_mut(&mut self) -> Result<&mut [T]> {
        match self {
            Buffer::Host(v) => Ok(v),
            #[cfg(feature = "cuda")]
            Buffer::Cuda { .. } => Err(Self::misplaced("host", "a CUDA device")),
        }
    }

    /// The device slice, or an error naming where this buffer actually is.
    #[cfg(feature = "cuda")]
    pub(crate) fn cuda(&self) -> Result<&CudaSlice<T>> {
        match self {
            Buffer::Cuda { slice, .. } => Ok(slice),
            Buffer::Host(_) => Err(Self::misplaced("a CUDA device", "the host")),
        }
    }

    /// [`cuda`](Self::cuda), mutably.
    #[cfg(feature = "cuda")]
    pub(crate) fn cuda_mut(&mut self) -> Result<&mut CudaSlice<T>> {
        match self {
            Buffer::Cuda { slice, .. } => Ok(slice),
            Buffer::Host(_) => Err(Self::misplaced("a CUDA device", "the host")),
        }
    }

    /// The one message both accessors report, so the two sides read the same.
    #[cfg(feature = "cuda")]
    fn misplaced(wanted: &str, found: &str) -> Error {
        Error::Cuda(format!(
            "an operator placed on {wanted} was given a buffer on {found}"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A host buffer is readable as a slice and reports its length.
    #[test]
    fn host_buffers_are_slices() {
        let mut b = Buffer::<f32>::zeros(&Device::Cpu, 4).expect("host allocation");
        assert_eq!(b.len(), 4);
        assert_eq!(b.host().expect("host"), [0.0; 4]);
        b.host_mut().expect("host")[1] = 3.0;
        assert_eq!(b.host().expect("host")[1], 3.0);
    }

    /// Asking a host buffer for its device slice names both sides, rather
    /// than panicking or silently copying.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_host_buffer_is_not_a_device_buffer() {
        let b = Buffer::<f32>::zeros(&Device::Cpu, 1).expect("host allocation");
        let Err(Error::Cuda(message)) = b.cuda() else {
            panic!("a host buffer must not hand out a device slice");
        };
        assert!(message.contains("CUDA"), "{message}");
        assert!(message.contains("host"), "{message}");
    }

    /// The device side of the same, which needs a device to allocate on.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn a_device_buffer_is_not_a_host_buffer() {
        let device = Device::cuda(0).expect("device 0");
        let mut b = Buffer::<f32>::zeros(&device, 8).expect("device allocation");
        assert_eq!(b.len(), 8);
        assert!(b.cuda().is_ok());
        assert!(b.cuda_mut().is_ok());
        assert!(b.host().is_err());
    }
}
