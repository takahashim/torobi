//! MLX as a backend: Apple's array framework, reached through mlx-c
//! (`mlxc`, bound in this directory and nowhere else).
//!
//! What is here is the `Backend` surface over the binding; the prims'
//! arithmetic is in [`run`]. MLX is lazy, so `run` records and `sync`
//! computes, and MLX fuses what it can along the way, which is why the
//! engine writing its arithmetic one prim at a time costs it nothing.

pub(crate) mod mlxc;
mod run;

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};

use self::mlxc::Array;
use super::{Backend, Dtype, MemoryReport, Prim, Quantization, Quantized, Value};
use crate::tensor::{Tensor, Values};

/// The one MLX this process has. Zero-sized: the device, the stream and
/// the allocator are MLX's globals.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mlx;

impl Value for Array {
    fn dtype(&self) -> Dtype {
        Array::dtype(self)
    }

    fn shape(&self) -> &[i32] {
        Array::shape(self)
    }

    fn ndim(&self) -> usize {
        Array::ndim(self)
    }

    fn size(&self) -> usize {
        Array::size(self)
    }

    fn nbytes(&self) -> usize {
        Array::nbytes(self)
    }
}

impl Backend for Mlx {
    type Value = Array;

    const NAME: &'static str = "mlx";

    fn open() -> Result<Self> {
        Ok(Mlx)
    }

    fn prepare() {
        mlxc::error::install();
    }

    fn unavailable() -> Option<String> {
        runtime::unavailable()
    }

    fn run(&self, prim: &Prim, inputs: &[&Array]) -> Result<Array> {
        run::apply(prim, inputs)
    }

    fn upload(&self, tensor: &Tensor) -> Result<Array> {
        Ok(match &tensor.values {
            Values::F32(data) => Array::from_slice(data, &tensor.shape)?,
            Values::I32(data) => Array::from_slice(data, &tensor.shape)?,
        })
    }

    /// Contiguous first: a gradient can come back strided (through a
    /// transpose, say), and reading it out needs contiguous memory.
    ///
    /// The boundary carries two payloads, and the label says which one
    /// this is rather than what the array was. A bf16 parameter read from
    /// here is f32 numbers: they are the numbers it holds, Ruby has no
    /// bf16 to put them in, and a label that disagreed with the bytes
    /// would be a trap for whoever unpacked them. A u32 array is read as
    /// f32 too: the RNG key is one, and its two words fit. A packed
    /// quantized weight is also u32, and its words as f32 are not what
    /// anyone wants; `TrainState::fetch` reads those as the numbers they
    /// stand for before they get here.
    fn download(&self, value: &Array) -> Result<Tensor> {
        let array = value.contiguous()?;
        mlxc::eval(std::iter::once(&array))?;
        let values = match array.dtype() {
            Dtype::Int32 => Values::I32(array.as_slice::<i32>()?.to_vec()),
            _ => Values::F32(array.as_dtype(Dtype::Float32)?.as_slice::<f32>()?.to_vec()),
        };
        Ok(Tensor {
            shape: array.shape().to_vec(),
            values,
        })
    }

    fn sync<'a>(&self, values: impl IntoIterator<Item = &'a Array>) -> Result<()> {
        Ok(mlxc::eval(values)?)
    }

    fn random_key(&self, seed: u64) -> Result<Array> {
        Ok(mlxc::random::key(seed)?)
    }

    fn quantize(&self, w: &Array, quantization: Quantization) -> Result<Quantized<Array>> {
        Ok(mlxc::quantized::quantize(w, quantization)?)
    }

    fn load_safetensors(&self, path: &Path) -> Result<HashMap<String, Array>> {
        Ok(Array::load_safetensors(path)?)
    }

    fn save_safetensors(
        &self,
        named: &[(&str, &Array)],
        metadata: Option<&HashMap<String, String>>,
        path: &Path,
    ) -> Result<()> {
        Ok(Array::save_safetensors(
            named.iter().map(|(n, a)| (*n, *a)),
            metadata,
            path,
        )?)
    }

    fn memory(&self) -> Result<MemoryReport> {
        Ok(MemoryReport {
            active: mlxc::memory::active()?,
            cache: mlxc::memory::cache()?,
            peak: mlxc::memory::peak()?,
            limit: mlxc::memory::limit()?,
        })
    }

    fn clear_cache(&self) -> Result<()> {
        mlxc::memory::clear_cache().context("clearing the cache failed")
    }

    fn set_memory_limit(&self, bytes: usize) -> Result<usize> {
        mlxc::memory::set_limit(bytes).context("setting the memory limit failed")
    }

    fn reset_peak(&self) -> Result<()> {
        mlxc::memory::reset_peak().context("resetting the peak failed")
    }
}

/// Whether MLX can start here at all, asked before it is: the failures
/// this looks for are aborts, not errors.
mod runtime {
    use std::sync::OnceLock;

    /// Why MLX cannot run here, or `None`.
    pub(super) fn unavailable() -> Option<String> {
        missing_kernels(recorded_metallib_path())
    }

    /// Where a caller has told MLX the kernels are, if it has.
    ///
    /// Set through [`set_metallib_path`] before MLX is first asked
    /// anything: the runtime answers `unavailable` once per process, so a
    /// path named after that is not consulted.
    static METALLIB_PATH: OnceLock<std::path::PathBuf> = OnceLock::new();

    fn recorded_metallib_path() -> Option<&'static std::path::Path> {
        METALLIB_PATH.get().map(std::path::PathBuf::as_path)
    }

    /// Tells MLX where `mlx.metallib` is, before it looks.
    ///
    /// The point is a caller that cannot write beside the engine: a
    /// platform gem fetches the kernels into a cache and names them here,
    /// rather than writing into the installed bundle's directory. Apple
    /// only - the file is Metal's - and a no-op elsewhere.
    #[cfg(target_os = "macos")]
    pub fn set_metallib_path(path: &std::path::Path) -> Result<(), crate::runtime::RuntimeError> {
        // The error handler first: mlx-c's default would exit the process.
        let _ = crate::runtime::runtime();
        super::mlxc::metal::set_metallib_path(&path.to_string_lossy())
            .map_err(|error| crate::runtime::RuntimeError::Engine(error.into()))?;
        let _ = METALLIB_PATH.set(path.to_path_buf());
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn set_metallib_path(_path: &std::path::Path) -> Result<(), crate::runtime::RuntimeError> {
        Ok(())
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn object_path() -> Option<std::path::PathBuf> {
        static ANCHOR: u8 = 0;
        let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
        let found =
            unsafe { libc::dladdr(std::ptr::addr_of!(ANCHOR) as *const libc::c_void, &mut info) };
        if found == 0 || info.dli_fname.is_null() {
            // Cannot tell where we are; refusing on ignorance would block a
            // working setup, so let MLX try.
            return None;
        }
        let object = unsafe { std::ffi::CStr::from_ptr(info.dli_fname) };
        Some(std::path::PathBuf::from(
            object.to_string_lossy().into_owned(),
        ))
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn object_name(object: &std::path::Path) -> String {
        object
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    /// MLX finds its Metal kernels by asking `dladdr` where its own code
    /// lives and looking for `mlx.metallib` next to it; if the file is not
    /// there, device initialization throws a C++ exception that nothing in
    /// Rust can catch, and the process exits with nothing for any caller
    /// to rescue (docs/vendoring.md). So the same question is asked here
    /// first, the same way, before MLX ever is.
    #[cfg(target_os = "macos")]
    fn missing_kernels(named: Option<&std::path::Path>) -> Option<String> {
        // A caller that named a file knows more than this check does, so
        // the name is the answer: if the file is not there, that is the
        // refusal.
        if let Some(path) = named {
            return (!path.exists()).then(|| {
                format!(
                    "the named mlx.metallib is not there: {}. Without kernels MLX \
                     aborts the process rather than raising, so this refuses \
                     first.",
                    path.display()
                )
            });
        }
        let object = object_path()?;
        let expected = object.parent()?.join("mlx.metallib");
        if expected.exists() {
            return None;
        }
        Some(format!(
            "MLX's Metal kernels are not where it will look for them: expected \
             {} beside {}. Without that file MLX aborts the process rather than \
             raising, so this refuses first. A platform gem fetches it on first \
             use; in a checkout, run `rake metallib`.",
            expected.display(),
            object_name(&object)
        ))
    }

    /// Linux's counterpart: a CUDA build of MLX compiles its kernels at
    /// run time against NVIDIA's headers, read from one directory above
    /// the object that loads them. A CPU build of MLX (one built by hand,
    /// docs/wgpu.md section 9) has nothing to look for.
    #[cfg(target_os = "linux")]
    fn missing_kernels(_named: Option<&std::path::Path>) -> Option<String> {
        if !env!("TOROBI_MLX_PLATFORM").contains("cuda") {
            return None;
        }
        let object = object_path()?;
        let expected = object.parent()?.parent()?.join("include").join("cccl");
        if expected.is_dir() {
            return None;
        }
        Some(format!(
            "MLX's CUDA kernels are compiled at run time and cannot find NVIDIA's \
             headers: expected {} beside {}. A platform gem carries them; in a \
             checkout they come from the MLX prefix.",
            expected.display(),
            object_name(&object)
        ))
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    fn missing_kernels(_named: Option<&std::path::Path>) -> Option<String> {
        None
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn the_metallib_is_looked_for_beside_this_object() {
            // The check has to agree with MLX, which asks dladdr where its own
            // code is. Ours is in the same object, so if it finds nothing to
            // complain about, MLX will find the file.
            assert!(
                missing_kernels(None).is_none(),
                "the test binary should have mlx.metallib beside it \
                 (engine/build.rs links it into deps/): {:?}",
                missing_kernels(None)
            );
        }

        #[cfg(target_os = "macos")]
        #[test]
        fn a_named_metallib_that_exists_is_taken_as_the_answer() {
            // What a platform gem does: fetch the kernels somewhere writable
            // and name them, instead of writing beside the bundle.
            let dir = std::env::temp_dir().join(format!("torobi-metallib-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let file = dir.join("mlx.metallib");
            std::fs::write(&file, b"kernels").unwrap();

            assert!(
                missing_kernels(Some(&file)).is_none(),
                "a file that is there is used"
            );

            std::fs::remove_file(&file).unwrap();
            assert!(
                missing_kernels(Some(&file)).is_some(),
                "a name for a file that is not there is refused, not waved through"
            );
            std::fs::remove_dir_all(&dir).ok();
        }
    }
}

pub use runtime::set_metallib_path;
