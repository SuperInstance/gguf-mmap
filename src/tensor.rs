//! Tensor directory entries.

use crate::dtype::DType;

/// One tensor's directory entry (everything the file header stores about it).
///
/// Offsets: [`TensorInfo::offset`] is relative to the start of the tensor-data
/// section, exactly as stored in the file. Use [`crate::GgufFile::tensor_abs_offset`]
/// for the file-absolute byte offset.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorInfo {
    /// Tensor name (spec: ≤ 64 bytes; this reader accepts up to 1 KiB, see crate docs).
    pub name: String,
    /// Dimensions as stored (ggml order: `[ne0, ne1, ...]`, row dim first).
    pub dims: Vec<u64>,
    /// Element data type.
    pub dtype: DType,
    /// Byte offset of the tensor data, relative to the tensor-data section start.
    pub offset: u64,
}

impl TensorInfo {
    /// Total element count (product of dims; 1 for a scalar with no dims).
    pub fn n_elems(&self) -> u64 {
        self.dims.iter().product()
    }

    /// Number of dimensions.
    pub fn n_dims(&self) -> usize {
        self.dims.len()
    }

    /// Byte length of this tensor's data, or `None` for unknown dtypes.
    pub fn byte_len(&self) -> Option<u64> {
        self.dtype.byte_len(self.n_elems())
    }
}

impl std::fmt::Display for TensorInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} [", self.name)?;
        for (i, d) in self.dims.iter().enumerate() {
            if i > 0 {
                write!(f, ",")?;
            }
            write!(f, "{d}")?;
        }
        write!(f, "] {} @{}", self.dtype, self.offset)
    }
}
