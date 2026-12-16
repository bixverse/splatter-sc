//! Crate-wide error type.

use thiserror::Error;

/// All errors the simulator can raise.
#[derive(Debug, Error)]
pub enum SplatErrors {
    #[error("Invalid parameter '{name}': {reason}")]
    InvalidParam {
        /// Parameter name, in splatter's spelling
        name: String,
        /// What is wrong with it
        reason: String,
    },

    #[error("'{name}' = '{value}' is not supported by this port.")]
    Unsupported {
        /// Parameter name, in splatter's spelling
        name: &'static str,
        /// The rejected value
        value: String,
    },

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("HDF5 error: {0}")]
    Hdf5(#[from] hdf5::Error),

    #[error("Zarr store error: {0}")]
    ZarrStore(#[from] zarrs::filesystem::FilesystemStoreCreateError),

    #[error("Zarr storage error: {0}")]
    ZarrStorage(#[from] zarrs::storage::StorageError),

    #[error("Zarr group error: {0}")]
    ZarrGroup(#[from] zarrs::group::GroupCreateError),

    #[error("Zarr node error: {0}")]
    ZarrNode(#[from] zarrs::node::NodeCreateError),

    #[error("Zarr array creation error: {0}")]
    ZarrArrayCreate(#[from] zarrs::array::ArrayCreateError),

    #[error("Zarr array error: {0}")]
    ZarrArray(#[from] zarrs::array::ArrayError),

    #[error("HDF5 direct chunk write failed at element offset {offset}.")]
    ChunkWrite {
        /// First element of the chunk
        offset: usize,
    },
}

/// Shorthand for an [`SplatErrors::InvalidParam`].
///
/// ### Params
///
/// * `name` - Parameter name
/// * `reason` - What is wrong with it
///
/// ### Returns
///
/// The error value.
pub(crate) fn invalid(name: impl Into<String>, reason: impl Into<String>) -> SplatErrors {
    SplatErrors::InvalidParam {
        name: name.into(),
        reason: reason.into(),
    }
}
