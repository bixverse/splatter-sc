//! AnnData `DGE.zarr`: the content of `DGE.h5ad` as a Zarr v3 store, laid
//! out as scanpy's `sc.write(..., ext="zarr")` writes it with anndata 0.13
//! and zarr-python 3: every array sharded with `shards="auto"` (1 GB target)
//! over inner chunks from zarr's chunk guess, `bytes` plus zstd, fill value
//! zero, and the hierarchy's metadata consolidated into the root.
//!
//! zarrs writes the metadata and the arrays whose content is known up front.
//! `X/data` and `X/indices` stream: [`H5Encoder`](super::H5Encoder) encodes
//! their inner chunks on the pool and [`ShardWriter`] appends them to shard
//! files, writing each shard's index when it fills. Their chunk and shard
//! lengths come from the nnz estimate, as for `DGE.h5ad`. The consolidated
//! metadata is assembled last from the `zarr.json` files on disk.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Map, Value, json};
use zarrs::array::codec::{BytesCodec, ZstdCodec};
use zarrs::array::{
    Array, ArrayBuilder, ArrayMetadataOptions, DataType, Element, FillValue, data_type as zdt,
};
use zarrs::filesystem::FilesystemStore;
use zarrs::group::GroupBuilder;
use zarrs::metadata::v3::{AdditionalFieldV3, AdditionalFieldsV3};

use super::Sink;
use super::h5::H5Chunks;
use crate::cells::{CellChunk, CellMeta};
use crate::errors::SplatErrors;
use crate::genes::GeneTruth;
use crate::output::tables::{Categorical, Codes, Frames};
use crate::params::SplatParams;

////////////
// Consts //
////////////

/// Element type of `X/data`.
pub(crate) type Data = f32;

/// Element type of `X/indices`.
pub(crate) type Indices = i32;

/// Store directory inside the output directory.
const STORE: &str = "DGE.zarr";

/// zarr-python's `_guess_regular_chunks` step and lower bound, in bytes.
const CHUNK_INCREMENT: f64 = 256.0 * 1024.0;
const CHUNK_MIN: f64 = 128.0 * 1024.0;

/// zarr-python's `SHARDED_INNER_CHUNK_MAX_BYTES`: the upper bound of the
/// chunk guess when the array is sharded.
const CHUNK_MAX: f64 = 1048576.0;

/// anndata's `array.target_shard_size_bytes` for `shards="auto"`.
const SHARD_TARGET: usize = 1_000_000_000;

/// Size of a shard index entry: offset and length, both u64.
const INDEX_ENTRY: usize = 16;

/////////////
// Helpers //
/////////////

/// Array metadata options: without zarrs' own `_zarrs` attribute, which
/// zarr-python does not write.
///
/// ### Returns
///
/// The options.
fn metadata_options() -> ArrayMetadataOptions {
    ArrayMetadataOptions::default().with_include_zarrs_metadata(false)
}

/// zarr-python's `_guess_regular_chunks` for a 1-D array, with the bound
/// it uses for sharded arrays.
///
/// ### Params
///
/// * `n` - Array length; 0 counts as 1, as in zarr-python
/// * `itemsize` - Bytes per element (1 for variable-length strings)
///
/// ### Returns
///
/// Elements per inner chunk.
pub(crate) fn guess_chunk(n: usize, itemsize: usize) -> usize {
    let mut c = n.max(1);
    let size = (c * itemsize) as f64;
    let target = (CHUNK_INCREMENT * 2f64.powf((size / (1024.0 * 1024.0)).log10()))
        .clamp(CHUNK_MIN, CHUNK_MAX);
    loop {
        let bytes = (c * itemsize) as f64;
        if (bytes < target || (bytes - target).abs() / target < 0.5) && bytes < CHUNK_MAX {
            return c;
        }
        if c == 1 {
            return c;
        }
        c = c.div_ceil(2);
    }
}

/// zarr-python's `_guess_num_chunks_per_axis_shard` for a 1-D array: as
/// many inner chunks as fit the shard target without the shard exceeding
/// the array, at least one.
///
/// ### Params
///
/// * `n` - Array length
/// * `chunk` - Elements per inner chunk
/// * `itemsize` - Bytes per element
///
/// ### Returns
///
/// Inner chunks per shard.
pub(crate) fn chunks_per_shard(n: usize, chunk: usize, itemsize: usize) -> usize {
    (SHARD_TARGET / (chunk * itemsize)).min(n / chunk).max(1)
}

/// Inner chunk length of `X/data` and `X/indices`: zarr's guess for the
/// final length, which a streamed write only knows as an estimate.
///
/// ### Params
///
/// * `nnz_hint` - Expected total nonzeros
///
/// ### Returns
///
/// Elements per inner chunk.
pub(crate) fn x_chunk(nnz_hint: usize) -> usize {
    debug_assert_eq!(size_of::<Data>(), size_of::<Indices>());
    guess_chunk(nnz_hint, size_of::<Data>())
}

/// anndata's `encoding-type` and `encoding-version` attributes.
///
/// ### Params
///
/// * `kind` - Encoding type, e.g. `csr_matrix`
/// * `version` - Encoding version, e.g. `0.1.0`
///
/// ### Returns
///
/// The attribute map.
fn encoding(kind: &str, version: &str) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("encoding-type".into(), json!(kind));
    m.insert("encoding-version".into(), json!(version));
    m
}

/// Every node's `zarr.json` below the store root, keyed by path, for the
/// root's consolidated metadata. Read back from disk rather than taken from
/// zarrs' `consolidate_metadata`: that serialises configuration-less codecs
/// as bare strings, which zarr-python rejects, and keeps the nodes in a
/// `HashMap`, whose order would change between runs.
///
/// ### Params
///
/// * `root` - Store directory
///
/// ### Returns
///
/// Node path (`/`-separated, relative to the root) to metadata, sorted.
fn node_metadata(root: &Path) -> Result<BTreeMap<String, Value>, SplatErrors> {
    let mut out = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for e in std::fs::read_dir(&dir)? {
            let p = e?.path();
            if p.is_dir() {
                let meta = p.join("zarr.json");
                if meta.is_file() {
                    let key: Vec<String> = p
                        .strip_prefix(root)
                        .expect("walked from the root")
                        .components()
                        .map(|c| c.as_os_str().to_string_lossy().into_owned())
                        .collect();
                    let value = serde_json::from_slice(&std::fs::read(meta)?)?;
                    out.insert(key.join("/"), value);
                }
                stack.push(p);
            }
        }
    }
    Ok(out)
}

/// Create a group and store its metadata.
///
/// ### Params
///
/// * `store` - The store
/// * `path` - Absolute node path
/// * `attrs` - Attributes
///
/// ### Returns
///
/// `Ok(())` or a Zarr error.
fn group(
    store: &Arc<FilesystemStore>,
    path: &str,
    attrs: Map<String, Value>,
) -> Result<(), SplatErrors> {
    GroupBuilder::new()
        .attributes(attrs)
        .build(store.clone(), path)?
        .store_metadata()?;
    Ok(())
}

/// Build a sharded 1-D array as zarr-python sizes it for length `n`, and
/// store its metadata.
///
/// ### Params
///
/// * `store` - The store
/// * `path` - Absolute node path
/// * `n` - Length the chunk and shard shapes are sized for
/// * `itemsize` - Bytes per element, as zarr-python counts them
/// * `data_type` - Zarr data type
/// * `fill` - Fill value (zero, or empty for strings)
/// * `attrs` - Attributes
/// * `zstd` - Optional zstd level
///
/// ### Returns
///
/// The array, its shape `n`.
#[allow(clippy::too_many_arguments)]
fn array(
    store: &Arc<FilesystemStore>,
    path: &str,
    n: usize,
    itemsize: usize,
    data_type: DataType,
    fill: FillValue,
    attrs: Map<String, Value>,
    zstd: Option<i32>,
) -> Result<Array<FilesystemStore>, SplatErrors> {
    let chunk = guess_chunk(n, itemsize);
    let shard = chunk * chunks_per_shard(n, chunk, itemsize);
    // zarr-python gives single-byte types a `bytes` codec without endian.
    let single_byte = data_type.fixed_size() == Some(1);
    let mut b = ArrayBuilder::new(vec![n as u64], vec![shard as u64], data_type, fill);
    b.subchunk_shape(vec![chunk as u64]).attributes(attrs);
    if single_byte {
        b.array_to_bytes_codec(Arc::new(BytesCodec::new(None)));
    }
    if let Some(level) = zstd {
        b.bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(level, false))]);
    }
    let arr = b.build(store.clone(), path)?;
    arr.store_metadata_opt(&metadata_options())?;
    Ok(arr)
}

/// Write a whole 1-D array.
///
/// ### Params
///
/// * `store` - The store
/// * `path` - Absolute node path
/// * `values` - Values
/// * `itemsize` - Bytes per element, as zarr-python counts them
/// * `data_type` - Zarr data type matching `T`
/// * `fill` - Fill value
/// * `attrs` - Attributes
/// * `zstd` - Optional zstd level
///
/// ### Returns
///
/// `Ok(())` or a Zarr error.
#[allow(clippy::too_many_arguments)]
fn write_1d<T: Element>(
    store: &Arc<FilesystemStore>,
    path: &str,
    values: &[T],
    itemsize: usize,
    data_type: DataType,
    fill: FillValue,
    attrs: Map<String, Value>,
    zstd: Option<i32>,
) -> Result<(), SplatErrors> {
    let n = values.len();
    let arr = array(store, path, n, itemsize, data_type, fill, attrs, zstd)?;
    if n > 0 {
        arr.store_array_subset(&arr.subset_all(), values)?;
    }
    Ok(())
}

/// Write a `string-array`.
///
/// ### Params
///
/// * `store` - The store
/// * `path` - Absolute node path
/// * `values` - Strings
/// * `zstd` - Optional zstd level
///
/// ### Returns
///
/// `Ok(())` or a Zarr error.
fn write_strings(
    store: &Arc<FilesystemStore>,
    path: &str,
    values: &[String],
    zstd: Option<i32>,
) -> Result<(), SplatErrors> {
    // zarr-python sizes variable-length strings at one byte per element.
    let attrs = encoding("string-array", "0.2.0");
    write_1d(
        store,
        path,
        values,
        1,
        zdt::string(),
        FillValue::from(""),
        attrs,
        zstd,
    )
}

/// Write a float column.
///
/// ### Params
///
/// * `store` - The store
/// * `path` - Absolute node path
/// * `values` - Values
/// * `zstd` - Optional zstd level
///
/// ### Returns
///
/// `Ok(())` or a Zarr error.
fn write_numeric(
    store: &Arc<FilesystemStore>,
    path: &str,
    values: &[f64],
    zstd: Option<i32>,
) -> Result<(), SplatErrors> {
    let attrs = encoding("array", "0.2.0");
    write_1d(
        store,
        path,
        values,
        8,
        zdt::float64(),
        FillValue::from(0f64),
        attrs,
        zstd,
    )
}

/// Write a categorical column.
///
/// ### Params
///
/// * `store` - The store
/// * `frame` - Absolute path of the dataframe group
/// * `col` - The column
/// * `zstd` - Optional zstd level
///
/// ### Returns
///
/// `Ok(())` or a Zarr error.
fn write_categorical(
    store: &Arc<FilesystemStore>,
    frame: &str,
    col: &Categorical,
    zstd: Option<i32>,
) -> Result<(), SplatErrors> {
    let path = format!("{frame}/{}", col.name);
    let mut attrs = encoding("categorical", "0.2.0");
    attrs.insert("ordered".into(), json!(false));
    group(store, &path, attrs)?;
    let codes = format!("{path}/codes");
    // anndata writes the codes through `write_elem`, which tags them `array`.
    let attrs = encoding("array", "0.2.0");
    match &col.codes {
        Codes::I8(c) => write_1d(
            store,
            &codes,
            c,
            1,
            zdt::int8(),
            FillValue::from(0i8),
            attrs,
            zstd,
        )?,
        Codes::I16(c) => write_1d(
            store,
            &codes,
            c,
            2,
            zdt::int16(),
            FillValue::from(0i16),
            attrs,
            zstd,
        )?,
        Codes::I32(c) => write_1d(
            store,
            &codes,
            c,
            4,
            zdt::int32(),
            FillValue::from(0i32),
            attrs,
            zstd,
        )?,
    }
    write_strings(store, &format!("{path}/categories"), &col.categories, zstd)
}

/// Create a dataframe group and write its index.
///
/// ### Params
///
/// * `store` - The store
/// * `path` - Absolute path, `/obs` or `/var`
/// * `index` - Row names
/// * `columns` - Column names in order
/// * `zstd` - Optional zstd level
///
/// ### Returns
///
/// `Ok(())` or a Zarr error.
fn dataframe(
    store: &Arc<FilesystemStore>,
    path: &str,
    index: &[String],
    columns: &[String],
    zstd: Option<i32>,
) -> Result<(), SplatErrors> {
    let mut attrs = encoding("dataframe", "0.2.0");
    attrs.insert("_index".into(), json!("_index"));
    attrs.insert("column-order".into(), json!(columns));
    group(store, path, attrs)?;
    write_strings(store, &format!("{path}/_index"), index, zstd)
}

/////////////////
// ShardWriter //
/////////////////

/// Writes the shard files of one streamed 1-D array from encoded inner
/// chunks. Layout per the Zarr v3 sharding codec with the index at the end:
/// the chunks back to back, then one (offset, length) u64 pair per inner
/// chunk, `u64::MAX` for absent ones, then the crc32c of the index. A shard
/// with no chunk is not written, as zarr-python does.
struct ShardWriter {
    /// Directory of the shard files (`<array>/c`)
    dir: PathBuf,
    /// Inner chunks per shard
    per_shard: usize,
    /// Index of the shard being filled
    shard: usize,
    /// Open shard file; created with its first non-empty chunk
    file: Option<BufWriter<File>>,
    /// Bytes written to the open shard
    offset: u64,
    /// Inner chunks of the open shard seen so far, empty ones included
    seen: usize,
    /// Index of the open shard
    index: Vec<u64>,
}

impl ShardWriter {
    /// Writer for the array at `dir`.
    ///
    /// ### Params
    ///
    /// * `array_dir` - The array's directory in the store
    /// * `per_shard` - Inner chunks per shard, as in the array metadata
    ///
    /// ### Returns
    ///
    /// The writer.
    fn new(array_dir: &Path, per_shard: usize) -> Result<Self, SplatErrors> {
        let dir = array_dir.join("c");
        std::fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            per_shard,
            shard: 0,
            file: None,
            offset: 0,
            seen: 0,
            index: vec![u64::MAX; 2 * per_shard],
        })
    }

    /// Append one encoded inner chunk; empty means absent.
    ///
    /// ### Params
    ///
    /// * `chunk` - Encoded chunk bytes
    ///
    /// ### Returns
    ///
    /// `Ok(())` or an IO error.
    fn push(&mut self, chunk: &[u8]) -> Result<(), SplatErrors> {
        if !chunk.is_empty() {
            if self.file.is_none() {
                self.file = Some(super::create(&self.dir.join(self.shard.to_string()))?);
            }
            let f = self.file.as_mut().expect("opened above");
            f.write_all(chunk)?;
            self.index[2 * self.seen] = self.offset;
            self.index[2 * self.seen + 1] = chunk.len() as u64;
            self.offset += chunk.len() as u64;
        }
        self.seen += 1;
        if self.seen == self.per_shard {
            self.close()?;
        }
        Ok(())
    }

    /// Write the open shard's index and checksum, and move to the next
    /// shard.
    ///
    /// ### Returns
    ///
    /// `Ok(())` or an IO error.
    fn close(&mut self) -> Result<(), SplatErrors> {
        if let Some(mut f) = self.file.take() {
            let mut idx = Vec::with_capacity(self.index.len() * 8 + 4);
            for v in &self.index {
                idx.extend_from_slice(&v.to_le_bytes());
            }
            debug_assert_eq!(idx.len(), self.per_shard * INDEX_ENTRY);
            let crc = crc32c::crc32c(&idx);
            idx.extend_from_slice(&crc.to_le_bytes());
            f.write_all(&idx)?;
            f.flush()?;
        }
        self.shard += 1;
        self.offset = 0;
        self.seen = 0;
        self.index.fill(u64::MAX);
        Ok(())
    }

    /// Close a partly filled last shard; its missing chunks stay absent.
    ///
    /// ### Returns
    ///
    /// `Ok(())` or an IO error.
    fn finish(&mut self) -> Result<(), SplatErrors> {
        if self.seen > 0 {
            self.close()?;
        }
        Ok(())
    }
}

//////////////
// ZarrSink //
//////////////

/// Writer for the Zarr layout.
pub struct ZarrSink {
    /// Store directory
    root: PathBuf,
    /// The store
    store: Arc<FilesystemStore>,
    /// `X/data`, for its final shape
    data: Array<FilesystemStore>,
    /// `X/indices`, for its final shape
    indices: Array<FilesystemStore>,
    /// Shards of `X/data`
    data_shards: ShardWriter,
    /// Shards of `X/indices`
    indices_shards: ShardWriter,
    /// `X/indptr`, accumulated
    indptr: Vec<i64>,
    /// Optional zstd level
    zstd: Option<i32>,
}

impl ZarrSink {
    /// Write `obs`, `var` and the empty slots, and open `X`.
    ///
    /// ### Params
    ///
    /// * `dir` - Output directory
    /// * `params` - Resolved parameters
    /// * `cells` - Cell metadata
    /// * `genes` - Gene truth
    /// * `zstd` - Optional zstd level for every array
    /// * `nnz_hint` - Expected total nonzeros, for the `X` chunk and shard
    ///   lengths
    ///
    /// ### Returns
    ///
    /// The sink.
    pub fn new(
        dir: &Path,
        params: &SplatParams,
        cells: &CellMeta,
        genes: &GeneTruth,
        zstd: Option<i32>,
        nnz_hint: usize,
    ) -> Result<Self, SplatErrors> {
        let root = dir.join(STORE);
        // A previous run's nodes would otherwise end up in the consolidated
        // metadata, and its shards past the new end would linger.
        if root.exists() {
            std::fs::remove_dir_all(&root)?;
        }
        std::fs::create_dir_all(&root)?;
        let store = Arc::new(FilesystemStore::new(&root)?);
        group(&store, "/", encoding("anndata", "0.1.0"))?;

        let f = Frames::new(params, cells, genes);
        dataframe(&store, "/obs", &f.obs_index, &f.obs_order, zstd)?;
        for col in &f.obs_categorical {
            write_categorical(&store, "/obs", col, zstd)?;
        }
        for (n, v) in &f.obs_numeric {
            write_numeric(&store, &format!("/obs/{n}"), v, zstd)?;
        }
        let names: Vec<String> = f.var_numeric.iter().map(|(n, _)| n.clone()).collect();
        dataframe(&store, "/var", &f.var_index, &names, zstd)?;
        for (n, v) in &f.var_numeric {
            write_numeric(&store, &format!("/var/{n}"), v, zstd)?;
        }

        for slot in ["obsm", "varm", "obsp", "varp", "layers", "uns"] {
            group(&store, &format!("/{slot}"), encoding("dict", "0.1.0"))?;
        }
        // anndata 0.13 stores an absent `raw` as a `null` scalar: an
        // unsharded 0-d bool, no chunk written.
        let mut raw = ArrayBuilder::new(
            Vec::<u64>::new(),
            Vec::<u64>::new(),
            zdt::bool(),
            FillValue::from(false),
        );
        raw.array_to_bytes_codec(Arc::new(BytesCodec::new(None)))
            .attributes(encoding("null", "0.1.0"));
        if let Some(level) = zstd {
            raw.bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(level, false))]);
        }
        raw.build(store.clone(), "/raw")?
            .store_metadata_opt(&metadata_options())?;

        let mut x = encoding("csr_matrix", "0.1.0");
        x.insert("shape".into(), json!([cells.n_cells(), genes.n_genes()]));
        group(&store, "/X", x)?;

        let item = size_of::<Data>();
        let chunk = x_chunk(nnz_hint);
        debug_assert_eq!(chunk, guess_chunk(nnz_hint, item));
        let per_shard = chunks_per_shard(nnz_hint, chunk, item);
        let data = array(
            &store,
            "/X/data",
            nnz_hint,
            item,
            zdt::float32(),
            FillValue::from(0 as Data),
            Map::new(),
            zstd,
        )?;
        let indices = array(
            &store,
            "/X/indices",
            nnz_hint,
            item,
            zdt::int32(),
            FillValue::from(0 as Indices),
            Map::new(),
            zstd,
        )?;
        let mut indptr = Vec::with_capacity(cells.n_cells() + 1);
        indptr.push(0);

        Ok(Self {
            data_shards: ShardWriter::new(&root.join("X/data"), per_shard)?,
            indices_shards: ShardWriter::new(&root.join("X/indices"), per_shard)?,
            root,
            store,
            data,
            indices,
            indptr,
            zstd,
        })
    }
}

impl Sink for ZarrSink {
    fn write_chunk(&mut self, chunk: &CellChunk, _encoded: &[u8]) -> Result<(), SplatErrors> {
        let base = *self.indptr.last().expect("indptr starts with 0");
        self.indptr
            .extend(chunk.indptr[1..].iter().map(|&p| base + p as i64));
        Ok(())
    }

    fn write_h5(&mut self, chunks: &H5Chunks) -> Result<(), SplatErrors> {
        for c in &chunks.data {
            self.data_shards.push(c)?;
        }
        for c in &chunks.indices {
            self.indices_shards.push(c)?;
        }
        Ok(())
    }

    fn finish(mut self: Box<Self>) -> Result<(), SplatErrors> {
        self.data_shards.finish()?;
        self.indices_shards.finish()?;
        let nnz = *self.indptr.last().expect("indptr starts with 0");
        for arr in [&mut self.data, &mut self.indices] {
            arr.set_shape(vec![nnz as u64])?;
            arr.store_metadata_opt(&metadata_options())?;
        }

        // scipy, and so anndata, keeps int32 indptr while nnz fits.
        let (store, zstd) = (&self.store, self.zstd);
        if nnz <= i32::MAX as i64 {
            let p: Vec<i32> = self.indptr.iter().map(|&p| p as i32).collect();
            let fill = FillValue::from(0i32);
            write_1d(
                store,
                "/X/indptr",
                &p,
                4,
                zdt::int32(),
                fill,
                Map::new(),
                zstd,
            )?;
        } else {
            let fill = FillValue::from(0i64);
            let p = &self.indptr;
            write_1d(
                store,
                "/X/indptr",
                p,
                8,
                zdt::int64(),
                fill,
                Map::new(),
                zstd,
            )?;
        }

        let metadata = node_metadata(&self.root)?;
        let consolidated = json!({ "metadata": metadata, "kind": "inline" });
        let mut fields = AdditionalFieldsV3::new();
        fields.insert(
            "consolidated_metadata".into(),
            AdditionalFieldV3::new(consolidated, false),
        );
        GroupBuilder::new()
            .attributes(encoding("anndata", "0.1.0"))
            .additional_fields(fields)
            .build(store.clone(), "/")?
            .store_metadata()?;
        Ok(())
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunk_and_shard_guess_match_zarr_python() {
        // (n, itemsize, inner chunk, chunks per shard) from zarr-python 3.4.2
        // `_guess_regular_chunks` with `SHARDED_INNER_CHUNK_MAX_BYTES` and
        // `_guess_num_chunks_per_axis_shard` at anndata's 1 GB target.
        let cases = [
            (0, 4, 1, 1),
            (1, 4, 1, 1),
            (100, 8, 100, 1),
            (5000, 1, 5000, 1),
            (20000, 8, 20000, 1),
            (200001, 4, 50001, 3),
            (2000000, 4, 125000, 16),
            (15847886, 4, 247624, 63),
            (50000000, 4, 195313, 255),
            (400000000, 4, 195313, 1279),
            (3000000000, 4, 183106, 1365),
        ];
        for (n, s, c, k) in cases {
            assert_eq!(guess_chunk(n, s), c, "chunk for ({n}, {s})");
            assert_eq!(chunks_per_shard(n, c, s), k, "shard for ({n}, {s})");
        }
    }

    #[test]
    fn test_chunks_per_shard_bounds() {
        // Never past the array, never under one chunk, never over the target.
        assert_eq!(chunks_per_shard(100, 100, 8), 1);
        assert_eq!(chunks_per_shard(1000, 300, 4), 3);
        assert_eq!(chunks_per_shard(usize::MAX / 2, 262144, 4), 953);
    }

    #[test]
    fn test_shard_writer_round_trips_through_zarrs() {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(FilesystemStore::new(dir.path()).unwrap());
        // 10 elements, inner chunks of 2, shards of 3 chunks: shard 1 is
        // partial past the end, and an all-zero chunk is absent.
        let mut b = ArrayBuilder::new(vec![10], vec![6], zdt::int32(), FillValue::from(0i32));
        b.subchunk_shape(vec![2])
            .bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(0, false))]);
        let arr = b.build(store.clone(), "/a").unwrap();
        arr.store_metadata().unwrap();

        let values: [i32; 10] = [1, 2, 0, 0, 5, 6, 7, 8, 9, 0];
        let mut w = ShardWriter::new(&dir.path().join("a"), 3).unwrap();
        for c in values.chunks(2) {
            let raw: Vec<u8> = c.iter().flat_map(|v| v.to_le_bytes()).collect();
            let enc = if raw.iter().all(|&b| b == 0) {
                Vec::new()
            } else {
                zstd::bulk::compress(&raw, 0).unwrap()
            };
            w.push(&enc).unwrap();
        }
        w.finish().unwrap();

        let back: Vec<i32> = arr.retrieve_array_subset(&arr.subset_all()).unwrap();
        assert_eq!(back, values);
    }
}
