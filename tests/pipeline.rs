//! End-to-end runs: reproducibility and thread-count independence.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use flate2::read::MultiGzDecoder;
use zarrs::array::Array;
use zarrs::filesystem::FilesystemStore;

use splatter_sc::params::{Layout, Method, OutputParams, SplatParams};

/// Small groups + batches parameter set writing every layout to `dir`.
///
/// ### Params
///
/// * `dir` - Output directory
/// * `seed` - Seed
///
/// ### Returns
///
/// Resolved parameters spanning several chunks.
fn small_params(dir: &Path, seed: u64) -> SplatParams {
    SplatParams {
        n_genes: 300,
        batch_cells: vec![5000, 4000],
        group_prob: vec![0.2, 0.3, 0.5],
        method: Method::Groups,
        lib_loc: 8.0,
        seed: Some(seed),
        output: OutputParams {
            dir: dir.to_path_buf(),
            layouts: vec![
                Layout::Parse,
                Layout::TenxMtx,
                Layout::H5ad,
                Layout::TenxH5,
                Layout::Zarr,
            ],
            h5ad_compression: Some(1),
            tenx_h5_compression: Some(1),
            zarr_compression: Some(1),
            parse_gzip: false,
        },
        ..Default::default()
    }
    .resolve()
    .unwrap()
}

/// Run a simulation on a pool with `threads` threads.
///
/// ### Params
///
/// * `params` - Resolved parameters
/// * `threads` - Rayon thread count
fn run_with_threads(params: SplatParams, threads: usize) {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(|| splatter_sc::run(params).unwrap());
}

/// Files whose bytes must match between runs. The HDF5 files are left out:
/// libhdf5 stores object modification times by default. Their content is
/// checked against the mtx by `test_run_h5_and_tenx_match_parse_mtx`.
const FILES: &[&str] = &[
    "DGE.mtx",
    "cell_metadata.csv",
    "all_genes.csv",
    "cells_truth.tsv.gz",
    "genes_truth.tsv.gz",
    "tenx/matrix.mtx.gz",
    "tenx/barcodes.tsv.gz",
    "tenx/features.tsv.gz",
];

/// Every file under `dir`, relative to it, sorted.
///
/// ### Params
///
/// * `dir` - Directory to walk
///
/// ### Returns
///
/// The relative file paths.
fn files_under(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else {
                out.push(p.strip_prefix(dir).unwrap().to_path_buf());
            }
        }
    }
    out.sort();
    out
}

#[test]
fn test_run_identical_across_thread_counts() {
    let a = tempfile::tempdir().unwrap();
    let b = tempfile::tempdir().unwrap();
    run_with_threads(small_params(a.path(), 7), 1);
    run_with_threads(small_params(b.path(), 7), 4);
    for f in FILES {
        let x = std::fs::read(a.path().join(f)).unwrap();
        let y = std::fs::read(b.path().join(f)).unwrap();
        assert!(x == y, "{f} differs between 1 and 4 threads");
    }
    let za = files_under(&a.path().join("DGE.zarr"));
    assert_eq!(za, files_under(&b.path().join("DGE.zarr")));
    for f in &za {
        let x = std::fs::read(a.path().join("DGE.zarr").join(f)).unwrap();
        let y = std::fs::read(b.path().join("DGE.zarr").join(f)).unwrap();
        assert!(
            x == y,
            "DGE.zarr/{} differs between 1 and 4 threads",
            f.display()
        );
    }
}

#[test]
fn test_run_different_seed_differs() {
    let a = tempfile::tempdir().unwrap();
    let b = tempfile::tempdir().unwrap();
    run_with_threads(small_params(a.path(), 7), 2);
    run_with_threads(small_params(b.path(), 8), 2);
    let x = std::fs::read(a.path().join("DGE.mtx")).unwrap();
    let y = std::fs::read(b.path().join("DGE.mtx")).unwrap();
    assert!(x != y);
}

#[test]
fn test_run_parse_mtx_header_matches_body() {
    let a = tempfile::tempdir().unwrap();
    run_with_threads(small_params(a.path(), 9), 2);
    let text = std::fs::read_to_string(a.path().join("DGE.mtx")).unwrap();
    let mut lines = text.lines();
    assert_eq!(
        lines.next().unwrap(),
        "%%MatrixMarket matrix coordinate integer general"
    );
    let dims: Vec<usize> = lines
        .next()
        .unwrap()
        .split(' ')
        .map(|x| x.parse().unwrap())
        .collect();
    assert_eq!(&dims[..2], &[9000, 300]);
    let body: Vec<&str> = lines.collect();
    assert_eq!(body.len(), dims[2]);
    let last: Vec<usize> = body
        .last()
        .unwrap()
        .split(' ')
        .map(|x| x.parse().unwrap())
        .collect();
    assert!(last[0] <= 9000 && last[1] <= 300 && last[2] > 0);
    assert!(!a.path().join("DGE.mtx.body.tmp").exists());
}

#[test]
fn test_run_parse_gzip_decompresses_to_plain_mtx() {
    let a = tempfile::tempdir().unwrap();
    let b = tempfile::tempdir().unwrap();
    run_with_threads(small_params(a.path(), 13), 2);
    let mut p = small_params(b.path(), 13);
    p.output.parse_gzip = true;
    run_with_threads(p, 2);
    assert!(!b.path().join("DGE.mtx").exists());
    assert!(!b.path().join("DGE.mtx.gz.body.tmp").exists());
    let mut gz = Vec::new();
    MultiGzDecoder::new(std::fs::File::open(b.path().join("DGE.mtx.gz")).unwrap())
        .read_to_end(&mut gz)
        .unwrap();
    assert!(gz == std::fs::read(a.path().join("DGE.mtx")).unwrap());
}

/// Zero-based `(cell, gene, count)` triplets.
type Triplets = Vec<(usize, usize, u32)>;

/// `(cell, gene, count)` triplets, zero-based, sorted, from mtx text.
///
/// ### Params
///
/// * `text` - The mtx file
/// * `cells_first` - Whether rows are cells
///
/// ### Returns
///
/// `(dims, triplets)` with dims as `(n_cells, n_genes)`.
fn mtx_triplets(text: &str, cells_first: bool) -> ((usize, usize), Triplets) {
    let mut lines = text.lines().skip(1);
    let parse = |l: &str| -> Vec<usize> { l.split(' ').map(|x| x.parse().unwrap()).collect() };
    let d = parse(lines.next().unwrap());
    let mut t: Vec<_> = lines
        .map(|l| {
            let v = parse(l);
            let (c, g) = if cells_first {
                (v[0], v[1])
            } else {
                (v[1], v[0])
            };
            (c - 1, g - 1, v[2] as u32)
        })
        .collect();
    assert_eq!(t.len(), d[2]);
    t.sort_unstable();
    let dims = if cells_first {
        (d[0], d[1])
    } else {
        (d[1], d[0])
    };
    (dims, t)
}

/// `(cell, gene, count)` triplets, sorted, from a cell-major CSR.
///
/// ### Params
///
/// * `indptr` - Row pointers over cells
/// * `indices` - Gene indices
/// * `data` - Counts
///
/// ### Returns
///
/// The triplets.
fn csr_triplets(indptr: &[i64], indices: &[i64], data: &[u32]) -> Triplets {
    let mut t = Vec::with_capacity(data.len());
    for (c, w) in indptr.windows(2).enumerate() {
        for j in w[0] as usize..w[1] as usize {
            t.push((c, indices[j] as usize, data[j]));
        }
    }
    t.sort_unstable();
    t
}

#[test]
fn test_run_h5_and_tenx_match_parse_mtx() {
    check_h5_and_tenx_match_parse_mtx(Some(1));
}

#[test]
fn test_run_uncompressed_h5_and_tenx_match_parse_mtx() {
    check_h5_and_tenx_match_parse_mtx(None);
}

/// Read a whole 1-D Zarr array.
///
/// ### Params
///
/// * `store` - The store
/// * `path` - Absolute array path
///
/// ### Returns
///
/// The values.
fn zarr_1d<T: zarrs::array::ElementOwned>(store: &Arc<FilesystemStore>, path: &str) -> Vec<T> {
    let arr = Array::open(store.clone(), path).unwrap();
    arr.retrieve_array_subset(&arr.subset_all()).unwrap()
}

/// Run once and check that the 10x mtx, both HDF5 layouts and the Zarr
/// store hold exactly the Parse mtx counts, and that the Zarr store's
/// `obs` and `var` equal the h5ad's. The run spans several HDF5 chunks
/// plus a partial tail chunk.
///
/// ### Params
///
/// * `level` - gzip level of both HDF5 layouts and zstd level of the Zarr
///   store, `None` for uncompressed
fn check_h5_and_tenx_match_parse_mtx(level: Option<u8>) {
    let a = tempfile::tempdir().unwrap();
    let mut p = small_params(a.path(), 11);
    p.output.h5ad_compression = level;
    p.output.tenx_h5_compression = level;
    p.output.zarr_compression = level.map(i32::from);
    run_with_threads(p, 2);
    let text = std::fs::read_to_string(a.path().join("DGE.mtx")).unwrap();
    let (dims, parse) = mtx_triplets(&text, true);
    assert_eq!(dims, (9000, 300));
    // More than one HDF5 chunk (2^18 elements) and not a whole number of them.
    assert!(parse.len() > 1 << 18 && parse.len() % (1 << 18) != 0);

    // The 10x mtx is several gzip members back to back.
    let mut text = String::new();
    MultiGzDecoder::new(std::fs::File::open(a.path().join("tenx/matrix.mtx.gz")).unwrap())
        .read_to_string(&mut text)
        .unwrap();
    assert_eq!(mtx_triplets(&text, false), (dims, parse.clone()));

    let f = hdf5::File::open(a.path().join("DGE.h5ad")).unwrap();
    let x = f.group("X").unwrap();
    let shape: Vec<i64> = x.attr("shape").unwrap().read_raw().unwrap();
    assert_eq!(shape, vec![9000, 300]);
    let indptr: Vec<i64> = x.dataset("indptr").unwrap().read_raw().unwrap();
    let indices: Vec<i32> = x.dataset("indices").unwrap().read_raw().unwrap();
    let data: Vec<f32> = x.dataset("data").unwrap().read_raw().unwrap();
    let indices: Vec<i64> = indices.into_iter().map(i64::from).collect();
    let data: Vec<u32> = data.into_iter().map(|v| v as u32).collect();
    assert_eq!(indptr.len(), 9001);
    assert_eq!(csr_triplets(&indptr, &indices, &data), parse);

    let z = Arc::new(FilesystemStore::new(a.path().join("DGE.zarr")).unwrap());
    let zindptr: Vec<i32> = zarr_1d(&z, "/X/indptr");
    let zindices: Vec<i32> = zarr_1d(&z, "/X/indices");
    let zdata: Vec<f32> = zarr_1d(&z, "/X/data");
    let zindptr: Vec<i64> = zindptr.into_iter().map(i64::from).collect();
    let zindices: Vec<i64> = zindices.into_iter().map(i64::from).collect();
    let zdata: Vec<u32> = zdata.into_iter().map(|v| v as u32).collect();
    assert_eq!(zindptr, indptr);
    assert_eq!(csr_triplets(&zindptr, &zindices, &zdata), parse);
    for path in [
        "obs/ExpLibSize",
        "var/GeneMean",
        "var/DEFacGroup2",
        "var/BCVChiFac",
    ] {
        let h: Vec<f64> = f.dataset(path).unwrap().read_raw().unwrap();
        assert_eq!(zarr_1d::<f64>(&z, &format!("/{path}")), h, "{path}");
    }
    for col in ["Batch", "Group", "sample"] {
        let path = format!("obs/{col}/codes");
        let h: Vec<i8> = f.dataset(&path).unwrap().read_raw().unwrap();
        assert_eq!(zarr_1d::<i8>(&z, &format!("/{path}")), h, "{path}");
    }
    let names: Vec<String> = zarr_1d(&z, "/obs/_index");
    assert_eq!((names.len(), &names[0][..]), (9000, "Cell1"));

    let f = hdf5::File::open(a.path().join("matrix.h5")).unwrap();
    let m = f.group("matrix").unwrap();
    let shape: Vec<i32> = m.dataset("shape").unwrap().read_raw().unwrap();
    assert_eq!(shape, vec![300, 9000]);
    let indptr: Vec<i64> = m.dataset("indptr").unwrap().read_raw().unwrap();
    let indices: Vec<i64> = m.dataset("indices").unwrap().read_raw().unwrap();
    let data: Vec<i32> = m.dataset("data").unwrap().read_raw().unwrap();
    let data: Vec<u32> = data.into_iter().map(|v| v as u32).collect();
    assert_eq!(indptr.len(), 9001);
    assert_eq!(csr_triplets(&indptr, &indices, &data), parse);
}
