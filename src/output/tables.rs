//! Names and ground-truth tables, using splatter's `colData` / `rowData`
//! column names.

use std::io::Write;

use crate::cells::CellMeta;
use crate::genes::GeneTruth;
use crate::params::{Method, SplatParams};

/////////////
// Helpers //
/////////////

/// Cell name as splatter writes it.
///
/// ### Params
///
/// * `i` - Zero-based cell index
///
/// ### Returns
///
/// `Cell<i + 1>`.
pub fn cell_name(i: usize) -> String {
    format!("Cell{}", i + 1)
}

/// Gene name as splatter writes it.
///
/// ### Params
///
/// * `g` - Zero-based gene index
///
/// ### Returns
///
/// `Gene<g + 1>`.
pub fn gene_name(g: usize) -> String {
    format!("Gene{}", g + 1)
}

/// Categorical codes in pandas' narrowest signed type for the number of
/// categories, which is what anndata stores.
pub(crate) enum Codes {
    /// Fewer than `i8::MAX` categories
    I8(Vec<i8>),
    /// Fewer than `i16::MAX` categories
    I16(Vec<i16>),
    /// Anything larger
    I32(Vec<i32>),
}

impl Codes {
    /// Narrow zero-based codes.
    ///
    /// ### Params
    ///
    /// * `codes` - Zero-based category per row
    /// * `k` - Number of categories
    ///
    /// ### Returns
    ///
    /// The codes in the narrowest type pandas picks for `k`.
    pub(crate) fn new(codes: &[u32], k: usize) -> Self {
        if k < i8::MAX as usize {
            Self::I8(codes.iter().map(|&c| c as i8).collect())
        } else if k < i16::MAX as usize {
            Self::I16(codes.iter().map(|&c| c as i16).collect())
        } else {
            Self::I32(codes.iter().map(|&c| c as i32).collect())
        }
    }
}

/// A categorical `obs` column.
pub(crate) struct Categorical {
    /// Column name
    pub name: &'static str,
    /// Codes per cell
    pub codes: Codes,
    /// Category labels
    pub categories: Vec<String>,
}

/// `obs` and `var` of the AnnData layouts, independent of the container.
pub(crate) struct Frames<'a> {
    /// Cell names
    pub obs_index: Vec<String>,
    /// `obs` column order
    pub obs_order: Vec<String>,
    /// Categorical `obs` columns
    pub obs_categorical: Vec<Categorical>,
    /// Float `obs` columns
    pub obs_numeric: Vec<(String, &'a [f64])>,
    /// Gene names
    pub var_index: Vec<String>,
    /// Float `var` columns, in column order
    pub var_numeric: Vec<(String, &'a [f64])>,
}

impl<'a> Frames<'a> {
    /// Assemble `obs` (splatter's cell truth plus `sample`, a copy of
    /// `Batch` and the benchmark's batch key) and `var` (the gene truth).
    ///
    /// ### Params
    ///
    /// * `params` - Resolved parameters
    /// * `cells` - Cell metadata
    /// * `genes` - Gene truth
    ///
    /// ### Returns
    ///
    /// The frames.
    pub(crate) fn new(params: &SplatParams, cells: &'a CellMeta, genes: &'a GeneTruth) -> Self {
        let groups = params.method == Method::Groups;
        let mut obs_order = vec!["Batch".to_string()];
        if groups {
            obs_order.push("Group".into());
        }
        obs_order.extend(["ExpLibSize".into(), "sample".into()]);

        let batches: Vec<String> = (1..=params.n_batches())
            .map(|b| format!("Batch{b}"))
            .collect();
        let k = batches.len();
        let mut obs_categorical = vec![
            Categorical {
                name: "Batch",
                codes: Codes::new(&cells.batch, k),
                categories: batches.clone(),
            },
            Categorical {
                name: "sample",
                codes: Codes::new(&cells.batch, k),
                categories: batches,
            },
        ];
        if groups {
            let labels: Vec<String> = (1..=params.n_groups())
                .map(|k| format!("Group{k}"))
                .collect();
            obs_categorical.push(Categorical {
                name: "Group",
                codes: Codes::new(&cells.group, labels.len()),
                categories: labels,
            });
        }

        let mut var_numeric: Vec<(String, &[f64])> = vec![
            ("BaseGeneMean".into(), &genes.base_gene_mean),
            ("OutlierFactor".into(), &genes.outlier_factor),
            ("GeneMean".into(), &genes.gene_mean),
        ];
        for (b, v) in genes.batch_fac.iter().enumerate() {
            var_numeric.push((format!("BatchFacBatch{}", b + 1), v));
        }
        for (k, v) in genes.de_fac.iter().enumerate() {
            var_numeric.push((format!("DEFacGroup{}", k + 1), v));
        }
        var_numeric.push(("BCVChiFac".into(), &genes.bcv_chi_fac));

        Self {
            obs_index: (0..cells.n_cells()).map(cell_name).collect(),
            obs_order,
            obs_categorical,
            obs_numeric: vec![("ExpLibSize".into(), &cells.exp_lib_size)],
            var_index: (0..genes.n_genes()).map(gene_name).collect(),
            var_numeric,
        }
    }
}

/// Per-cell truth table: id, batch, group (groups mode only, as splatter),
/// expected library size.
///
/// ### Params
///
/// * `params` - Resolved parameters
/// * `cells` - Cell metadata
/// * `sep` - Field separator
/// * `id_col` - Header of the id column (`Cell`, or `bc_wells` for Parse)
/// * `batch_col` - Header of the batch column (`Batch`, or `sample` for Parse)
///
/// ### Returns
///
/// The table as bytes, with a header line.
pub fn cell_table(
    params: &SplatParams,
    cells: &CellMeta,
    sep: char,
    id_col: &str,
    batch_col: &str,
) -> Vec<u8> {
    let groups = params.method == Method::Groups;
    let mut out = Vec::with_capacity(cells.n_cells() * 40);
    write!(out, "{id_col}{sep}{batch_col}").unwrap();
    if groups {
        write!(out, "{sep}Group").unwrap();
    }
    writeln!(out, "{sep}ExpLibSize").unwrap();
    for c in 0..cells.n_cells() {
        write!(out, "Cell{}{sep}Batch{}", c + 1, cells.batch[c] + 1).unwrap();
        if groups {
            write!(out, "{sep}Group{}", cells.group[c] + 1).unwrap();
        }
        writeln!(out, "{sep}{}", cells.exp_lib_size[c]).unwrap();
    }
    out
}

/// Per-gene truth table: `Gene`, `BaseGeneMean`, `OutlierFactor`,
/// `GeneMean`, `BatchFacBatch<b>`, `DEFacGroup<k>`, and `BCVChiFac`, which
/// splatter does not store but is part of the truth.
///
/// ### Params
///
/// * `genes` - Gene truth
/// * `sep` - Field separator
///
/// ### Returns
///
/// The table as bytes, with a header line.
pub fn gene_table(genes: &GeneTruth, sep: char) -> Vec<u8> {
    let mut out = Vec::with_capacity(genes.n_genes() * 80);
    write!(out, "Gene{sep}BaseGeneMean{sep}OutlierFactor{sep}GeneMean").unwrap();
    for b in 0..genes.batch_fac.len() {
        write!(out, "{sep}BatchFacBatch{}", b + 1).unwrap();
    }
    for k in 0..genes.de_fac.len() {
        write!(out, "{sep}DEFacGroup{}", k + 1).unwrap();
    }
    writeln!(out, "{sep}BCVChiFac").unwrap();
    for g in 0..genes.n_genes() {
        write!(
            out,
            "Gene{}{sep}{}{sep}{}{sep}{}",
            g + 1,
            genes.base_gene_mean[g],
            genes.outlier_factor[g],
            genes.gene_mean[g]
        )
        .unwrap();
        for v in genes.batch_fac.iter().chain(&genes.de_fac) {
            write!(out, "{sep}{}", v[g]).unwrap();
        }
        writeln!(out, "{sep}{}", genes.bcv_chi_fac[g]).unwrap();
    }
    out
}
