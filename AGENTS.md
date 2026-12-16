# Agent instructions

Read by Claude Code (via `CLAUDE.md`), Codex and other agents that honour
`AGENTS.md`. Humans are welcome too. One maintainer, Gregor, works on this
repo, and he often runs several agent sessions on it in parallel, so assume
another session may be changing things.

## What this is

A streaming Rust port of splatter's Splat simulator (`splatSimulate`), shipped as a binary: `splatter-sc <params.json>`. The library target exists for the binary and the tests; it is not a stable API. Paths (`method = "paths"`) and `dropout.type = "cell"` are not ported and are rejected in `resolve()`.

## Commands

```sh
cargo build --release                       # links system libhdf5 (HDF5_DIR or pkg-config)
cargo build --release --features hdf5-static  # builds HDF5 from source, as CI does
cargo test --release                        # unit, pipeline and medium R parity tiers
cargo test --release --features large-scale-tests  # adds the large R parity fixtures
cargo test --release --test r_parity test_r_parity_validity_matches_r  # one test
cargo clippy --all-targets
cargo fmt                                   # the repo is fmt-clean; keep it that way
RAYON_NUM_THREADS=4 ./target/release/splatter-sc params.json
Rscript tests/r_parity/make_reference.R [extra R lib path]  # regenerate fixtures, from repo root
```

CI calls the reusable workflows in `bixverse/actions` (`rust-test.yml`, `rust-release.yml`, `rust-binary-release.yml`) with `--features hdf5-static`. Tests and release binaries cover macOS, Linux and Windows; no GPU lane.

## Architecture

Pipeline in `src/lib.rs::run`:

1. `params.rs`: JSON with splatter's own key names (`mean.shape`, `batchCells`, ...). It is a superset of `jsonlite::toJSON(getParams(p, slotNames(p)), auto_unbox = TRUE, digits = NA)`, so an R `SplatParams` dump loads directly. Extra keys: `method`, `output`, and `batch.groupProb` (not in splatter). `deny_unknown_fields` is on. `resolve()` mirrors splatter's `setParams`/`expandParams`/`setValidity`: expands length-one vectors, rescales `group.prob`, falls back from `groups` to `single` with one group, and draws and stores a seed if absent. Everything downstream assumes resolved params.
2. `genes.rs`: per-gene truth drawn once (base means, outliers, batch and DE factors, BCV chi-squared factor). `Profiles` precomputes the normalised mean profile per (batch, group) pair so the per-cell normaliser of `BaseCellMeans` is never recomputed.
3. `cells.rs`: per-cell metadata (batch, group, library size) drawn up front for all cells; `lib.norm` needs the global min. `simulate_chunk` then produces counts for a cell range as cell-major CSR. Low means (`<= INVERSION_MAX_MEAN`) draw the gamma-Poisson count by negative binomial inversion; higher ones use gamma plus Poisson.
4. `lib.rs::run`: windows of `threads * CHUNKS_PER_THREAD` chunks of `CELL_CHUNK = 256` cells are simulated and encoded in parallel, then sent over a depth-one channel to a single writer thread. Peak memory is independent of the cell count.
5. `output/`: one `Sink` per layout:
   - `parse` and `tenx_mtx`: MatrixMarket text, encoded on the worker threads by `encode` (gzip members for 10x, and for Parse with `parse_gzip`). MatrixMarket headers need the final nnz, so the mtx sinks write the body to a temp file and copy it behind the header in `finish`.
   - `h5ad`, `tenx_h5` and `zarr`: streamed `data`/`indices` go through `H5Encoder` (`output/h5.rs`). It cuts each window into fixed-length chunks and encodes them on the pool with the dataset's `ChunkCodec`: shuffle plus zlib for HDF5, zstd for Zarr inner chunks. The HDF5 sinks store chunks with `H5Dwrite_chunk`; `ZarrSink` appends them to shard files through `ShardWriter` and writes each shard's index when it fills. Element types and codecs (`Data`, `Indices`, `SHUFFLE` and the zstd level per sink module) must match what the encoder applied.
   - `h5ad` and `zarr` share `tables::Frames` for `obs`/`var`, so both write identical frames. Their `X` chunk (and Zarr shard) lengths come from `Simulation::nnz_hint`, an nnz estimate from chunk 0, because h5py and zarr-python size them from the final nnz.
   - `zarr` uses zarrs for metadata and the small arrays, then builds the root's consolidated metadata from the `zarr.json` files on disk (zarrs' own serialises codecs in a form zarr-python rejects, and in `HashMap` order).
   - Every run also writes `params_used.json`, `cells_truth.tsv.gz` and `genes_truth.tsv.gz`, using splatter's `colData`/`rowData` column names.

The HDF5 and Zarr layouts mirror what the original tools write (Cell Ranger's h5py writer, `anndata.write_h5ad(compression="gzip")`, scanpy's `sc.write(..., ext="zarr")` with anndata 0.13 and zarr-python 3). Check a layout change against the real tool by running it (`uv run --with anndata --with zarr --with scanpy`), never from memory.

## Invariants

- RNG: ChaCha8 with fixed streams per seed (`STREAM_GENES`, `STREAM_CELLS`, `STREAM_CHUNK0 + i`). Output is identical across thread counts. Changing `CELL_CHUNK`, stream indices or the order of draws inside a stream changes every simulated count for a given seed.
- The random stream does not match R. Parity with splatter is distributional, not bitwise.
- Output files are byte-identical across thread counts, the HDF5 files excepted (libhdf5 stores modification times). Anything serialised from a `HashMap` breaks this; sort first.
- `!(x > 0.0)` style comparisons are deliberate (catch NaN); the clippy lint is allowed crate-wide.
- Where validation deliberately differs from R (e.g. `mean.shape`/`mean.rate` strictly positive, `bcv.df > 0`), the reason sits in a comment next to the check.
- Zarr chunks are written little-endian from native bytes; a const assert in `output/h5.rs` refuses big-endian targets.

## Tests

- `tests/pipeline.rs`: end-to-end reproducibility and thread-count independence across all five layouts; the 10x mtx, both HDF5 layouts and the Zarr store must hold exactly the Parse mtx counts.
- `tests/r_parity.rs`: three tiers against fixtures in `tests/fixtures/r_parity/` (generated with splatter 1.37.1, see `VERSION`):
  1. params expand like R, and Rust accepts exactly the parameter sets R accepts (`validity_cases.json`);
  2. exact: given R's gene truth and cell metadata, `BaseCellMeans` and `BCV` match to `1e-10` (small fixtures);
  3. distributional: two-sample KS at `alpha = 0.001` on medium fixtures, large behind `large-scale-tests`.
- New settings go into `make_reference.R` and the `SETTINGS` list in `r_parity.rs` together; commit the regenerated fixtures.
- Chunk-size heuristics (`h5::guess_chunk`, `zarr::guess_chunk`, `zarr::chunks_per_shard`) are tested against values from running h5py and zarr-python. Regenerate those by running the Python, not by hand.

## What's tracked outside this file

- User-facing docs, parameters and layouts: `README.md`.
- Change history: `CHANGELOG.md`.

## Style guides

Read the matching guide before writing or reviewing code:

- Rust: [.claude/skills/rust-style/SKILL.md](.claude/skills/rust-style/SKILL.md)

Counts and per-gene state are `f64`/`u32` by design: the simulator mirrors splatter's double-precision draws, so the guide's generic-float rule does not apply to the simulation code.

## How to write code here

### Decision ladder

Before writing anything, walk down this list and stop at the first yes:

1. Does this need to exist? No: skip it (YAGNI).
2. Does the stdlib do it? Use it.
3. Does a native platform feature do it? Use it.
4. Does an installed dependency (hdf5, zarrs, flate2, zstd, rayon) do it? Use it.
5. Is it one line? Write one line.
6. Only then: the minimum that works.

### Rules

- KISS. No needless abstraction, no helpers that wrap one call, no being clever for its own sake.
- No Java. No trait or class hierarchies for their own sake, no `*Manager`, `*Factory`, `*Service`. Plain functions and flat data first; a trait earns its place when there are two real implementations.
- Write only the code the task asks for. No speculative options, scaffolding or tests nobody asked for. Doc comments are not optional, see the style guide.
- Comments are rare: gotchas, invariants, non-obvious decisions. Never narrate the code, never leave tombstones for removed code. Delete dead code outright.
- If a docstring and the function body disagree, the body wins: fix the docstring.
- Do not guess APIs or signatures. Read the source, including dependencies in `~/.cargo/registry`, or ask. If a file is truncated or the task is unclear, ask.
- Do not touch `README.md` or `CHANGELOG.md` unless asked. If a change alters behaviour, output layout or performance, say which docs are now out of date.
- Measure before claiming. Nothing is faster, fixed or working until a number or a passing test says so. Reference values from R or Python come from running them, never from memory.
- British English everywhere: `normalise`, `behaviour`, `serialise`.
- No emojis. No em dashes as punctuation.

## Working together

- One branch (or worktree) per task. Never push to `main`, never merge, never publish or bump versions unless asked. Gregor reviews and merges.
- Commit once the change builds and its tests pass. One-line messages, no body: `feat: ...`, `fix: ...`, `refactor: ...`, `docs: ...`, `test: ...`.
- Before planning, before each commit and before handing back, check `main` for drift (`git log --oneline HEAD..main`) and rebase if it moved. On conflicts, stop and ask.
- Benchmarks only count on a quiet machine. Announce a timing run to the other sessions on the machine, run nothing heavy during someone else's run, and mark numbers from an overlapping run as suspect.
