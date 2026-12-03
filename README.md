# Experimental Framework for Evaluating Spatial RkNN Queries on GPGPU and Ray Tracing Hardware

This repository is associated with a paper under review and contains a framework to evaluate the performance of Reverse k Nearest Neighbors (RkNN) query processing on CPUs, GPUs (CUDA), and ray tracing hardware (NVIDIA OptiX). It provides our ray-tracing and CUDA methods incorporating spatial pruning, implementations of published CPU and GPU algorithms, and scripts to prepare datasets, run all experiments, and reproduce the figures in the paper. Released under the MIT license.

<!-- 
Please cite the paper if you use our code:
```
@inproceedings{TBD,
  title     = {},
  author    = {},
  booktitle = {},
  year      = {},
  pages     = {?--?},
  doi       = {},
  url       = {}
}
```
-->

# Requirements

## Software Dependencies

Before the executables can be compiled, the following packages and SDKs must be installed (on Linux).

- g++ with C++17 support (tested on versions 13 and 15)
- CMake 3.24 or newer
- NVIDIA CUDA Toolkit (tested on versions 13.0 and 13.1; requires compute capability 7.5+ for CUDA 13, or 7.0+ with CUDA 11.7+ for CUDA-only builds)
- [NVIDIA OptiX 9.0 SDK](https://developer.nvidia.com/rtx/ray-tracing/optix) headers and an NVIDIA driver whose supported CUDA version (`nvidia-smi`) is at least as new as the CUDA toolkit (tested on drivers 580 and 615)
- Python 3.9 or newer (standard library only) for dataset preparation, running experiments, and figure generation
- gnuplot 6 (with the `pdfcairo` terminal) and `pdfcrop` (TeX Live) for figure generation

Note: No external C++ libraries (such as Boost) are required. On Ubuntu, we installed the plotting tools with `apt install gnuplot texlive-extra-utils`. See Q&A 1 to build without CUDA or OptiX.

## Hardware

We ran experiments on a system with Ubuntu 26.04, an AMD Ryzen 7 9700X (8-core/16-thread) CPU, 64GB RAM, an NVIDIA GeForce RTX 5090 (32GB VRAM) GPU connected over PCIe 5, and a 1TB SSD. An NVIDIA RTX GPU with hardware ray tracing cores (compute capability 7.5+) is required to run the OptiX methods. See Q&A 4 if your GPU does not have enough VRAM.

# Compilation

1. From the top-level directory of the repository (the one containing `CMakeLists.txt`), generate makefiles in a `build` directory using `CMake`. The project always builds in `Release` mode (`-O3 -funroll-loops -march=native`) and natively targets both the CPU and GPU of the build machine. Point `-DOptiX_ROOT` to your OptiX 9.0 SDK directory (and add `-DCMAKE_CUDA_COMPILER` if `nvcc` is not on your `PATH`).

    ```
    cmake -S . -B build -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DOptiX_ROOT=/path/to/optix-sdk
    ```

2. Compile all executables.

    ```
    cmake --build build -j
    ```

    This produces six executables in `build`: `rknn-optix` (ray-tracing methods), `rknn-cuda` (CUDA methods), `rknn-cpu` (single-threaded CPU baselines), `rknn-build-rtree` (offline R-tree builder), `rknn-prune-stats` (pruning statistics without running queries), and `rknn-index-stats` (index pre-processing time and size).

    Note: To compile CUDA kernels for a specific compute capability instead of `native`, add `-DCMAKE_CUDA_ARCHITECTURES=<cc>` (e.g., `75`, `89`, `120`) to the configure command above.


# Prepare Datasets

All commands in this and the following sections should be run from the top-level directory of the repository. Raw inputs, sampled point sets, and offline R-trees are stored under `data/raw`, `data/points`, and `data/rtree`, respectively.

The table below lists the datasets used in the paper (all use the USA road network's 5,777,204 × 2,412,057 coordinate extent at 10^-5 degree resolution).

| Dataset | Description | Source |
|---------|-------------|--------|
| `USA` | 23,947,347 road network vertices (from the 9th DIMACS Implementation Challenge), sampled disjointly into facilities and users | [Zenodo](https://doi.org/10.5281/zenodo.24616046) |
| `uniform` | Uniformly distributed points over the USA frame (synthetic twin for `vary_k`) | Generated automatically |
| `USA_<kind>` | Real-world OpenStreetMap POIs mapped to USA vertices (`courthouse`: 2,161; `hospital`: 11,417; `post_office`: 21,319; `school`: 160,525), used by `poi` | [Zenodo](https://doi.org/10.5281/zenodo.24616046) |

1. Download and unpack the raw dataset archive from [Zenodo](https://doi.org/10.5281/zenodo.24616046) into `data/raw/`. The script below downloads `gpu_rknn_exp_data.tar.gz`, checks it against its MD5 checksum on Zenodo, unpacks it into `data/raw/`, and verifies the unpacked files against `SHA256SUMS`.

    ```
    python3 tools/download_data.py
    ```

    Note: Using `tools/download_data.py` is optional (`tools/gen_dataset.py` and `tools/run.py prepare` are completely offline). To download the archive by hand instead, save `gpu_rknn_exp_data.tar.gz` into `data/raw/` and run the commands below in `data/raw/` (or run `python3 tools/download_data.py --unpack ARCHIVE`). Alternatively, if you already have the raw files (`USA-road-d.USA.co` or `.co.gz`, and `USA_rw_pois/USA_<kind>.co` for the `poi` experiment), place them directly in `data/raw/` and skip this step.

    ```
    tar -zxvf gpu_rknn_exp_data.tar.gz
    sha256sum -c SHA256SUMS
    ```

2. Generate all point files and build the offline `.rtree` files required by the experiments. This step runs completely offline from `data/raw/` and skips point sets and R-trees that already exist.

    ```
    python3 tools/run.py all prepare
    ```

    Note: To prepare data for a single experiment row instead of all experiments, replace `all` with the row name (e.g., `python3 tools/run.py vary_k prepare`).

3. **Optional:** If you would like to run experiments on other DIMACS road networks or custom point counts, place `USA-road-d.<region>.co` (or `.co.gz`) in `data/raw/` and invoke `tools/gen_dataset.py` (`dimacs`, `poi`, or `uniform`) and `build/rknn-build-rtree` directly (pass `--help` to either for options).

Facilities and users are separate `.pts` and `.rtree` files in the input's coordinate frame (the binaries refuse to pair files with different frames). Sampling is seeded (`--seed`), so:
- facilities and users are disjoint (except for `uniform`),
- varying `|F|` leaves the user set unchanged (and vice versa), so files are reused across sweeps,
- smaller sets are subsets of larger ones, and
- the same seed gives the same sets on any machine and Python version.


# Run Experiments

The following instructions describe the step-by-step procedure to reproduce all experiments and figures from the paper. All experiments, parameter sweeps, method groups, and figures are configured in `tools/experiments.py`. Unless varied by an experiment, the default setting is the USA road network with |F| = 1,000 facilities, |U| = 10^6 users, k = 10, 1,000 queries, and Morton user ordering.

Each `tools/run.py` step below accepts either `all` or a single experiment row name (run `python3 tools/run.py --help` to list all rows, and pass `--dry-run` to print commands without running them).

1. Build the cone tessellation binaries: each non-default configuration is compiled into its own directory under `build-cone/` with the same CMake options as `build/`. `all time` and `all index` include the `cone` rows and stop until these exist.

    ```
    python3 tools/run.py all build
    ```

2. Run the timed query, phase-breakdown, and index construction experiments, writing CSVs to `results/`. For consistent timings, run on an idle GPU with persistence mode enabled (`sudo nvidia-smi -pm 1`; see Q&A 6). Run the three commands one at a time:

    Timed queries (`results/<row>.csv`):

    ```
    python3 tools/run.py all time
    ```

    Phase breakdowns (`results/<row>_phases.csv`):

    ```
    python3 tools/run.py all phases
    ```

    Index construction (`results/<row>_index.csv`):

    ```
    python3 tools/run.py all index
    ```

3. Run the pruning breakdown counts. This measures how many users each pruner rejects, accepts, and leaves undecided without timing queries, so multiple processes can run in parallel using `-j`.

    ```
    python3 tools/run.py all breakdown -j 8
    ```

4. Check that all timed and phase-breakdown runs match `cuda-scan` on every query (see Verify Methods).

    ```
    python3 tools/run.py all check
    ```

5. Generate all figures. This reduces the CSVs in `results/` into `.dat` files under `plots/dat/` and creates cropped PDF figures in `plots/` (`plots/GROUP-EXPERIMENT-KIND-DATASET.pdf`, plus shared keys `plots/key-*.pdf`).

    ```
    python3 tools/figures.py
    ```

    Note: You can recreate figures for specific experiments or method groups without re-running experiments, e.g.:

    ```
    python3 tools/figures.py vary_k -g HEADLINE
    ```

6. **Optional:** You can also invoke any of the three method binaries directly for ad-hoc tests. All three accept the same options, and `--list` prints the methods compiled into that binary.

    ```
    build/rknn-optix --list
    build/rknn-optix -m rt-cone-slice -f data/rtree/USA_fac_n1000_s1_fanout16.rtree -u data/rtree/USA_usr_n1000000_s1_fanout128.rtree -k 1,5,10,15,20,25 --nq 1000 --order morton -o results/example.csv
    ```

## Re-running Experiments

`tools/run.py` skips measurements already complete in `results/` (and warns how many it skipped), so an interrupted run resumes if you repeat the same command. To re-run from scratch, or to get single-session numbers after an interruption, move `results/` (or the affected row's outputs) aside first and repeat Steps 2–5:

```
mv results results_$(date +%F)
```

If you modified source code, rebuild `build/` (`cmake --build build -j`) and `build-cone/` (Step 1) before re-running.


# Measurement Protocol

All method binaries share one driver (`src/driver/driver.cpp`) and protocol:

- Indexes are memory-resident during query execution. Loading `.rtree` files, applying `--order morton`, and running `build()` (GPU uploads, RT-Cone's BVH build, and scratch allocations) are excluded from CSV query times; `build()` time is printed to stderr only, and index pre-processing costs are measured separately by `rknn-index-stats`.
- Reported query times (`total_s`) include all query-specific work: host filtering, query-specific GPU uploads, per-query BVH construction (`rt-rknn` and `rt-infzone`), verification, and copying results back to main memory.
- GPU methods return a per-user bitmask (copied to main memory) and CPU methods return a list of RkNN user indices; each uses its native format rather than forcing a conversion that would penalize one side.
- Each run executes one untimed warm-up query, followed by `nq` timed queries with only lightweight result hashing and CSV logging in between. Queries are taken in order from the facility file; when `nq > |F|`, whole passes over all facilities are repeated (requiring `nq` to be a multiple of `|F|`).
- `tools/run.py` launches a separate process per `(dataset, method)` to isolate state, iterating over datasets in the outer loop and methods in the inner loop so methods for the same plot point run back-to-back in one GPU session.
- Timing runs never pass `--phases`, `--verify`, or `--dump`, as each adds work to or between timed queries. Phase times (`filter_s` and `verify_s`) are collected in a separate `--phases` run on the host clock without extra synchronization; all GPU work (including uploads and per-query BVH builds) is issued and timed in `verify_s`.


# Verify Methods

All correctness verification is anchored to `cuda-scan`, which is itself checked against a brute-force CPU scan. Every result row records an order-independent hash of the answer set, verified across all timed and phase-breakdown runs by `python3 tools/run.py all check` (Run Experiments, Step 4).

1. Run the unit and soundness test suite with `ctest`. This builds small bulk-loaded and pointer-based R-trees from `tests/data/` into `build/tests/` and checks `cuda-scan`, all CPU methods, all pruners' soundness, the 64-bit sector arithmetic used by `rt-infzone`, and deterministic dataset sampling.

    ```
    ctest --test-dir build --output-on-failure
    ```

2. To inspect mismatches on individual queries, pass `--verify` to `rknn-cuda` or `rknn-optix`. This compares every query's output against `cuda-scan` in-process and prints any missed or extra user IDs on the first mismatch (shown below on the small test trees built by `ctest`).

    ```
    build/rknn-optix -m rt-cone-slice -f build/tests/data/uniform_1000x1000_fac_n20_s1_fanout4.rtree -u build/tests/data/uniform_1000x1000_usr_n200_s1_fanout4.rtree -k 1,2,3 --nq 10 --verify
    ```

    For CPU methods (or cross-binary comparisons), pass `--dump DIR` to write sorted answer user IDs per `(k, q)` and compare two runs with `diff -r`.


# Methods

The framework implements 18 methods across three executables.

## Framework GPU Pipeline+Filter Variants

| Pruner | RT, test in ray generation (`rknn-optix`) | RT, test in CUDA pre-pass (`rknn-optix`) | CUDA scan (`rknn-cuda`) |
|--------|-------------------------------------------|------------------------------------------|-------------------------|
| None | `rt-cone` | | `cuda-scan` |
| Six-regions | `rt-cone-sixr` | | `cuda-scan-sixr` |
| 12-Region | `rt-cone-12r` | | `cuda-scan-12r` |
| SLICE | `rt-cone-slice` | `rt-cone-slice-cudapre` | `cuda-scan-slice` |
| TPL++ | `rt-cone-tplpp` | | `cuda-scan-tplpp` |

## Published Methods and Direct GPU Ports

- `rt-rknn` (`rknn-optix`): re-implementation of RT-RkNN [2]
- `cpu-slice`, `cpu-infzone`, `cpu-tplpp` (`rknn-cpu`): single-threaded CPU baselines (SLICE, InfZone, and TPL++)
- `cuda-infzone` (`rknn-cuda`): InfZone with host influence-zone construction and a CUDA containment kernel
- `rt-infzone` (`rknn-optix`): InfZone with host influence-zone construction and ray-traced containment
- `cuda-slice` (`rknn-cuda`): SLICE with host filtering and a CUDA verification kernel

Note: In the paper's experiments, each method runs on its filter's fixed `(facility, user)` R-tree fanout pair (configured in `FILTER_FANOUTS` in `tools/experiments.py`). We referred to the code made available by Yang et al. [1] while implementing the CPU baselines.


# Directory Structure

The C++, CUDA, and OptiX source code lives under `src/`, while Python experiment scripts, plotting scripts, tests, and CMake modules live in their own top-level subdirectories.

```
├── CMakeLists.txt
├── src/
│   ├── core/                 # Point sets, datasets, Morton order, exact geometry, timer, CSV output
│   ├── index/                # Bulk-loaded static R-tree, pointer-based R*-tree, .rtree I/O
│   ├── prune/                # Spatial pruners (none, sixr, 12r, slice, tplpp)
│   ├── engine/               # Ray-tracing cone scene/OptiX engine (rt/) and CUDA scan engine (scan/)
│   ├── methods/              # Published methods, GPU ports, and method registry
│   ├── shared/               # Shared algorithm components (influence zone, SLICE verify, bisector tests)
│   ├── cuda/                 # CUDA device buffers and result readback helpers
│   ├── optix/                # Thin OptiX 9 host wrapper and embedded IR loader
│   ├── driver/               # Shared CLI, measurement protocol, and binary entry points
│   └── tools/                # rknn-build-rtree, rknn-prune-stats, and rknn-index-stats
├── tools/
│   ├── download_data.py      # Optional Zenodo archive downloader and checksum verifier
│   ├── datasets.py           # Dataset specs and file naming
│   ├── gen_dataset.py        # Offline DIMACS, POI, and uniform point set generator
│   ├── experiments.py        # Experiment sweeps, method groups, and figure definitions
│   ├── run.py                # Runs data preparation, cone builds, experiments, and hash checks
│   ├── figures.py            # Reduces CSVs to .dat files and generates cropped PDF figures
│   └── test_gen_dataset.py   # Deterministic dataset sampling test (run by ctest)
├── plots/                    # gnuplot scripts (.gp), generated .dat files, and output figures
├── tests/                    # CTest unit/soundness tests and small test point sets
└── cmake/                    # OptiX discovery and build-time OptiX IR embedding modules
```

Note: The `data/` and `results/` directories (and `build-cone/` for the `cone` experiment) are created automatically when running `tools/run.py`.


# Q&A

1. **Can I build without OptiX or without a CUDA GPU?**

    Yes. Pass `-DRKNN_BUILD_OPTIX=OFF` to skip `rknn-optix` and `rknn-index-stats` (no OptiX SDK needed), or `-DRKNN_BUILD_CUDA=OFF -DRKNN_BUILD_OPTIX=OFF` to build only `rknn-build-rtree` and `rknn-cpu` on a machine without CUDA. With a partial build, `tools/run.py` refuses to run (it needs all three method binaries), so run `ctest` and call `tools/gen_dataset.py`, `build/rknn-build-rtree` and the built binaries directly.

2. **Compilation fails on Ubuntu 26.04 with CUDA 13.0, or OptiX fails to load IR at runtime. What can I do?**

    CUDA 13.0's headers conflict with glibc 2.43's `rsqrt` declaration on Ubuntu 26.04; use CUDA 13.1 (e.g., Ubuntu's CUDA 13.1 package), which carries the fix. At runtime, the NVIDIA driver compiles the OptiX IR emitted by `nvcc` and rejects IR from a newer CUDA toolkit. Ensure that the CUDA version reported by `nvidia-smi` is at least as new as your `nvcc` version (for example, driver 580 with CUDA 13.0 cannot load IR built with CUDA 13.1).

3. **Why does `tools/run.py` stop with a PCIe link generation error?**

    Before `time`, `phases`, and `index` runs, `tools/run.py` checks via `nvidia-smi` that the GPU's PCIe link is running at the highest generation supported by both the GPU and the host, as every query copies its answer across the link. If the link negotiated a lower generation at boot, rebooting usually restores full speed. On a system whose GPU is not attached over PCIe, remove the `check_pcie()` call in `tools/run.py`.

4. **I don't have 32GB of GPU VRAM. Can I still run the experiments?**

    Most experiments fit well under 32 GB. VRAM peaks while OptiX builds the cone scene's BVH, highest at large `|F|` (figures exclude driver and context overhead):

    - `vary_facilities` at `|F| = 100,000`: about 10 GB
    - `poi`'s `school` set (`|F| = 160,525`): about 17 GB
    - the `cone` sweep at `|F| = 100,000`: about 21 GB for `(32, 1.25)` and 24 GB for `(16, 1.1)`

    For a smaller GPU, edit `tools/experiments.py`: remove `"school"` from `POI_KINDS` and comment out those two `CONE` entries, and below 12 GB also drop `100_000` from `FACILITIES`. Or run individual rows via `tools/run.py`.

5. **Can running experiments on a GPU that also drives the display affect timings?**

    Yes. Many queries complete in tens of microseconds, so a desktop compositor or GPU-accelerated applications sharing the GPU can add timing jitter and consume VRAM. We drove the display from the CPU's integrated GPU so the RTX 5090 remained dedicated to experiments. If an iGPU or headless setup is unavailable, closing GPU-accelerated applications or running from a text console or over SSH minimizes interference.

6. **Why does `tools/run.py` warn that persistence mode is off?**

    Because `tools/run.py` launches a fresh process per `(dataset, method)`, having persistence mode off allows the NVIDIA driver to tear down and re-initialize the GPU between processes (especially on headless systems or when another GPU drives the display). Enable it with `sudo nvidia-smi -pm 1` (or configure `nvidia-persistenced` to persist across reboots).


# References

1. Shiyu Yang, Muhammad Aamir Cheema, Xuemin Lin, and Wei Wang. 2015. Reverse k nearest neighbors query processing: experiments and analysis. Proc. VLDB Endow. 8, 5 (2015), 605–616.

2. Zhengyang Bai, Peng Chen, and Mohamed Wahib. 2026. RT-RkNN: Reverse k Nearest Neighbor Queries as a Graphics Ray Casting Problem. Proc. VLDB Endow. 19, 9 (2026), 1963–1976.
