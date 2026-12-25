# Tenon

Tenon is a Rust engine for LEGO geometry search, model verification, kinematics, and differentiable pose optimization.

On Apple Silicon, Tenon searches 5,241 LDraw parts against a 3D target surface in 23–56 ms, checks a 1,300-part model for solid overlaps and mated joints in 15–19 ms, matches 2D silhouettes in under 10 ms, and optimizes coupled multi-part assemblies with reverse-mode automatic differentiation in 130 ms. It runs as a CLI binary, a stateful MCP server, a C shared library (`libtenon`), and a zero-copy Python/NumPy package.

---

## Demos

### 3D surface search

`tenon search-surface` scores tens of thousands of catalog poses against a target point cloud and outward anchor normals, then refines the top hits with 12-iteration analytic ICP.

![3D surface search on the NSR500V motorcycle fairing](docs/images/surface-search-demo.png)

### Differentiable multi-part pose optimization

`tenon optimize-assembly` jointly refines 6-DOF part poses against target surfaces, shared seam sockets, fixed-obstacle SDF repulsion, and inter-part clearance. Its reverse-mode `@grad` gradients come from [Laminate](https://github.com/electricshipwrights/laminate) and agree with central finite differences to `2.36e-11` relative error.

![Differentiable multi-part pose optimization before and after](docs/images/assembly-opt-demo.png)

### 2D silhouette matching

`tenon search-outline` matches a 2D polygon in LDraw units (LDU) against orthographic part views, filtering by radial Fourier descriptors before scoring exact rotated IoU over 64×64 bit-packed masks.

![2D silhouette matching against orthographic atlas views](docs/images/outline-search-demo.png)

---

## Capabilities

- **Pluggable compute backends**: `tenon-metal` executes native `objc2-metal` shaders on Apple Silicon with 32-lane SIMD-group lockstep kernels (zero threadgroup memory or barriers) and dedicated 3-DOF symmetric and 6-DOF free ICP pipelines (`MTLMathMode::Safe`). `tenon-cpu` runs on Linux, macOS, and Windows via Rayon with exact `round_ties_even()` parity against Metal `rint()`. `tenon-laminate` compiles `.lam`/`.lay` kernels into checked-in C99 and Metal sources (requiring neither Go nor `lam` to build) and powers `@grad` assembly optimization. Custom backends (Vulkan/`wgpu`, CUDA) need only three `ComputeBackend` methods: `prepare_surface`, `score_coarse`, and `refine_batch`.
- **Memory-mapped binary catalog (`parts.atlas` v6)**: `tenon build-atlas` compiles an LDraw library into one 64-byte-aligned binary file that memory-maps and validates in under 1 ms. Each part stores 16-byte octahedral skin samples, 64×64 orthographic silhouette masks, connectors, and solid collision boxes up to ±2,048 LDU, with ray-parity solidization for open meshes.
- **Clean-room geometry and 18 joint kinds**: Tenon extracts every connector and solid box directly from open CC-BY-4.0 LDraw `.dat` primitives. `tenon check` verifies solid-box overlaps and detects studs, anti-studs, Technic pins and holes, axles and axle holes, bars and clips, tow balls and sockets (with 38° jaw-wall cone frames), 12.8 and 22.9 LDU ball joints, click/finger/tilt hinges, meshing spur and bevel gears, Technic chain links and sprockets, and tyres on wheel rims.
- **Kinematics and mounting solvers**: Query unmated connectors with unobstructed insertion corridors (`free-connectors`), solve tilted 2D Technic mounts (`solve_two_pins`, `solve_pin_and_link`) and 2- or 3-ball tow-ball mounts (`solve_ball_mount`), sweep steering forks or hinges through their full travel (`check-sweep`), and test infinitesimal rigidity and degrees of freedom (`check-mobility`).
- **CLI, MCP, C ABI, and Python**: Use the `tenon` CLI for one-shot commands, `tenon mcp` for persistent stateful sessions over stdio, `libtenon` (panic-safe C ABI v3) from any native host, or `python/tenon` for zero-copy NumPy calls.

---

## Architecture

```mermaid
flowchart LR
    LD["LDraw .dat/.ldr/.mpd + Rebrickable CSV"] --> LDraw["tenon-ldraw (parser & 18 connector extractors)"]
    LDraw --> Atlas["tenon-atlas (atomic parts.atlas v6 mmap + solidizer)"]
    Atlas --> Core["tenon-core (SurfaceGrid EDT, coset dedup, ComputeBackend)"]
    Core --> Metal["tenon-metal (Apple Silicon 32-lane lockstep MSL)"]
    Core --> Cpu["tenon-cpu (Rayon, 2D outline IoU, SAT verify, kinematics)"]
    Core --> Lam["tenon-laminate (.lam/.lay C99/Metal + @grad AD optimizer)"]
    Metal & Cpu & Lam --> CLI["tenon CLI & stateful MCP server"]
    Metal & Cpu & Lam --> FFI["tenon-ffi (libtenon C ABI v3) -> Python/NumPy"]
```

| Crate | Responsibility |
|---|---|
| [`crates/tenon-ldraw`](crates/tenon-ldraw) | Parses `.dat`, `.ldr`, and `.mpd` files in parallel, loads Rebrickable color tables, and extracts 18 connector kinds |
| [`crates/tenon-atlas`](crates/tenon-atlas) | Compiles LDraw parts into atomically published, validated `mmap` catalogs (`TNAT` v6) using voxel flood-fill and open-mesh ray solidization |
| [`crates/tenon-core`](crates/tenon-core) | Defines `ComputeBackend`, shared search orchestration, separable Voronoi `SurfaceGrid`, `PartSkinCache`, rotation-coset deduplication, and OBB/SDF queries |
| [`crates/tenon-cpu`](crates/tenon-cpu) | Runs multi-core Rayon surface search, 2D silhouette matching, OBB SAT collision and joint checks, and kinematic/mounting solvers |
| [`crates/tenon-metal`](crates/tenon-metal) | Runs native Apple Silicon Metal GPU search (`objc2-metal`; compiles as an unavailable stub on other operating systems) |
| [`crates/tenon-laminate`](crates/tenon-laminate) | Provides the optional Laminate backend (`--backend laminate`) and `@grad` multi-part pose optimizer (`optimize-assembly`) |
| [`crates/tenon-ffi`](crates/tenon-ffi) | Exposes the panic-safe C ABI v3 `cdylib` (`libtenon`) with a private per-engine Rayon pool and persistent `PreparedSurface` handles |
| [`crates/tenon-cli`](crates/tenon-cli) | Ships the `tenon` binary (`build-atlas`, `info`, `search-surface`, `search-outline`, `check`, `free-connectors`, `check-sweep`, `check-mobility`, `optimize-assembly`, `bench`, `mcp`) |

---

## Apple M5 Benchmarks

Measured on an Apple M5 (4 Performance + 6 Efficiency cores, 24 GB unified memory) against 5,241 LDraw parts (official and unofficial libraries, 70,982 connectors, 173 MB `parts.atlas` v6) and the parametric NSR500V fairing surfaces generated by [`bench/gen_nsr_surfaces.py`](bench/gen_nsr_surfaces.py).

### 3D surface search (1,024 fine points per part, 12-iteration analytic ICP)

| Surface | CPU (4 threads) | Metal (M5) | Laminate (C99) | Top-25 parity |
|---|---:|---:|---:|---|
| `cheek` (4,800 pts, 73.1k poses, 17.5k refined) | 2,776 ms | **55.9 ms** | 4,077 ms | Metal 25/25 shared (20/25 exact); Laminate 25/25 exact |
| `white` (11,202 pts, sym, 26.5k poses, 10.2k refined) | 1,694 ms | **23.4 ms** | 1,639 ms | Metal 25/25 exact; Laminate 25/25 exact |
| `under` (4,800 pts, 80.5k poses, 17.1k refined) | 2,657 ms | **47.1 ms** | 3,656 ms | Metal 25/25 exact; Laminate 25/25 exact |
| `screen` (7,840 pts, sym, 23.8k poses, 10.7k refined) | 2,334 ms | **23.3 ms** | 1,289 ms | Metal 25/25 exact; Laminate 25/25 exact |

### Verification, indexing, and optimization

| Workload | Time | Backend | Details |
|---|---:|---|---|
| `check` (~1,300-part GP motorcycles) | **15–19 ms** | CPU (4t) | Solid-box SAT collision check + 5,500+ mated connectors across 18 joint kinds |
| `free-connectors` (~1,300-part GP motorcycles) | **27–46 ms** | CPU (4t) | Corridor ray/OBB clearance check (~1,000 open connectors) |
| `check-mobility` (~1,300-part GP motorcycles) | **0.26–2.0 s** | CPU (4t) | Exact pin elimination, leaf peeling, and BFS sparse Givens QR |
| `build-atlas` (22,504 LDraw files → 5,241 parts) | **33.1 s** | CPU (8t) | One-time compile (299 ms file index; 173 MB v6 atlas) |
| `optimize-assembly` (2 coupled fairings + clearance) | **157.6 ms** | Laminate C99 | 560 VJP evals; socket gap 7.04 → 2.94 LDU (the joint holds the two parts inside each other, clearance pulls them apart); `med_rel = 2.36e-11` |

---

## Quickstart

### 1. Build

```bash
# Default build (includes Laminate C99 backend and @grad pose optimizer)
cargo build --release

# Pure-Rust build without the optional Laminate crate
cargo build --release -p tenon-cli -p tenon-ffi --no-default-features
```

### 2. Compile `parts.atlas` from a local LDraw library

Download the [LDraw Complete Parts Library](https://library.ldraw.org/updates?latest) (or point at an existing local LDraw directory) and optionally pass Rebrickable's `elements.csv.gz` for color filtering:

```bash
./target/release/tenon --threads 8 build-atlas \
  --ldraw /path/to/ldraw \
  --out parts.atlas
  # Optional: --rebrickable /path/to/elements.csv.gz

./target/release/tenon info --atlas parts.atlas
```

### 3. Run searches, checks, and benchmarks

```bash
# Generate the 4 parametric motorcycle fairing benchmark surfaces
python3 bench/gen_nsr_surfaces.py

# Compare CPU, Apple Metal, and Laminate with a top-25 parity check
./target/release/tenon --threads 4 bench \
  --atlas parts.atlas \
  --surface bench/surfaces/cheek.json

# Search a 3D surface (selects Metal on macOS, CPU elsewhere)
./target/release/tenon search-surface \
  --atlas parts.atlas \
  --surface bench/surfaces/cheek.json

# Search a 2D polygon silhouette
./target/release/tenon search-outline \
  --atlas parts.atlas \
  --query bench/outline_test.json

# Check an .ldr or .mpd model for overlaps and mated joints
./target/release/tenon check \
  --atlas parts.atlas \
  --model my_model.ldr

# Optimize coupled fairing parts and a shared seam socket with Laminate @grad AD
python3 bench/bench_optimize_assembly.py
```

### 4. Run the MCP server

Start `tenon mcp` to keep the memory-mapped atlas, Metal pipelines, and prepared surface grids resident across agent turns:

```bash
./target/release/tenon --threads 4 mcp --atlas /absolute/path/to/parts.atlas --backend auto
```

Example Claude Code registration:

```bash
claude mcp add tenon -- /path/to/tenon/target/release/tenon --threads 4 mcp --atlas /path/to/parts.atlas
```

### 5. Call Tenon from Python

```python
import numpy as np
from tenon import Engine, anchor_from_normal

with Engine("parts.atlas", backend="auto", threads=4) as eng:
    with eng.prepare_surface(points, normals, cell=4.0, pad=48.0) as surf:
        res = surf.search(
            anchors=[anchor_from_normal([100.0, -490.0, -410.0], [0.85, -0.35, -0.38])],
            symmetric=False,
            min_extent=60.0,
            max_extent=260.0,
            top=20,
        )
    check = eng.check_model("my_model.ldr")
```

---

## Documentation

- [`AGENTS.md`](AGENTS.md) — Guide for AI coding and design agents using Tenon, coordinate conventions, MCP workflows, and contributor invariants.
- [`CLAUDE.md`](CLAUDE.md) — Claude Code and Claude Desktop MCP setup.
- [`docs/architecture.md`](docs/architecture.md) — Binary `parts.atlas` v6 layout, open-mesh solidization, Voronoi EDT, Metal 32-lane lockstep kernels, 18 connector extractors, and custom backend implementation.
- [`docs/laminate.md`](docs/laminate.md) — Laminate `.lam`/`.lay` kernels, `@grad` assembly optimization, and `lam check` verification.
- [`docs/mcp-and-python.md`](docs/mcp-and-python.md) — MCP JSON-RPC 2.0 tool schemas, Python/NumPy API, and C ABI v3 (`libtenon`) reference.

---

## License and Data

Tenon is dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

LDraw parts data is licensed under CC BY 4.0 by the LDraw.org community and is indexed locally into `parts.atlas` rather than redistributed in this repository. Tenon derives all connectors and collision boxes purely from open LDraw geometry.
