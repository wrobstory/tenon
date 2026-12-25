# Tenon

**Ultra-fast, cross-platform LEGO geometry, part-search, verification, and differentiable multi-part pose-optimization engine** built in Rust with pluggable GPU/CPU compute backends.

Tenon replaces minutes-long brute-force Python/SciPy part-search and collision scripts with **under 100 ms** native Apple Metal GPU search, **~0.1 s** collision & connector checks of an 1,800-part model, **8 ms** 2D silhouette matching, and **compiler-verified `@grad` reverse-mode AD** multi-part assembly optimization via [Laminate](https://github.com/electricshipwrights/laminate).

---

## Highlights

- **Pluggable `ComputeBackend` architecture**:
  - **Apple Metal (`tenon-metal`)**: Native `objc2-metal` backend on macOS with runtime MSL compilation, unified-memory cached atlas buffers, 32-lane SIMD-group lockstep kernels (**zero threadgroup memory, zero barriers**), and specialized 3-DOF symmetric / 6-DOF free analytic ICP pipelines (`MTLMathMode::Safe`).
  - **Portable CPU (`tenon-cpu`)**: Multi-core Rayon backend running everywhere (Linux, macOS, Windows) with exact bit-for-bit `round_ties_even()` parity against Metal `rint()`.
  - **Optional Laminate Backend + `@grad` Pose Optimizer (`tenon-laminate`)**: Single-source `.lam`/`.lay` kernels compiled to multi-threaded C99 + Apple Metal shaders (checked in — **zero Go/`lam` toolchain required to build**), plus a differentiable multi-part 6-DOF LEGO fairing, connector, fixed-obstacle SDF repulsion, and smooth surface-coverage pose optimizer verified to `2.36e-11` relative error against central finite differences.
  - **Extensible**: Add Vulkan/`wgpu` or CUDA by implementing just 3 trait methods (`prepare_surface`, `score_coarse`, `refine_batch`); all orchestration, coset deduplication, and deterministic ranking live once in `tenon-core`.
- **Zero-copy `mmap` binary part catalog (`parts.atlas` v6)**: Compiles an entire LDraw library into a 64-byte-aligned binary file (supporting parts up to ±2,048 LDU and open-mesh ray-parity solidization fallback for parts with hairline mesh seams) that memory-maps and validates in **under 1 ms**.
- **Clean-room open source & full LEGO joint coverage**: Extracts all 18 connector kinds — studs, anti-studs, Technic pins/holes, axles/axle-holes, bars/clips, tow balls/sockets (with 38° jaw-wall cone frames), big Technic/Constraction ball joints (12.8 & 22.9 LDU), click/finger/tilt hinges, meshing spur & bevel gears, Technic chain links & sprockets, and tyres on wheel rims — directly from open CC-BY-4.0 LDraw `.dat` primitives (**zero proprietary BrickLink Studio files**).
- **Kinematic, clearance & mounting solvers (`v0.2`)**: Built-in clear-mouth open-connector queries (`free_connectors`), exact 2D Technic pin & link solvers (`solve_two_pins`, `solve_pin_and_link`), 2-ball (+ roll sweep) & 3-ball tripod panel mounting (`solve_ball_mount` enforcing the 38° socket-plate cone and solid obstacle clearance), swept-motion collision verification (`check_sweep` for steering forks & swingarms), and infinitesimal kinematic rigidity/DOF analysis (`check_mobility`).
- **Built for both humans and AI agents**: Single `tenon` CLI, persistent stateful **MCP stdio server** (`tenon mcp`), panic-safe **C-ABI v3 `cdylib`** (`libtenon`), and zero-copy **Python/NumPy** bindings (`python/tenon`).

---

## Architecture

```mermaid
flowchart LR
    LD["LDraw .dat/.ldr/.mpd + Rebrickable CSV"] --> LDraw["tenon-ldraw (cached parser & 18 clean-room connectors)"]
    LDraw --> Atlas["tenon-atlas (atomic parts.atlas v6 mmap + open-mesh solidizer)"]
    Atlas --> Core["tenon-core (SurfaceGrid EDT, coset dedup, ComputeBackend)"]
    Core --> Metal["tenon-metal (Apple Silicon 32-lane lockstep MSL)"]
    Core --> Cpu["tenon-cpu (Rayon, 2D outline IoU, SAT verify, kinematics)"]
    Core --> Lam["tenon-laminate (.lam/.lay C99/Metal + @grad AD optimizer)"]
    Metal & Cpu & Lam --> CLI["tenon CLI & stateful MCP server"]
    Metal & Cpu & Lam --> FFI["tenon-ffi (libtenon C-ABI v3) -> Python/NumPy"]
```

| Crate | Purpose |
|---|---|
| [`crates/tenon-ldraw`](crates/tenon-ldraw) | Cached parallel LDraw `.dat`/`.ldr`/`.mpd` parser, Rebrickable color-availability loader, 18 clean-room connector extractors |
| [`crates/tenon-atlas`](crates/tenon-atlas) | Offline atomic-publish compiler, voxel flood-fill + open-mesh ray-crossing solidizer, & validated zero-copy `mmap` catalog (`TNAT` v6, 16-byte octahedral skin points) |
| [`crates/tenon-core`](crates/tenon-core) | `ComputeBackend` trait, shared search pipeline, $O(N_{\text{voxels}})$ 3-pass separable Voronoi `SurfaceGrid`, `PartSkinCache`, rotation-coset deduplication, `PlacedSolid` OBB & SDF queries |
| [`crates/tenon-cpu`](crates/tenon-cpu) | Portable Rayon backend, hierarchical unclipped 2D silhouette matcher, OBB SAT + spatial-hashed joint verifier, & v0.2 kinematics (`free_connectors`, `solve_two_pins`, `solve_pin_and_link`, `solve_ball_mount`, `check_sweep`, `check_mobility`) |
| [`crates/tenon-metal`](crates/tenon-metal) | Native Apple Silicon Metal GPU backend (`objc2-metal`; compiles as an unavailable stub on non-Apple OSes) |
| [`crates/tenon-laminate`](crates/tenon-laminate) | Optional Laminate backend (`--backend laminate`) + `@grad` differentiable multi-part pose optimizer (`tenon optimize-assembly`) with fixed-obstacle SDF repulsion & smooth coverage |
| [`crates/tenon-ffi`](crates/tenon-ffi) | Panic-safe C-ABI v3 `cdylib` (`libtenon`) with private per-engine Rayon pool and persistent `PreparedSurface` handles |
| [`crates/tenon-cli`](crates/tenon-cli) | Single `tenon` binary (`build-atlas`, `info`, `search-surface`, `search-outline`, `check`, `free-connectors`, `check-sweep`, `check-mobility`, `optimize-assembly`, `bench`, `mcp`) |

---

## Apple M5 Benchmarks

Measured on Apple M5 (4 Performance + 6 Efficiency cores, 24 GB unified memory) against **5,241 parts** (official + unofficial LDraw libraries, 70,982 connectors, 173 MB `parts.atlas` v6) and parametric NSR500V motorcycle fairing surfaces (`bench/gen_nsr_surfaces.py`). Use Metal for searches: 1,024 fine points per part with 2-stage 12-iteration analytic ICP run in **23–56 ms** on Metal (**50–100×** faster than CPU).

| Workload | Legacy Python | Tenon CPU (4t) | **Tenon Metal (M5)** | Tenon Laminate (C99) | Top-25 Parity / Notes |
|---|---:|---:|---:|---:|---|
| `cheek` (4,800 pts, 73.1k poses, 17.5k refined) | >170,000 ms | 2,776 ms | **55.9 ms** | 4,077 ms | Metal **25/25 shared** (20/25 exact); Lam **25/25 exact** |
| `white` (11,202 pts, sym, 26.5k poses, 10.2k refined) | ~171,000 ms | 1,694 ms | **23.4 ms** | 1,639 ms | Metal **25/25 exact**; Lam **25/25 exact** |
| `under` (4,800 pts, 80.5k poses, 17.1k refined) | ~300,000 ms | 2,657 ms | **47.1 ms** | 3,656 ms | Metal **25/25 exact**; Lam **25/25 exact** |
| `screen` (7,840 pts, sym, 23.8k poses, 10.7k refined) | ~70,000 ms | 2,334 ms | **23.3 ms** | 1,289 ms | Metal **25/25 exact**; Lam **25/25 exact** |
| `check` (~1,300-part GP motorcycles, 18 joint kinds) | — | **15–19 ms** | — | — | Solid-box SAT + 5,500+ mated connectors |
| `free-connectors` (~1,300-part GP motorcycles) | — | **27–46 ms** | — | — | Clear-mouth corridor ray/OBB check (~1,000 clear) |
| `check-mobility` (full ~1,300-part GP motorcycles) | — | **0.26–2.0 s** | — | — | Exact pin elim + leaf peel + BFS sparse Givens QR |
| `build-atlas` (22,504 LDraw files -> 5,241 parts) | — | **33.1 s** (8t) | — | — | Once per library (299 ms index; 173 MB v6 atlas) |
| `optimize-assembly` (2 coupled fairings + `auto_clearance`) | — | — | — | **130.3 ms** (280 VJP evals) | Socket gap `7.04 → 0.67 LDU`, `med_rel=2.36e-11` |

---

## Quickstart

### 1. Build

```bash
# Default build (includes optional Laminate C99 backend & @grad pose optimizer)
cargo build --release

# Pure-Rust build without the optional Laminate C99 crate
cargo build --release -p tenon-cli -p tenon-ffi --no-default-features
```

### 2. Compile `parts.atlas` once from your LDraw library

Download the [LDraw Complete Parts Library](https://library.ldraw.org/updates?latest) (or point at an existing local LDraw directory, e.g. Studio's `ldraw/` folder) and optionally Rebrickable's `elements.csv.gz`:

```bash
./target/release/tenon --threads 8 build-atlas \
  --ldraw /path/to/ldraw \
  --out parts.atlas
  # Optional: --rebrickable /path/to/elements.csv.gz

./target/release/tenon info --atlas parts.atlas
```

### 3. Run Benchmarks & Searches

```bash
# Generate the 4 parametric motorcycle fairing benchmark surfaces
python3 bench/gen_nsr_surfaces.py

# Head-to-head CPU vs Apple Metal vs Laminate benchmark with top-25 parity check
./target/release/tenon --threads 4 bench \
  --atlas parts.atlas \
  --surface bench/surfaces/cheek.json

# Search a 3D surface (auto-selects Metal on macOS, CPU elsewhere)
./target/release/tenon search-surface \
  --atlas parts.atlas \
  --surface bench/surfaces/cheek.json

# Search a 2D polygon silhouette
./target/release/tenon search-outline \
  --atlas parts.atlas \
  --query bench/outline_test.json

# Check an .ldr / .mpd assembly for overlaps and open connectors
./target/release/tenon check \
  --atlas parts.atlas \
  --model my_model.ldr

# Jointly optimize coupled fairing parts + seam socket via Laminate @grad AD
python3 bench/bench_optimize_assembly.py
```

### 4. Use as an MCP Server (Claude Code, Claude Desktop, Antigravity, Cursor)

Keep the `mmap` atlas, Metal GPU pipelines, and prepared surface grids hot across agent turns:

```bash
./target/release/tenon --threads 4 mcp --atlas /absolute/path/to/parts.atlas --backend auto
```

Example Claude Code registration:

```bash
claude mcp add tenon -- /path/to/tenon/target/release/tenon --threads 4 mcp --atlas /path/to/parts.atlas
```

### 5. Use from Python (Zero-Copy NumPy)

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

- **[`AGENTS.md`](AGENTS.md)** — Authoritative guide for AI coding/design agents using Tenon (golden rules, coordinate conventions, MCP recipes, and contributor workflow).
- **[`CLAUDE.md`](CLAUDE.md)** — Claude Code / Claude Desktop MCP setup and fast LEGO design loop.
- **[`docs/architecture.md`](docs/architecture.md)** — Binary `parts.atlas` v6 format, open-mesh solidization, Voronoi EDT, Metal 32-lane lockstep kernels, 18 clean-room connectors, and implementing custom backends (Vulkan/`wgpu`/CUDA).
- **[`docs/laminate.md`](docs/laminate.md)** — Laminate `.lam`/`.lay` kernels, `@grad` differentiable multi-part assembly optimizer (with fixed-obstacle SDF repulsion & smooth coverage), and `lam check -all -grad -backend all` verification.
- **[`docs/mcp-and-python.md`](docs/mcp-and-python.md)** — Complete MCP JSON-RPC 2.0 tool schemas, Python NumPy wrapper API, and C-ABI v3 (`libtenon`) reference.

---

## License & Third-Party Data

Dual-licensed under **[MIT](LICENSE-MIT)** OR **[Apache-2.0](LICENSE-APACHE)** at your option.

LDraw parts data is licensed under CC BY 4.0 by the LDraw.org community and is **not** redistributed in this repository; users index their own local LDraw library into `parts.atlas`. Tenon never reads or ships proprietary BrickLink Studio collider or connectivity databases.
