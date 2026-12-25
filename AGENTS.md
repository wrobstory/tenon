# AGENTS.md — Using & Developing Tenon

This file is the authoritative instruction manual for AI agents (Claude, Codex, Antigravity, Cursor, etc.) that either **use Tenon** to search, verify, and optimize LEGO models or **develop Tenon** itself.

---

## Part 1: Using Tenon for LEGO Design, Search & Verification

### Golden Rules (Prevent CPU Burn & Wasted Turns)

1. **Always prefer the persistent `tenon mcp` server** (or Python `Engine.prepare_surface`) over repeated cold CLI invocations. A warm MCP process keeps the `mmap` atlas, Metal GPU pipelines, and prepared `SurfaceGrid` Voronoi structures in memory across turns — cutting repeated queries to **1.5–7 ms** on Apple Silicon.
2. **Never write ad-hoc Python/SciPy brute-force part-search loops** over LDraw `.dat` files when Tenon is available. One `search_prepared_surface` call searches the entire catalog (60,000+ coarse poses + 13,000+ analytic 6-DOF ICP refinements) in milliseconds.
3. **Prepare a surface once, query many times.** Call `prepare_surface` once per target skin cloud, reuse the returned `surface_id` across anchor tweaks, color filters, and extent sweeps via `search_prepared_surface`, and call `release_surface` when finished (cap: 32 live surfaces per MCP session).
4. **Keep `--threads 4` on laptops** (the default). Running all E+P cores on thermal-constrained laptops hurts sustained throughput and heats the machine; Metal GPU already runs 10–30× faster than CPU without spinning up fans.
5. **Always run `check_model` (`tenon check`) after editing `.ldr` or `.mpd` files** to catch overlaps and inspect open stud/pin/axle sockets before moving to the next sub-assembly.
6. **Use `optimize_assembly` when placing coupled panels or mechanisms.** Single-part surface search optimizes one part at a time; when two or more panels share a fairing crease, stud/pin socket, or clearance constraint, pass them jointly to `optimize_assembly` (Laminate `@grad` reverse-mode AD) to co-optimize all 6-DOF poses simultaneously.

---

### LDraw Coordinate System & Geometry Conventions

Tenon strictly follows standard **LDraw coordinates** throughout every API:

| Quantity | Value / Convention |
|---|---|
| Unit | **1 LDU = 0.4 mm** |
| Up / Down axis | **Y-down** (`-Y` is UP; studs project along `-Y`, anti-studs face `+Y`) |
| Stud pitch | **20 LDU** (8 mm) |
| Plate height | **8 LDU** (3.2 mm); **Brick height = 24 LDU** (3 plates = 9.6 mm) |
| Rotation matrices | **3×3 row-major** `[[r00, r01, r02], [r10, r11, r12], [r20, r21, r22]]`, mapping `p_world = R * p_local + t` (same order as LDraw Type 1 lines: `a b c / d e f / g h i`) |
| Surface normals | Outward unit vectors (`+h` = protruding *outside* the aerodynamic envelope; `-h` = tucked *inside*) |
| Symmetry plane (`symmetric: true`) | World plane **`x = 0`**. Anchors up to 10 LDU and 20 degrees off are moved onto the plane; others error immediately |

---

### Recommended Agent Design Loop

1. **Verify atlas & backend**: call `atlas_info` (confirms `metal-apple-silicon` / `cpu-rayon` / `laminate-c99`, part count, and whether Rebrickable colors are baked).
2. **Prepare target skins**: call `prepare_surface` for each target surface patch (`points: [[x,y,z], ...]`, `normals: [[nx,ny,nz], ...]`, `cell: 4.0`, `pad: 48.0`).
3. **Screen parts**: call `search_prepared_surface` with `anchors` (`[{"pos": [x,y,z], "normal": [nx,ny,nz]}]`) and `query` filters:
   - `symmetric`: `true` for centerline parts straddling `x = 0` (3-DOF pitch/Y/Z), `false` for side panels (full 6-DOF).
   - `min_extent` / `max_extent`: LDU bounding-box span filter (e.g. `[60, 260]` for 3–13 stud panels).
   - `colors`: LDraw color IDs (e.g. `[4, 15]` for Red/White) when `has_colors == true`.
   - `out_penalty`: increase (e.g. `1.2–2.0`) when fairing protrusion must be strictly avoided.
   - `desc` / `exclude_desc`: case-insensitive regular expressions on the part description (e.g. `"technic panel|slope.*curved"`, `"cardboard|cloth|container"`). Filter here, not in the results, so that `top` holds only hits you can use.
   - `mirrorable`: `true` for one of a left/right pair, so that `mirror_parts` can build the other side.
   - `obstacles`: parts already placed near the target (`[{"part_id", "rot", "pos"}]`). Hits that would overlap them move to the best clear spot within `max_shift` (15 LDU) or drop out, so do not filter hits with `check_model` afterwards. `max_overlap` (0) is the overlap depth you accept.
   - `within`: a box the hits must stay inside, e.g. `[[null, null, null], [-2, null, null]]` for the left side only. Hits move or drop out as with `obstacles`.
   - `grid`: keep parts square to a stud grid (`{"rot", "origin", "step": [10, 8, 10]}`, its rotation, any place on it, and the distances between places), so that ordinary studs can hold them. Without it hits are turned freely. Searches the whole surface without `anchors`; nothing is moved by `max_shift`.
   - `part_ids`: pass an explicit whitelist to re-score or re-anchor a short list of favorite parts in `<1 ms`.
4. **Match 2D profiles**: for flat plates, decals, windscreens, or side-view cutouts, call `search_outline` with a 2D polygon `[[u, v], ...]` in LDU.
5. **Co-optimize coupled parts**: once you have 2–10 candidate parts from `search_prepared_surface`, call `optimize_assembly` with:
   - `surfaces`: one or more `{points, normals}` clouds (parts can target different surfaces via `surface_index`).
   - `parts`: `[{part_id, surface_index, rotation, translation, locked, surface_weight}]`.
   - `sockets`: inter-part connector or seam pairs (`part_a/pos_a/axis_a` ↔ `part_b/pos_b/axis_b`, where mated axes oppose: `axis_a + axis_b ≈ 0`).
   - `creases`: local-point-to-world-point anchors (`part_index`, `local_pos`, `target_pos`, `weight`).
   - `clearances` or `config.auto_clearance: true`: soft collision barriers between adjacent parts.
6. **Verify physical buildability**: call `check_model` (`tolerance_ldu: 0.35`) with your `.ldr` / `.mpd` file or a list of placed `parts`. From Python, `check_parts` does the same in memory, and `overlap_depths` tests many placements of a part next to its neighbours in under a millisecond. To rank poses you made yourself by how close they lie to a surface, use `score_poses` instead of a nearest-point loop. Look for zero unintended overlaps, an empty `missing_parts` (those are not checked) and a single entry in `groups` (parts connected by `joints`; tyres, chain links, sliding gears, brick and plate hinges and big ball joints are not recognized as joints). `turned_axles` should be empty too, except on parts that move; `holes_apart` tells whether turning the axle alone (near 0) would do. `open_sockets` lists free studs, pins, axles and holes to attach to.

---

### Quick CLI & MCP Cheatsheet

```bash
# Build atlas once from local LDraw library
tenon --threads 8 build-atlas --ldraw /path/to/ldraw --out parts.atlas

# Inspect atlas (<0.4 ms)
tenon info --atlas parts.atlas

# Start persistent MCP server over stdio
tenon --threads 4 mcp --atlas parts.atlas --backend auto

# One-shot CLI tools (add --json-out for machine-readable JSON)
tenon search-surface --atlas parts.atlas --surface surface.json --backend auto --json-out
tenon search-outline --atlas parts.atlas --query outline.json --json-out
tenon check --atlas parts.atlas --model assembly.ldr --tolerance 0.35 --json-out
tenon optimize-assembly --atlas parts.atlas --problem opt_problem.json --json-out
tenon bench --atlas parts.atlas --surface surface.json --iters 5
```

Full JSON schemas for every MCP tool and Python binding live in [`docs/mcp-and-python.md`](docs/mcp-and-python.md).

---

## Part 2: Developing & Contributing to Tenon

### Non-Negotiable Repository Invariants

1. **Clean-room open source**: NEVER read, copy, or ship BrickLink Studio's proprietary `connectivity/` or `collider/` databases, and never commit compiled `parts.atlas` binaries or raw LDraw `.dat` libraries to git. All connectors and collision boxes must be derived purely from open CC-BY-4.0 LDraw `.dat` geometry.
2. **Backend parity contract**:
   - All backends (`tenon-cpu`, `tenon-metal`, `tenon-laminate`, and any future `wgpu`/CUDA backend) implement only the 3 methods on `tenon_core::ComputeBackend`: `prepare_surface`, `score_coarse`, and `refine_batch`. Do **not** duplicate `search_surface` orchestration in backends.
   - Grid quantization MUST use round-half-to-even (`f32::round_ties_even()` on CPU, `rint()` on Metal, exact ties-to-even `roundClamp512` in Laminate).
   - Scoring MUST use exact integer sample counts multiplied once by `0.5 * pt_area`.
   - ICP refinement MUST NOT early-exit before reaching the final 9-LDU gate (`iter >= 9` of 12), MUST return the best-scoring pose of the descent rather than the last one, and MUST use `L2` translation norm clamping `<= 25.0` LDU.
   - Metal pipelines MUST compile with `MTLMathMode::Safe`, verify `threadExecutionWidth == 32`, and check `MTLCommandBuffer::status()`.
3. **Atlas safety (`tenon-atlas`)**:
   - Magic bytes are `TNAT`, version `2`, little-endian flag set.
   - `Atlas::open()` MUST validate every section offset, alignment, UTF-8 string span, point/connector/box index range, and finite bounds before returning.
   - `build_atlas` MUST publish atomically via sibling temp file + `sync_all()` + `fs::rename()` so active `mmap` readers never `SIGBUS`.
4. **C-ABI v2 safety (`tenon-ffi`)**:
   - Every `unsafe extern "C"` function MUST wrap execution in `catch_unwind`, validate inputs strictly, report failures via `tenon_last_error()`, and never mutate the host process's global Rayon thread pool (use the per-`TenonEngine` private pool).
   - Bump `TENON_ABI_VERSION` (and Python `EXPECTED_ABI_VERSION`) on any breaking C-ABI change.
5. **Optional `tenon-laminate` feature**:
   - `tenon-cli` and `tenon-ffi` gate `tenon-laminate` behind `default = ["laminate"]`. Always keep `--no-default-features` compiling cleanly.
   - Checked-in generated files in `crates/tenon-laminate/generated/*/kernel.{h,c,metal}` allow zero-Go/zero-`lam` builds. Whenever you edit `crates/tenon-laminate/laminate/tenon.lam` or `tenon.lay`, re-run **both** `lam check -all -grad -backend all` and `lam compile` (see [`docs/laminate.md`](docs/laminate.md)).

### Verification Commands Before Committing

```bash
# 1. Release build + full workspace unit tests
cargo build --release && cargo test

# 2. Verify optional Laminate feature gate compiles cleanly without Laminate
cargo check -p tenon-cli --no-default-features
cargo check -p tenon-ffi --no-default-features

# 3. (If modifying .lam/.lay) Verify all 4 Laminate backends + G4 central-FD gradient check
lam check -corpus crates/tenon-laminate/laminate/tenon.lay \
          -problems crates/tenon-laminate/laminate/problems.json \
          -all -grad -backend all

# 4. (On macOS with local parts.atlas) Check CPU vs Metal vs Laminate top-25 parity
./target/release/tenon --threads 4 bench --atlas bench/parts.atlas --surface bench/surfaces/cheek.json
python3 bench/bench_optimize_assembly.py
```
