# Tenon Architecture & Backend Extension Guide

## 1. End-to-End Pipeline

Tenon separates **offline catalog baking** (run once per LDraw library update) from **sub-10 ms runtime search, verification, and optimization**:

1. **`tenon-ldraw`** recursively parses LDraw `.dat`/`.ldr`/`.mpd` files in parallel using a shared `RwLock<FxHashMap<PathBuf, Arc<ParsedFile>>>` parse cache so shared primitives (`stud.dat`, `box5.dat`, `4-4cyli.dat`) are parsed once instead of 100,000+ times.
   - MPD parsing is strictly block-aware: preambles before the first `0 FILE` are discarded, `0 NOFILE` ends a block, and an embedded `.dat` is one part (`42130 - 60483.dat` is `60483`) unless it only places other parts.
   - Triangles originating inside `stud*.dat` primitives are tagged `is_stud = true` so collision decomposition excludes studs while keeping solid brick bodies intact.
   - Clean-room connectors are inferred strictly from open LDraw primitives across all 18 kinds: `stud`/`stud2` (`Stud`, `-Y`), `stud3*`/`stud4*` bottom tubes spread onto the 20-LDU stud lattice + 1×1 hollow undersides (`AntiStud`, `+Y`), `peghole`/`connhole` (`PinHole`), `axlehol*` (`AxleHole`), `axle.dat` (`Axle`), `connect*`/`pegs*` (`Pin`), cylinders/clips (`Bar`/`BarHole`), tow balls & jaw sockets (`Ball`/`BallSocket`, storing outward jaw mouth in `arm`), large 12.8/22.9 LDU ball/socket spheres (`BallLarge`/`BallLargeSocket`, radius in `arm.length()`), click & finger hinges (`clh*`, `h1`/`h2`, `Hinge`) plus brick tilt trunnions (`3937`/`3938`), gear teeth & hubs (`tooth*`, `Gear`, pitch radius in `arm.length()`), chain links (`3711`, `ChainPin`/`ChainSocket`), and coaxial wheel rims/tyres (`WheelRim`/`Tyre`).
2. **`tenon-atlas`** bakes all qualifying parts into a single 64-byte-aligned binary file (`parts.atlas`, magic `TNAT`, v6), published atomically via sibling temp file + `sync_all()` + `rename()`. Solidification combines closed-surface voxel flood-fill with a 3-axis jittered ray-crossing interior recovery fallback for ~100 open LDraw meshes with hairline seams (e.g. `92909`) while keeping 2D cloth/sails empty and pin holes unobstructed.
3. **`tenon-core`** provides the shared `SurfaceGrid` (3-pass separable Felzenszwalb-Huttenlocher Euclidean Distance Transform), rotation-coset deduplication, and the `ComputeBackend` trait. With `query.grid`, `on_grid.rs` tries the places on a stud grid instead: rough scores from the backend's `score_coarse`, exact ones on the CPU, no refinement.
4. **Backends (`tenon-metal`, `tenon-cpu`, `tenon-laminate`)** execute coarse screening and fine refinement over the exact same `CoarsePoseTask` and `RefineTask` structs.

---

## 2. Binary `parts.atlas` v6 Layout

All sections are 64-byte aligned for direct zero-copy `mmap` slicing (`bytemuck::Pod`) and Apple Metal unified-memory buffer sharing:

| Section | Element Type | Size | Notes |
|---|---|---:|---|
| `AtlasHeader` | `AtlasHeader` | 144 B | Magic `TNAT`, version `6`, flags (`FLAG_HAS_COLORS`, `FLAG_LITTLE_ENDIAN`), offsets & lengths |
| `parts` | `PartRecord` | 128 B | `color_bits: [u64; 4]`, `bbox_min/max`, `total_area`, `max_extent`, `mid_extent`, `axis_area`, `sym_flags` (mirror planes, and the part that is the mirror image with its orientation, often the part itself), table slices |
| `strings` | UTF-8 bytes | var | Part IDs and descriptions (validated UTF-8 at `Atlas::open()`) |
| `coarse` | `SkinPoint` | **16 B** | 64 stratified skin points/part: `pos: [f32; 3]` + octahedral 2×16-bit `normal_oct: u32` |
| `fine` | `SkinPoint` | **16 B** | 1024 stratified skin points/part |
| `outlines` | `OutlineView` | 640 B | 3 orthographic views/part: `64×64` bitmask, centroid, PCA aspect ratio, 32 DC-normalized radial Fourier bins |
| `connectors` | `ConnectorRecord` | 44 B | Local `pos`, unit `axis`, `kind` (0..17: `Stud`, `AntiStud`, `PinHole`, `AxleHole`, `Axle`, `Pin`, `Bar`, `BarHole`, `Ball`, `BallSocket`, `Hinge`, `BallLarge`, `BallLargeSocket`, `Gear`, `ChainPin`, `ChainSocket`, `WheelRim`, `Tyre`), `half_len`, and `arm` (axle cross arm, tow-ball socket outward mouth, or covariant radius vector for `BallLarge*`/`Gear`/`WheelRim`/`Tyre`) |
| `boxes` | `SolidBox` | 12 B | Boxes inside the part's plastic, studs included, holes and hollows left empty (`solid.rs`), largest first, in `1/16 LDU` (±2,047.9 LDU range) |
| `color_ovf` | `u16` | 2 B | Overflow color IDs `>= 256` |

Renamed parts (`~Moved to`), obsolete ones and subparts (`~`), aliases (`=`), the positions of a moving part (`80028-f1`) and parts longer than 640 LDU are baked as **lookup only**: `check_model` finds them under their own ID, searches skip them. A printed or stickered part (`71711p01`, `3069bd01`) that is not in the atlas is looked up as the plain one, which has the same shape.

`check_model` limits: truly open 2D sheets (cloth, sails, nets, strings) have no solid interior and never collide; overlaps shallower than about 1.5 LDU between curved shells can occasionally be missed, and shallow (`<= 3.0 LDU`) tooth-interlock grazes between verified meshing `Gear↔Gear` or `ChainPin↔Gear` pairs are intentionally suppressed.

`Atlas::open()` validates every header offset, alignment, UTF-8 slice, record range, per-box `min <= max`, and finite bounding box before returning, and assigns a unique monotonic `Atlas::uid()` so GPU backends can safely cache device buffers across multiple atlases.

---

## 3. `SurfaceGrid` & Parity Invariants

- **Compacted 16-byte sites**: During the 3-pass separable Voronoi EDT, only occupied surface voxels are retained in `sites: Vec<PackedSurfaceSite>` (`pos: [f32; 3]` + `normal_oct: u32`), shrinking the working set 3–9× and replacing two dependent GPU buffer loads with one aligned 16-byte load.
- **Bit-for-bit rounding parity**: Every backend maps world point `q` to voxel index `(ix, iy, iz)` using **round-half-to-even**:
  - Rust (`tenon-core` / `tenon-cpu`): `f32::round_ties_even()`
  - Apple Metal (`tenon-metal`): `rint()` under `MTLMathMode::Safe`
  - Laminate (`tenon-laminate`): branchless 9-bit ladder + half-odd correction (`roundClamp512`)
- **Rotation-coset deduplication**: `unique_rotation_mask` identifies proper 180° rotational symmetries generated by pairs of mirror planes ($M_i M_j = R_k(180^\circ)$) and removes equivalent cube orientations before dispatching, cutting coarse and refine work up to 4× (and up to 17× on symmetric centerline searches).

---

## 4. Apple Metal Kernel Design (`crates/tenon-metal/src/kernels.metal`)

- **1-SIMD-group lockstep execution**: Each coarse pose or refinement task runs on exactly **1 SIMD group (32 threads)** (`threadExecutionWidth == 32` verified at pipeline creation).
- **Zero threadgroup memory, zero barriers**: All reductions use hardware `simd_sum()` and `simd_broadcast()`, completely eliminating threadgroup shared-memory allocation and `threadgroup_barrier` stalls.
- **Specialized ICP pipelines**:
  - `refine_icp_sym`: 3-DOF symmetric ICP (X-axis rotation + YZ translation), solved redundantly in registers across all 32 lanes.
  - `refine_icp_free`: 6-DOF free ICP with 21 explicitly unrolled upper-triangular accumulators + 6 RHS scalars (zero dynamic register-array indexing), Cholesky-solved on lane 0 and broadcast via `simd_broadcast`.
- **Memory reuse**: Atlas buffers are cached once per `atlas.uid()`, and per-call task/output buffers use grow-only shared `MTLBuffer` scratch pools.

---

## 5. Adding a New Compute Backend (e.g., Vulkan / `wgpu` / CUDA)

To plug in a new GPU or accelerator backend:

1. Create a crate `crates/tenon-<backend>` depending on `tenon-atlas` and `tenon-core`.
2. Implement `tenon_core::PreparedSurface` for your device-resident surface wrapper (holding `SurfaceGrid` plus device buffers for `indices: &[u32]` and `sites: &[PackedSurfaceSite]`).
3. Implement the 3 methods on `tenon_core::ComputeBackend`:
   ```rust
   pub trait ComputeBackend: Send + Sync {
       fn name(&self) -> &'static str;
       fn prepare_surface(&self, points: &[[f32; 3]], normals: &[[f32; 3]], cell: f32, pad: f32)
           -> Result<Box<dyn PreparedSurface>>;
       fn score_coarse(&self, atlas: &Atlas, surface: &dyn PreparedSurface, tasks: &[CoarsePoseTask])
           -> Result<Vec<f32>>;
       fn refine_batch(&self, atlas: &Atlas, surface: &dyn PreparedSurface, tasks: &[RefineTask], symmetric: bool)
           -> Result<Vec<RefineResult>>;
   }
   ```
   You do **not** need to override `search_surface` — `tenon-core` handles candidate filtering, coset-deduplicated task generation, top-K selection, and deterministic result collapsing automatically.
4. Wire your backend into `tenon-cli` (`BackendChoice`) and `tenon-ffi` (`TenonEngine::open`), and verify top-25 parity against `CpuBackend` using `tenon bench`.
