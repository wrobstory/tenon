# Laminate Backend & Differentiable Multi-Part Pose Optimizer (`tenon-laminate`)

`crates/tenon-laminate` integrates the [Laminate](https://github.com/electricshipwrights/laminate) numerical kernel and reverse-mode automatic differentiation compiler into Tenon.

It provides two capabilities behind the optional default Cargo feature `laminate` (omit with `--no-default-features`):

1. **`LaminateBackend` (`--backend laminate`)**: A single-source `ComputeBackend` executing `coarseScreen` and `fineScore` compiled from `laminate/tenon.lam` + `laminate/tenon.lay` to multi-threaded C99 (macOS P-core thread pool / Linux pthreads) and Apple Metal shaders.
2. **`optimize_assembly` (`tenon optimize-assembly` / MCP `optimize_assembly` / FFI `tenon_optimize_assembly_json`)**: A **differentiable multi-part 6-DOF LEGO pose optimizer** powered by Laminate's compiler-synthesized `@grad` reverse-mode VJP kernel (`lam_tenon__assemblyEnergy__vjp`).

---

## 1. Source Files & Checked-In Generated Code

```
crates/tenon-laminate/
├── laminate/
│   ├── tenon.lam          # Pure, untyped precision-polymorphic value math
│   ├── tenon.lay          # Typed buffer layout, 3 exported kernels, @grad annotation
│   └── problems.json      # Verification & finite-difference gradient fixtures
├── generated/             # Checked-in C99 & Metal outputs (zero Go/lam dependency to build!)
│   ├── coarseScreen/      kernel.{h,c,metal}
│   ├── fineScore/         kernel.{h,c,metal}
│   ├── assemblyEnergy/    kernel.{h,c,metal}
│   └── assemblyEnergy_vjp/kernel.{h,c,metal}
├── build.rs               # Compiles generated/*/kernel.c via `cc` with -O3 -ffp-contract=off
└── src/
    ├── ffi.rs             # Static-size-asserted #[repr(C)] ABI bindings + fault checking
    ├── optimizer.rs       # Multi-part outer-ICP + Adam optimizer calling assemblyEnergy.vjp
    └── lib.rs             # LaminateBackend (ComputeBackend) + unit tests
```

---

## 2. How the Differentiable Energy Works (`@grad assemblyEnergy`)

Given `K` LEGO parts with 6-DOF poses `Pose6(rx, ry, rz, tx, ty, tz)` (axis-angle radians centered on each part's local bounding-box center + world translation in LDU), `assemblyEnergy` minimizes:

$$E(\theta_1, \dots, \theta_K) = E_{\text{surf}} + E_{\text{socket}} + E_{\text{crease}} + E_{\text{clear}} + E_{\text{obs}} + E_{\text{cover}} + E_{\text{reg}}$$

- **Smooth $SO(3)$ map (`rodriguesMat`)**: Uses exact $C^2$-smooth Taylor expansions of $\sin\theta/\theta$ and $(1-\cos\theta)/\theta^2$ for $\|\omega\|^2 < 10^{-4}$ with Laminate's fault-masking `select` and `0_adj` reverse-mode arm gating — guaranteeing finite, exact derivatives even at $\omega = (0, 0, 0)$.
- **Surface fit ($E_{\text{surf}}$)**:
  - **Charbonnier height**: $\delta^2 (\sqrt{1 + (h/\delta)^2} - 1)$
  - **Asymmetric fairing protrusion barrier**: $w_{\text{out}} \max(h - m_{\text{out}}, 0)^2$ (penalizes protruding *outside* the fairing harder than tucking slightly inside)
  - **Sign-invariant normal alignment**: $w_{\text{norm}} (1 - (\mathbf{n}_p \cdot \mathbf{n}_s)^2)$
- **Connector / seam mating ($E_{\text{socket}}$)**: Pulls local connector points together (`||p_a - p_b||^2`) and aligns mating axes anti-parallel (`||n_a + n_b||^2`, matching Stud `-Y` ↔ AntiStud `+Y`).
- **Crease / anchor pulls ($E_{\text{crease}}$)**: Pulls chosen local points on parts toward world-space crease or mounting targets.
- **Chosen clearances ($E_{\text{clear}}$)**: Explicit `clearances` repel chosen point pairs when $d < d_{\min}$ via $w_{\text{cl}} \max(d_{\min} - d, 0)^2$.
- **Solid clearance ($E_{\text{obs}}$: `obstacles` and `auto_clearance`)**: Keeps each moving part `config.obstacle_margin` LDU away from the stationary `problem.obstacles` and, with `config.auto_clearance: true`, from every other part, by half-spaces $w \max(m - \mathbf{n}\cdot(\mathbf{p}_w - \mathbf{c}), 0)^2$ that are found again every outer round. `obstacle_weight` and `auto_clearance_weight` count once per pair of parts, however many boxes they are made of.
  - **Parts that overlap** (`PlacedSolid::way_out`): one push at the center of the part, at most 8 LDU a round, along the cheapest straight way out of the other part as a whole. The boxes of curved panels are small tiles, and the shortest way out of each tile alone points anywhere. Moving along the target surface is cheap, and moving off it gets dearer every round, so panels slide apart rather than lift off; of two parts, the one that can slide does most of the moving. While parts overlap, up to `outer_iters` more rounds follow.
  - **Parts that are close** (`PlacedSolid::contacts`): the gaps between their closest boxes, at most one per 10 LDU cell.
  - Both are soft: panels with no room beside each other, or held inside each other by a socket, still overlap in the end. Check the result with `overlap_depths`.
- **Smooth surface coverage ($E_{\text{cover}}$)**: When `config.cover_weight > 0`, stratified target surface points are paired with their nearest moving-part skin samples and minimized via $w_{\text{cov}} (1 - \exp(-d^2 / \sigma^2))$, smoothly sliding panels to maximize fairing coverage while holding sockets and obstacle clearance.
- **Prior regularization ($E_{\text{reg}}$)**: Gentle quadratic prior (rotations scaled by 50 LDU/rad) keeping flat in-plane sliding DOFs well-conditioned.

Laminate automatically synthesizes `assemblyEnergy.vjp` with deterministic segmented-reduction gather adjoints into `grad_poses: Buf[Pose6, K]` (zero atomics, bit-identical across runs).

---

## 3. Verification Gates (`lam check`)

Every kernel and derivative in `tenon.lam` / `tenon.lay` passes Laminate's full verification suite:

```bash
lam check \
  -corpus crates/tenon-laminate/laminate/tenon.lay \
  -problems crates/tenon-laminate/laminate/problems.json \
  -all -grad -backend all
```

Verified results on Apple M5:
- **`coarseScreen`**, **`fineScore`**, **`assemblyEnergy`**: **3/3 PASS** across all 4 backends (`vm`, `c`, `c-emu`, and Apple Metal GPU).
- **`assemblyEnergy -> assemblyEnergy.vjp` (G4 central finite-difference check across all 12 pose DOFs)**: **PASS** with `med_rel = 2.36e-11`, `max_rel = 3.84e-10` (vs. G4 thresholds `1e-5` median / `1e-4` max).

---

## 4. Regenerating Kernels After Editing `.lam` / `.lay`

Install `lam` (`go install github.com/electricshipwrights/laminate/cmd/lam@latest`), then recompile all 4 entrypoints:

```bash
cd crates/tenon-laminate
for e in coarseScreen fineScore assemblyEnergy assemblyEnergy.vjp; do
  d=$(echo "$e" | tr '.' '_')
  lam compile -corpus laminate/tenon.lay -entry "$e" -out "generated/$d"
done
find generated -type f ! -name 'kernel.h' ! -name 'kernel.c' ! -name 'kernel.metal' -delete
cargo test -p tenon-laminate
```
