# MCP Server, Python & C-ABI Reference

## 1. Stateful MCP Server (`tenon mcp`)

Start over stdio (JSON-RPC 2.0, newline-delimited):

```bash
tenon --threads 4 mcp --atlas /path/to/parts.atlas --backend auto
```

Supports `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`, standard `-32700` JSON parse errors, and per-call panic isolation.

### Available MCP Tools

| Tool | Required Args | Description |
|---|---|---|
| `atlas_info` | *(none)* | Active backend name, loaded part count, color flag, connector count, live prepared surface count |
| `prepare_surface` | `points`, `normals` | Build & upload a `SurfaceGrid` once (`cell=4.0`, `pad=48.0`); returns `surface_id`, `dims`, `compact_sites`, `surface_build_ms` |
| `search_prepared_surface` | `surface_id` | Search catalog against a cached surface (`anchors`, `query`) with zero grid rebuild |
| `release_surface` | `surface_id` | Free a cached prepared surface handle |
| `search_surface` | `points`, `normals` | One-shot 3D surface search (`anchors`, `query`, `cell`, `pad`) |
| `search_outline` | `polygon` | 2D polygon silhouette search (`colors`, `top`, `shortlist`, `angle_step_deg`) |
| `score_poses` | `surface_id`, `poses` | Score an arbitrary batch of placed parts against a prepared surface without moving them (`rms`, `mean`, `max`, `near`, `covered`, `tilt`, `score`, `good`, `out`) |
| `overlap_depths` | `candidates` | Fast batch overlap depth check of candidate placements against `fixed` parts (`depths`, `missing_parts`) |
| `check_model` | `model_path` or `parts` | Overlaps, 18-kind `joints`, connected `groups`, `turned_axles`, and open connectors of an `.ldr`/`.mpd` file or placed parts (`tolerance_ldu=0.35`) |
| `free_connectors` | `model_path` or `parts` | Unmated connectors whose outward insertion corridor is clear of solid plastic (`region`, `kinds`, `min_clearance_ldu`, `corridor_radius_ldu`) |
| `check_sweep` | `model_path`/`parts`, `moving_indices`, `pivot`, `axis`, `angle_min_deg`, `angle_max_deg` | Swept-angle collision check for moving sub-assemblies (`clear`, `safe_min_deg`, `safe_max_deg`, `worst_overlap_ldu`, `hits`) |
| `check_mobility` | `model_path` or `parts` | Infinitesimal kinematic rigidity & DOF analysis (`free_dofs`, `rigid_bodies`, `movable_parts`, `modes`) |
| `solve_two_pins` | `local_a`, `local_b`, `frame_a`, `frame_b`, `plane_normal` | Exact 2D rigid alignment of two local pins/holes onto two frame pins/holes |
| `solve_pin_and_link` | `local_pivot`, `local_attach`, `frame_pivot`, `frame_anchors`, `plane_normal` | Exact 2D tilted Technic pin-and-link solver over 18 standard beam & L-beam spans |
| `solve_ball_mount` | `target_rot`, `target_pos`, `panel_anchors`, `frame_sockets` | 3-ball rigid tripod & 2-ball (+ roll sweep) tow-ball mount solver respecting the 38° socket-plate cone & solid obstacles |
| `mirror_parts` | `parts` | The placed parts on the other side of `x = 0`, with the mirrored sister part where there is one, `null` where there is none |
| `optimize_assembly` | `surfaces`, `parts` | Multi-part differentiable 6-DOF pose optimizer (`sockets`, `creases`, `clearances`, `obstacles`, `config.{cover_weight, obstacle_weight}`) via Laminate `@grad` AD (requires `laminate` feature) |

### Example `search_prepared_surface` Arguments

```json
{
  "surface_id": "surf_1",
  "anchors": [
    { "pos": [100.0, -490.0, -410.0], "normal": [0.85, -0.35, -0.38] }
  ],
  "query": {
    "symmetric": false,
    "min_extent": 60.0,
    "max_extent": 260.0,
    "colors": [4, 15],
    "top": 20,
    "refine_top_k": 12,
    "tol": 5.0,
    "off": 7.0,
    "out_penalty": 0.8
  }
}
```

Optional in `query`: `desc` and `exclude_desc` (case-insensitive regular expressions on the part description; without `desc`, a built-in list leaves out wheels, gears, doors and the like), `mirrorable` (only parts whose mirror image exists), `obstacles` (placed parts, `[{"part_id", "rot", "pos"}]`), `max_overlap` (accepted overlap depth, default 0), `within` (`[[min x, y, z], [max x, y, z]]` that hits must stay inside, `null` for no limit) and `max_shift` (how far a hit may move to get clear and inside, default 15). The overlap test is the one `check_model` uses.

`grid` keeps every part square to a stud grid, so that ordinary studs can hold it: `{"rot": 3x3, "origin": [x, y, z], "step": [10, 8, 10]}` with the rotation of the grid, any place on it (such as the `rot` and `pos` of a brick) and the distances between places along its x, y and z. Every place on the surface is tried, so `anchors` are not needed; hits that overlap `obstacles` or leave `within` are replaced by the part's next best place instead of moved. A higher `refine_top_k` finds more and takes longer. Not with `symmetric`.

### Example `optimize_assembly` Arguments

```json
{
  "surfaces": [
    { "points": [[...]], "normals": [[...]], "cell": 4.0, "pad": 32.0 }
  ],
  "parts": [
    {
      "part_id": "92584",
      "surface_index": 0,
      "rotation": [[1,0,0],[0,1,0],[0,0,1]],
      "translation": [100.0, -490.0, -410.0],
      "locked": false,
      "surface_weight": 1.0
    },
    {
      "part_id": "3960",
      "surface_index": 0,
      "rotation": [[1,0,0],[0,1,0],[0,0,1]],
      "translation": [40.0, -470.0, -420.0]
    }
  ],
  "sockets": [
    {
      "part_a": 0, "pos_a": [-20.0, 0.0, 0.0], "axis_a": [1.0, 0.0, 0.0],
      "part_b": 1, "pos_b": [ 20.0, 0.0, 0.0], "axis_b": [-1.0, 0.0, 0.0],
      "pos_weight": 4.0, "axis_weight": 120.0
    }
  ],
  "config": {
    "outer_iters": 8,
    "inner_steps": 30,
    "auto_clearance": true
  }
}
```

---

## 2. Python Zero-Copy NumPy Wrapper (`python/tenon`)

Install in editable mode (or add `python/` to `PYTHONPATH`):

```bash
pip install -e python/
# Optional: override native library path via TENON_LIB=/path/to/libtenon.dylib
```

```python
import numpy as np
from tenon import Engine, anchor_from_normal

with Engine("parts.atlas", backend="auto", threads=4) as eng:
    print(eng.info())

    # 1. Persistent surface search (zero-copy C-contiguous float32 pointer to Rust/Metal)
    with eng.prepare_surface(pts_f32, nrms_f32, cell=4.0, pad=48.0) as surf:
        hits = surf.search(
            [anchor_from_normal([0.0, -460.0, -520.0], [0.0, -0.8, -0.6])],
            symmetric=True,
            min_extent=80.0,
            max_extent=300.0,
            top=15,
        )
        for m in hits["report"]["matches"]:  # best first
            print(m["part_id"], m["score"], m["rot"], m["pos"])

        # Keep clear of parts that are already placed: hits move up to max_shift or drop out
        white = [{"part_id": "5274", "rot": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "pos": [0, -540, -440]}]
        hits = surf.search(anchors, obstacles=white, max_overlap=1.0, max_shift=15.0)
        hits["report"]["missing_obstacles"]  # not in the atlas, or without a solid (cloth): nothing was kept clear of them

        # Only places on the stud grid of a brick that is already there
        hits = surf.search(grid={"rot": brick_rot, "origin": brick_pos}, desc="panel|slope|wedge")

        # Your own list of poses, such as every place a hinge allows: how far is each off the surface?
        fit = surf.score_poses([{"part_id": "73642", "rot": r, "pos": p} for r, p in poses], reach=30.0)
        best = np.argmin(fit["rms"])  # also mean, max, near, score, good, out; one entry per pose
        # The other way round: how much of the surface each one covers, and at what angle to it. A local
        # search needs no more than this and `overlap_depths`: move, score 48 poses in 2 ms, keep the best
        share, degrees = fit["covered"], fit["tilt"]

    # 2. 2D silhouette search
    outlines = eng.search_outline([[0, 0], [100, 0], [100, 40], [20, 40]], top=10)

    # 3. Static collision & connector check
    report = eng.check_model("assembly.ldr", tolerance_ldu=0.35)
    loose = report["groups"][1:]  # parts not joined to the largest group
    report["collisions"]     # idx_a, idx_b (line order in the file), min_overlap_ldu
    report["joints"]         # [a, b] pairs held by a stud, pin, axle, bar, tow ball or click hinge
    report["turned_axles"]   # axles that cannot be in their axle hole as they are turned: axle, hole, degrees,
                             # holes_apart (near 0: turning the axle is enough; else its holes disagree)
    report["open_sockets"]   # connectors nothing is attached to: kind, pos, axis, half_len
    report["missing_parts"]  # not in the atlas, or without a solid (cloth), so not checked

    # The same for parts in memory; NumPy arrays are fine for rot and pos
    report = eng.check_parts([{"part_id": "3001", "rot": np.eye(3), "pos": [0, 0, 0]}])
    # Only overlaps, for many placements of a few parts next to the same fixed ones
    eng.overlap_depths([[part_here], [part_there]], fixed=neighbours)["depths"]  # LDU, 0 = clear

    # The other side of the bike: left wedges become right wedges; None if there is no such part
    right = eng.mirror_parts(left)

    # 4. v0.2 clear-mouth connectors, mounting solvers, sweep & kinematic rigidity
    free = eng.free_connectors("assembly.ldr", kinds=["PinHole", "AxleHole"], min_clearance_ldu=16.0)
    two_pin = eng.solve_two_pins([0, 0, 0], [80, 0, 0], [0, 0, 0], [48, 64, 0], [0, 0, 1])
    links = eng.solve_pin_and_link([0, 0, 0], [60, 0, 0], [0, 0, 0], [[80, 0, 0]], [0, 0, 1], target_angle_deg=35.0)
    mounts = eng.solve_ball_mount(target_rot, target_pos, panel_anchors, frame_sockets, panel_parts=panel, obstacles=chassis)
    sweep = eng.check_sweep("assembly.ldr", moving_indices=[10, 11, 12], pivot=[0, -200, -400], axis=[0, 1, 0], angle_min_deg=-30, angle_max_deg=30)
    mob = eng.check_mobility("assembly.ldr")  # free_dofs == 0 means structurally rigid

    # 5. Multi-part Laminate @grad pose optimization (with obstacles & smooth coverage)
    opt = eng.optimize_assembly(problem_dict)
```

`Engine` and `PreparedSurface` are guarded by an internal `threading.RLock`, enforce C-contiguous aligned `float32` buffers via `np.require(..., ["C", "A"])`, and verify `tenon_abi_version() == 3` at load time.

---

## 3. C-ABI v3 Reference (`crates/tenon-ffi` -> `libtenon`)

All functions wrap execution in `catch_unwind` (never aborting across FFI) and record thread-local error messages retrievable via `tenon_last_error()`. Every returned `char*` must be freed with `tenon_free_string`.

```c
uint32_t tenon_abi_version(void); // returns 3
char*    tenon_last_error(void);
void     tenon_free_string(char* ptr);

TenonEngine* tenon_engine_new(const char* atlas_path, const char* backend, uint32_t threads);
void         tenon_engine_free(TenonEngine* handle);
char*        tenon_engine_info_json(const TenonEngine* handle);

TenonPreparedSurface* tenon_prepare_surface(
    const TenonEngine* handle,
    const float* points_xyz, const float* normals_xyz, size_t count,
    float cell, float pad);
void  tenon_surface_free(TenonPreparedSurface* surf);

char* tenon_search_prepared_surface_json(
    const TenonEngine* handle, const TenonPreparedSurface* surf, const char* query_json);
char* tenon_score_poses_json(
    const TenonEngine* handle, const TenonPreparedSurface* surf, const char* query_json);
char* tenon_search_surface_json(
    const TenonEngine* handle,
    const float* points_xyz, const float* normals_xyz, size_t count,
    float cell, float pad, const char* query_json);
char* tenon_search_outline_json(const TenonEngine* handle, const char* query_json);
char* tenon_check_model_json(const TenonEngine* handle, const char* ldr_path, float tolerance_ldu);
char* tenon_check_parts_json(const TenonEngine* handle, const char* parts_json, float tolerance_ldu);
char* tenon_mirror_parts_json(const TenonEngine* handle, const char* parts_json);
char* tenon_overlap_depths_json(const TenonEngine* handle, const char* query_json, float tolerance_ldu);
char* tenon_free_connectors_json(const TenonEngine* handle, const char* query_json);
char* tenon_check_sweep_json(const TenonEngine* handle, const char* query_json);
char* tenon_check_mobility_json(const TenonEngine* handle, const char* query_json);
char* tenon_solve_two_pins_json(const char* query_json);
char* tenon_solve_pin_and_link_json(const char* query_json);
char* tenon_solve_ball_mount_json(const TenonEngine* handle, const char* query_json);
char* tenon_optimize_assembly_json(const TenonEngine* handle, const char* problem_json); // feature = "laminate"
```

Supported `backend` strings: `"auto"`, `"metal"`, `"cpu"`, `"laminate"`.
