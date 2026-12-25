# CLAUDE.md — Claude Code & Claude Desktop Guide for Tenon

Read [`AGENTS.md`](AGENTS.md) for the complete architecture, coordinate conventions, and contributor invariants. This file summarizes the fastest Claude-specific workflow.

---

## Registering Tenon as an MCP Server

Build once, compile `parts.atlas` once from your local LDraw library, and register `tenon mcp`:

```bash
cargo build --release
./target/release/tenon --threads 8 build-atlas --ldraw "/path/to/ldraw" --out /path/to/parts.atlas

# Claude Code (CLI):
claude mcp add tenon -- /path/to/tenon/target/release/tenon --threads 4 mcp --atlas /path/to/parts.atlas
```

Or in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "tenon": {
      "command": "/path/to/tenon/target/release/tenon",
      "args": ["--threads", "4", "mcp", "--atlas", "/path/to/parts.atlas", "--backend", "auto"]
    }
  }
}
```

---

## How Claude Should Use Tenon During LEGO CAD Sessions

- **Do NOT write Python/NumPy/SciPy loops** to test candidate LDraw parts against a fairing surface or 2D outline — call Tenon's MCP tools instead (typically **10,000–70,000× faster** and uses Apple Metal GPU on macOS).
- **Use stateful surface handles**:
  1. Call `prepare_surface` once per fairing patch (`points`, `normals`, `cell: 4.0`, `pad: 48.0`) -> get `surface_id`.
  2. Call `search_prepared_surface` repeatedly with different anchors, `symmetric: true/false`, `min_extent`/`max_extent`, `colors`, or `out_penalty`.
  3. Call `release_surface` when moving on to a different region of the model.
- **Remember LDraw Y-down**: `-Y` is up, `20 LDU = 1 stud`, `8 LDU = 1 plate`, `24 LDU = 1 brick`. For `symmetric: true`, anchors must lie on or near `x = 0` (within 10 LDU; they are moved onto it).
- **Jointly fit neighboring panels**: after finding candidate parts via `search_prepared_surface`, call `optimize_assembly` to co-optimize multiple parts simultaneously against one or more fairing surfaces, shared seam/stud sockets, crease targets, fixed `obstacles` (smooth SDF repulsion), `auto_clearance: true`, and optional `config.cover_weight` smooth coverage.
- **Solve mounts & check kinematics natively**: use `free_connectors` to find unobstructed attachment mouths, `solve_two_pins` / `solve_pin_and_link` for tilted Technic links, `solve_ball_mount` for 2/3-ball tow-ball mounts (enforces the 38° socket-plate cone and solid obstacles), `check_sweep` for steering forks/swingarms, and `check_mobility` to verify rigid frames (`free_dofs == 0`) vs. intentional mechanism DOFs.
- **Always validate your `.ldr` / `.mpd`**: call `check_model` after every structural edit to confirm `collision_count == 0` (or inspect exact overlap depths), verify `groups` connectivity across all 18 connector kinds (including gears, chains/sprockets, big ball joints, hinges, and tyres), and locate open attachment points (`open_sockets`).

---

## Quick Reference When Working Inside This Repo

- **Rust workspace**: 8 crates under `crates/tenon-*` (`edition = "2024"`, dual MIT/Apache-2.0).
- **Laminate kernels**: `crates/tenon-laminate/laminate/{tenon.lam, tenon.lay, problems.json}` with precompiled C99 & Metal code checked into `crates/tenon-laminate/generated/`.
- **Tests**: `cargo test` + `cargo check -p tenon-cli -p tenon-ffi --no-default-features`.
- **Detailed docs**:
  - [`AGENTS.md`](AGENTS.md) — full operational & contributor rules
  - [`docs/architecture.md`](docs/architecture.md) — internals & adding new GPU backends
  - [`docs/laminate.md`](docs/laminate.md) — Laminate `.lam`/`.lay` & `@grad` AD guide
  - [`docs/mcp-and-python.md`](docs/mcp-and-python.md) — MCP schemas, Python API, & C-ABI v3
