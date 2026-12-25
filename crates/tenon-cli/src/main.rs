//! `tenon` CLI & stateful MCP server for Tenon.

use anyhow::{Context, Result, bail};
use tenon_atlas::Atlas;
use tenon_atlas::builder::{BuildConfig, build_atlas};
use tenon_core::{
    Anchor, ComputeBackend, PartSkinCache, PoseQuery, PreparedSurface, SurfaceQuery, mirror_parts,
    score_poses_cached,
};
use tenon_cpu::CpuBackend;
use tenon_cpu::kinematics::{
    BallMountQuery, FreeConnectorsQuery, MobilityQuery, PinAndLinkQuery, SweepQuery, TwoPinsQuery,
    check_mobility, check_sweep, free_connectors, solve_ball_mount, solve_pin_and_link,
    solve_two_pins,
};
use tenon_cpu::outline::{OutlineQuery, search_outline};
use tenon_cpu::verify::{check_model, overlap_depths};
#[cfg(feature = "laminate")]
use tenon_laminate::{AssemblyOptProblem, LaminateBackend, optimize_assembly};
use tenon_ldraw::{ConnectorKind, LDrawLibrary, PlacedPart, RebrickableColors, load_model};
use tenon_metal::MetalBackend;
use clap::{Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "tenon",
    about = "Tenon: fast cross-platform LEGO geometry, search, and verification engine"
)]
struct Cli {
    /// Max CPU worker threads (default: 4 to stay cool on laptop P-cores; 0 = all cores)
    #[arg(long, global = true, default_value_t = 4)]
    threads: usize,

    #[command(subcommand)]
    cmd: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum BackendChoice {
    Auto,
    Metal,
    Cpu,
    #[cfg(feature = "laminate")]
    Laminate,
}

#[derive(Subcommand)]
enum Command {
    /// Compile an LDraw library (+ optional Rebrickable elements.csv.gz) into a binary parts.atlas
    BuildAtlas {
        /// One or more LDraw root directories (earlier wins)
        #[arg(long = "ldraw", required = true)]
        ldraw_dirs: Vec<PathBuf>,
        /// Optional Rebrickable elements.csv.gz for part color availability
        #[arg(long)]
        rebrickable: Option<PathBuf>,
        /// Output path for compiled binary atlas (published atomically)
        #[arg(long, default_value = "parts.atlas")]
        out: PathBuf,
        /// Include non-structural parts (stickers, minifigs, Duplo, etc.) and non-canonical IDs
        #[arg(long)]
        include_all: bool,
    },
    /// Inspect an atlas file
    Info {
        #[arg(long)]
        atlas: PathBuf,
    },
    /// Search catalog parts fitting a 3D target surface JSON file
    SearchSurface {
        #[arg(long)]
        atlas: PathBuf,
        #[arg(long)]
        surface: PathBuf,
        #[arg(long, value_enum, default_value_t = BackendChoice::Auto)]
        backend: BackendChoice,
        #[arg(long, default_value_t = 4.0)]
        cell: f32,
        #[arg(long, default_value_t = 48.0)]
        pad: f32,
        #[arg(long)]
        json_out: bool,
    },
    /// Search catalog parts matching a 2D polygon silhouette JSON file
    SearchOutline {
        #[arg(long)]
        atlas: PathBuf,
        #[arg(long)]
        query: PathBuf,
        #[arg(long)]
        json_out: bool,
    },
    /// Check an `.ldr` / `.mpd` assembly for overlaps, joints, and open clean-room connectors
    Check {
        #[arg(long)]
        atlas: PathBuf,
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value_t = 0.35)]
        tolerance: f32,
        #[arg(long)]
        json_out: bool,
    },
    /// Find unmated connectors whose insertion mouth/corridor is clear of solid plastic
    FreeConnectors {
        #[arg(long)]
        atlas: PathBuf,
        #[arg(long)]
        model: PathBuf,
        /// Optional connector kinds to include (comma-separated, e.g. PinHole,AxleHole,Stud)
        #[arg(long, value_delimiter = ',')]
        kinds: Vec<String>,
        #[arg(long, default_value_t = 16.0)]
        min_clearance: f32,
        #[arg(long, default_value_t = 4.5)]
        corridor_radius: f32,
        #[arg(long, default_value_t = 0.35)]
        tolerance: f32,
        #[arg(long)]
        json_out: bool,
    },
    /// Sweep a moving sub-assembly around a hinge/steering axis to verify dynamic clearance
    CheckSweep {
        #[arg(long)]
        atlas: PathBuf,
        #[arg(long)]
        model: PathBuf,
        /// Part indices belonging to the moving sub-assembly (comma-separated, 0-based)
        #[arg(long, value_delimiter = ',', required = true)]
        moving: Vec<usize>,
        /// World pivot point `x,y,z` in LDU
        #[arg(long)]
        pivot: String,
        /// World rotation axis `ax,ay,az`
        #[arg(long)]
        axis: String,
        #[arg(long, allow_hyphen_values = true)]
        min_deg: f32,
        #[arg(long, allow_hyphen_values = true)]
        max_deg: f32,
        #[arg(long, default_value_t = 25)]
        steps: usize,
        #[arg(long, default_value_t = 0.35)]
        tolerance: f32,
        #[arg(long)]
        json_out: bool,
    },
    /// Analyze infinitesimal kinematic rigidity and free degrees of freedom (DOFs) of a model
    CheckMobility {
        #[arg(long)]
        atlas: PathBuf,
        #[arg(long)]
        model: PathBuf,
        /// Optional ground part indices (comma-separated; empty auto-grounds largest hub)
        #[arg(long, value_delimiter = ',')]
        ground: Vec<usize>,
        /// Optional subset of part indices to analyze (comma-separated)
        #[arg(long, value_delimiter = ',')]
        subset: Vec<usize>,
        /// Treat Technic pins as torsionally rigid instead of free hinges
        #[arg(long)]
        friction_pins_rigid: bool,
        #[arg(long, default_value_t = 0.35)]
        tolerance: f32,
        #[arg(long)]
        json_out: bool,
    },
    /// Benchmark CPU (Rayon) vs Apple Metal GPU (and Laminate C99) head-to-head on a surface file
    Bench {
        #[arg(long)]
        atlas: PathBuf,
        #[arg(long)]
        surface: PathBuf,
        #[arg(long, default_value_t = 5)]
        iters: usize,
        #[arg(long, default_value_t = 4.0)]
        cell: f32,
        #[arg(long, default_value_t = 48.0)]
        pad: f32,
    },
    /// Jointly optimize 6-DOF poses of multiple coupled LEGO parts using Laminate `@grad` AD
    #[cfg(feature = "laminate")]
    OptimizeAssembly {
        #[arg(long)]
        atlas: PathBuf,
        #[arg(long)]
        problem: PathBuf,
        #[arg(long)]
        json_out: bool,
    },
    /// Run a persistent stateful MCP stdio server keeping the mmap'd atlas, Metal GPU, and prepared surfaces hot
    Mcp {
        #[arg(long)]
        atlas: PathBuf,
        #[arg(long, value_enum, default_value_t = BackendChoice::Auto)]
        backend: BackendChoice,
    },
}

#[derive(Debug, Deserialize, Serialize)]
struct SurfaceInput {
    points: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    #[serde(default)]
    anchors: Vec<AnchorSpec>,
    #[serde(default)]
    query: SurfaceQuery,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(untagged)]
enum AnchorSpec {
    Full(Anchor),
    PosNormal { pos: [f32; 3], normal: [f32; 3] },
}

impl SurfaceInput {
    fn into_parts(mut self) -> Result<(Vec<[f32; 3]>, Vec<[f32; 3]>, SurfaceQuery)> {
        if self.query.anchors.is_empty() {
            for a in self.anchors {
                match a {
                    AnchorSpec::Full(anc) => self.query.anchors.push(anc),
                    AnchorSpec::PosNormal { pos, normal } => {
                        self.query.anchors.push(Anchor::from_normal(pos, normal)?);
                    }
                }
            }
        }
        Ok((self.points, self.normals, self.query))
    }
}

fn trunc_utf8(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn parse_vec3_csv(s: &str, label: &str) -> Result<[f32; 3]> {
    let parts: Vec<&str> = s.split(',').map(str::trim).collect();
    if parts.len() != 3 {
        bail!("{label} must be three comma-separated numbers `x,y,z`, got `{s}`");
    }
    Ok([
        parts[0].parse().with_context(|| format!("invalid {label} x"))?,
        parts[1].parse().with_context(|| format!("invalid {label} y"))?,
        parts[2].parse().with_context(|| format!("invalid {label} z"))?,
    ])
}

fn parse_connector_kinds(raw: &[String]) -> Result<Vec<ConnectorKind>> {
    let mut out = Vec::with_capacity(raw.len());
    for s in raw {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            continue;
        }
        let k: ConnectorKind = serde_json::from_value(Value::String(trimmed.to_string()))
            .with_context(|| format!("unknown connector kind `{trimmed}`"))?;
        out.push(k);
    }
    Ok(out)
}

fn make_backend(choice: BackendChoice) -> Result<Box<dyn ComputeBackend>> {
    match choice {
        BackendChoice::Cpu => Ok(Box::new(CpuBackend::new())),
        BackendChoice::Metal => Ok(Box::new(MetalBackend::new()?)),
        #[cfg(feature = "laminate")]
        BackendChoice::Laminate => Ok(Box::new(LaminateBackend::new())),
        BackendChoice::Auto => match MetalBackend::new() {
            Ok(m) => Ok(Box::new(m)),
            Err(_) => Ok(Box::new(CpuBackend::new())),
        },
    }
}

fn main() -> Result<()> {
    // Rust ignores SIGPIPE, so that `tenon ... | head` would panic: stop quietly like other tools
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    let cli = Cli::parse();
    if cli.threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(cli.threads)
            .build_global();
    }

    match cli.cmd {
        Command::BuildAtlas {
            ldraw_dirs,
            rebrickable,
            out,
            include_all,
        } => {
            let t0 = Instant::now();
            let lib = LDrawLibrary::open(&ldraw_dirs)?;
            eprintln!(
                "Indexed {} LDraw files ({} top-level parts) in {:.0} ms",
                lib.file_count(),
                lib.part_ids().len(),
                t0.elapsed().as_secs_f64() * 1000.0
            );

            let reb = if let Some(path) = rebrickable {
                let tr = Instant::now();
                let r = RebrickableColors::load(&path)?;
                eprintln!(
                    "Loaded Rebrickable colors in {:.0} ms",
                    tr.elapsed().as_secs_f64() * 1000.0
                );
                Some(r)
            } else {
                None
            };

            let cfg = BuildConfig {
                skip_non_structural: !include_all,
                canonical_ids_only: !include_all,
                ..if include_all {
                    BuildConfig { min_extent: 0.0, max_extent: f32::INFINITY, ..Default::default() }
                } else {
                    BuildConfig::default()
                }
            };
            let tb = Instant::now();
            let stats = build_atlas(&lib, reb.as_ref(), &out, &cfg)?;
            println!(
                "Built {} in {:.2} s: {} parts baked (from {} scanned), {} coarse pts, {} fine pts, {} connectors, {:.2} MB",
                out.display(),
                tb.elapsed().as_secs_f64(),
                stats.baked_parts,
                stats.scanned_parts,
                stats.total_coarse_points,
                stats.total_fine_points,
                stats.total_connectors,
                (stats.output_bytes as f64) / (1024.0 * 1024.0)
            );
        }

        Command::Info { atlas } => {
            let t0 = Instant::now();
            let a = Atlas::open(&atlas)?;
            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let sym_parts = a.parts().iter().filter(|p| p.sym_mask() != 0).count();
            let sym_all3 = a.parts().iter().filter(|p| p.sym_mask() == 0b111).count();
            println!("Atlas: {} (mmap + validated in {:.3} ms)", atlas.display(), load_ms);
            println!(
                "  Parts:          {} ({} with >=1 mirror plane, {} all-3-axis)",
                a.parts().len(),
                sym_parts,
                sym_all3
            );
            println!(
                "  Lookup only:    {} (renamed parts and subparts, not searched)",
                a.parts().iter().filter(|p| p.is_lookup_only()).count()
            );
            println!("  Has colors:     {}", a.has_colors());
            let twins = (0..a.parts().len())
                .filter(|&i| a.mirror_image(i).is_some_and(|(j, _)| j != i))
                .count();
            println!("  Mirror images:  {} parts have a sister part", twins);
            println!("  Coarse points:  {} (16B each)", a.coarse_points().len());
            println!("  Fine points:    {} (16B each)", a.fine_points().len());
            println!("  Outline views:  {}", a.outline_views().len());
            println!("  Connectors:     {}", a.connectors().len());
            println!("  Solid boxes:    {}", a.collision_boxes().len());
        }

        Command::SearchSurface {
            atlas,
            surface,
            backend,
            cell,
            pad,
            json_out,
        } => {
            let a = Atlas::open(&atlas)?;
            let be = make_backend(backend)?;
            let input: SurfaceInput = serde_json::from_str(
                &fs::read_to_string(&surface)
                    .with_context(|| format!("reading {}", surface.display()))?,
            )?;
            let (pts, nrms, query) = input.into_parts()?;
            let prep = be.prepare_surface(&pts, &nrms, cell, pad)?;
            let report = be.search_surface(&a, prep.as_ref(), &query)?;

            if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "surface_build_ms": prep.grid().build_ms,
                        "report": report,
                    }))?
                );
            } else {
                println!(
                    "[{}] grid={:.2} ms | search={:.2} ms (coarse={:.2} ms, refine={:.2} ms) | parts={} coarse_poses={} refined={}",
                    report.backend,
                    prep.grid().build_ms,
                    report.total_ms,
                    report.coarse_ms,
                    report.refine_ms,
                    report.candidate_parts,
                    report.coarse_poses_tested,
                    report.refined_poses
                );
                for m in &report.matches {
                    println!(
                        "  {:7.0} good {:6.0} out {:5.0}  {:8} {}",
                        m.score,
                        m.good,
                        m.out,
                        m.part_id,
                        trunc_utf8(&m.desc, 64)
                    );
                }
            }
        }

        Command::SearchOutline {
            atlas,
            query,
            json_out,
        } => {
            let a = Atlas::open(&atlas)?;
            let q: OutlineQuery = serde_json::from_str(&fs::read_to_string(&query)?)?;
            let report = search_outline(&a, &q);
            if json_out {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Outline search: {:.2} ms (stage1={:.2} ms, stage2={:.2} ms) | views={} shortlist={}",
                    report.total_ms,
                    report.stage1_ms,
                    report.stage2_ms,
                    report.candidate_views,
                    report.shortlisted
                );
                for m in &report.matches {
                    println!(
                        "  IoU {:.3}  {:5} flip={} ang={:5.1} off=({:5.1},{:5.1})  {:8} {}",
                        m.iou,
                        m.view,
                        m.flip as u8,
                        m.angle_deg,
                        m.offset_ldu[0],
                        m.offset_ldu[1],
                        m.part_id,
                        trunc_utf8(&m.desc, 52)
                    );
                }
            }
        }

        Command::Check {
            atlas,
            model,
            tolerance,
            json_out,
        } => {
            let a = Atlas::open(&atlas)?;
            let placed = load_model(&model)?;
            let report = check_model(&a, &placed, tolerance);
            if json_out {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Checked {} parts ({} missing from atlas) in {:.2} ms: {} potential overlaps, {} joints, {} connected group(s), {} mated connectors, {} open connectors",
                    report.parts_checked,
                    report.missing_from_atlas,
                    report.elapsed_ms,
                    report.collision_count,
                    report.joints.len(),
                    report.groups.len(),
                    report.mated_connectors,
                    report.open_connectors
                );
                if !report.missing_parts.is_empty() {
                    println!("  NOT CHECKED (not in atlas, or no solid shape): {}", report.missing_parts.join(", "));
                }
                for t in report.turned_axles.iter().take(20) {
                    println!(
                        "  TURNED AXLE: #{} in the axle hole of #{}, {:.0} degrees off; holes on this axle up to {:.0} degrees apart",
                        t.axle, t.hole, t.degrees, t.holes_apart
                    );
                }
                for c in report.collisions.iter().take(20) {
                    println!(
                        "  OVERLAP {:.2} LDU: #{} {} <-> #{} {}",
                        c.min_overlap_ldu, c.idx_a, c.part_a, c.idx_b, c.part_b
                    );
                }
            }
        }

        Command::FreeConnectors {
            atlas,
            model,
            kinds,
            min_clearance,
            corridor_radius,
            tolerance,
            json_out,
        } => {
            let a = Atlas::open(&atlas)?;
            let placed = load_model(&model)?;
            let query = FreeConnectorsQuery {
                kinds: parse_connector_kinds(&kinds)?,
                min_clearance_ldu: min_clearance,
                corridor_radius_ldu: corridor_radius,
                tolerance_ldu: tolerance,
                ..Default::default()
            };
            let report = free_connectors(&a, &placed, &query)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Free connectors: {} clear (out of {} open) in {:.2} ms",
                    report.clear_count, report.total_open, report.elapsed_ms
                );
                for c in report.connectors.iter().take(30) {
                    println!(
                        "  #{} {:8} {:15?} pos=({:6.1},{:6.1},{:6.1}) clear_dirs={}",
                        c.part_index,
                        c.part_id,
                        c.kind,
                        c.pos[0],
                        c.pos[1],
                        c.pos[2],
                        c.clear_dirs.len()
                    );
                }
            }
        }

        Command::CheckSweep {
            atlas,
            model,
            moving,
            pivot,
            axis,
            min_deg,
            max_deg,
            steps,
            tolerance,
            json_out,
        } => {
            let a = Atlas::open(&atlas)?;
            let placed = load_model(&model)?;
            let query = SweepQuery {
                moving_indices: moving,
                pivot: parse_vec3_csv(&pivot, "pivot")?,
                axis: parse_vec3_csv(&axis, "axis")?,
                angle_min_deg: min_deg,
                angle_max_deg: max_deg,
                steps,
                tolerance_ldu: tolerance,
            };
            let report = check_sweep(&a, &placed, &query)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Sweep ({} steps, [{:.1}, {:.1}] deg) in {:.2} ms: {} | safe=[{:.1}, {:.1}] deg | worst={:.2} LDU @ {:.1} deg ({} hitting pairs)",
                    report.steps_checked,
                    min_deg,
                    max_deg,
                    report.elapsed_ms,
                    if report.clear { "CLEAR" } else { "COLLISION" },
                    report.safe_min_deg,
                    report.safe_max_deg,
                    report.worst_overlap_ldu,
                    report.worst_angle_deg,
                    report.hits.len()
                );
                for h in report.hits.iter().take(20) {
                    println!(
                        "  HIT {:.2} LDU (first {:.1} deg, worst {:.1} deg): moving #{} {} <-> static #{} {}",
                        h.max_overlap_ldu,
                        h.first_angle_deg,
                        h.worst_angle_deg,
                        h.moving_idx,
                        h.part_moving,
                        h.static_idx,
                        h.part_static
                    );
                }
            }
        }

        Command::CheckMobility {
            atlas,
            model,
            ground,
            subset,
            friction_pins_rigid,
            tolerance,
            json_out,
        } => {
            let a = Atlas::open(&atlas)?;
            let placed = load_model(&model)?;
            let query = MobilityQuery {
                ground_indices: ground,
                subset_indices: subset,
                friction_pins_rigid,
                tolerance_ldu: tolerance,
            };
            let report = check_mobility(&a, &placed, &query)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Mobility ({} parts -> {} clusters) in {:.2} ms: {} free DOF(s), {} rigid body/bodies, {} movable part(s)",
                    report.analyzed_parts,
                    report.contracted_clusters,
                    report.elapsed_ms,
                    report.free_dofs,
                    report.rigid_bodies.len(),
                    report.movable_parts.len()
                );
                for m in report.modes.iter().take(20) {
                    println!(
                        "  mode #{}: {:11} ({} parts, sample {:?})",
                        m.mode_index, m.kind, m.moving_part_count, m.sample_parts
                    );
                }
            }
        }

        Command::Bench {
            atlas,
            surface,
            iters,
            cell,
            pad,
        } => {
            let t_open = Instant::now();
            let a = Atlas::open(&atlas)?;
            let mmap_ms = t_open.elapsed().as_secs_f64() * 1000.0;
            let input: SurfaceInput = serde_json::from_str(&fs::read_to_string(&surface)?)?;
            let (pts, nrms, query) = input.into_parts()?;

            println!(
                "Atlas mmap+validate: {:.3} ms ({} parts) | Surface: {} pts | Query: sym={} extent=[{:.0},{:.0}] anchors={} K={}",
                mmap_ms,
                a.parts().len(),
                pts.len(),
                query.symmetric,
                query.min_extent,
                query.max_extent,
                query.anchors.len(),
                query.refine_top_k
            );

            // CPU Rayon benchmark (warmup + median of `iters` runs)
            let cpu = CpuBackend::new();
            let cpu_prep = cpu.prepare_surface(&pts, &nrms, cell, pad)?;
            let _ = cpu.search_surface(&a, cpu_prep.as_ref(), &query)?;
            let mut cpu_runs = Vec::new();
            let mut cpu_last = None;
            for _ in 0..iters.max(1) {
                let r = cpu.search_surface(&a, cpu_prep.as_ref(), &query)?;
                cpu_runs.push((r.total_ms, r.coarse_ms, r.refine_ms));
                cpu_last = Some(r);
            }
            cpu_runs.sort_by(|x, y| x.0.total_cmp(&y.0));
            let cpu_med = cpu_runs[cpu_runs.len() / 2];
            let cpu_rep = cpu_last.unwrap();
            println!(
                "  CPU ({} threads): grid={:.2} ms | median={:.2} ms (coarse={:.2} ms, refine={:.2} ms) | parts={} poses={} refined={}",
                rayon::current_num_threads(),
                cpu_prep.grid().build_ms,
                cpu_med.0,
                cpu_med.1,
                cpu_med.2,
                cpu_rep.candidate_parts,
                cpu_rep.coarse_poses_tested,
                cpu_rep.refined_poses
            );

            // Metal GPU benchmark (warmup + median + full top-N parity report)
            match MetalBackend::new() {
                Ok(metal) => {
                    let m_prep = metal.prepare_surface(&pts, &nrms, cell, pad)?;
                    let warm = metal.search_surface(&a, m_prep.as_ref(), &query)?;
                    let mut m_runs = Vec::new();
                    let mut m_last = None;
                    for _ in 0..iters.max(1) {
                        let r = metal.search_surface(&a, m_prep.as_ref(), &query)?;
                        m_runs.push((r.total_ms, r.coarse_ms, r.refine_ms));
                        m_last = Some(r);
                    }
                    m_runs.sort_by(|x, y| x.0.total_cmp(&y.0));
                    let m_med = m_runs[m_runs.len() / 2];
                    let m_rep = m_last.unwrap();

                    let n_cmp = cpu_rep.matches.len().min(m_rep.matches.len());
                    let exact_ranks = (0..n_cmp)
                        .filter(|&i| cpu_rep.matches[i].part_id == m_rep.matches[i].part_id)
                        .count();
                    let cpu_set: std::collections::HashSet<&str> =
                        cpu_rep.matches.iter().map(|m| m.part_id.as_str()).collect();
                    let shared = m_rep
                        .matches
                        .iter()
                        .filter(|m| cpu_set.contains(m.part_id.as_str()))
                        .count();

                    println!(
                        "  Metal ({}): first={:.2} ms | warm median={:.2} ms (coarse={:.2} ms, refine={:.2} ms) | speedup vs CPU: {:.2}x | parity: {}/{} shared, {}/{} exact rank",
                        metal.device_name(),
                        warm.total_ms,
                        m_med.0,
                        m_med.1,
                        m_med.2,
                        cpu_med.0 / m_med.0.max(1e-6),
                        shared,
                        n_cmp,
                        exact_ranks,
                        n_cmp
                    );

                    println!("  Top 8 comparison (CPU vs Metal):");
                    for i in 0..8.min(n_cmp) {
                        let c = &cpu_rep.matches[i];
                        let m = &m_rep.matches[i];
                        println!(
                            "    #{:2}  CPU: {:7} {:6.0} (g={:6.0} o={:4.0})  |  Metal: {:7} {:6.0} (g={:6.0} o={:4.0})  {}",
                            i + 1,
                            c.part_id,
                            c.score,
                            c.good,
                            c.out,
                            m.part_id,
                            m.score,
                            m.good,
                            m.out,
                            trunc_utf8(&m.desc, 42)
                        );
                    }
                }
                Err(e) => {
                    println!("  Metal unavailable ({e}); showing CPU top 8:");
                    for (i, c) in cpu_rep.matches.iter().take(8).enumerate() {
                        println!(
                            "    #{:2}  {:7} {:6.0} (g={:6.0} o={:4.0})  {}",
                            i + 1,
                            c.part_id,
                            c.score,
                            c.good,
                            c.out,
                            trunc_utf8(&c.desc, 55)
                        );
                    }
                }
            }

            #[cfg(feature = "laminate")]
            {
                let lam = LaminateBackend::new();
                let l_prep = lam.prepare_surface(&pts, &nrms, cell, pad)?;
                let _ = lam.search_surface(&a, l_prep.as_ref(), &query)?;
                let mut l_runs = Vec::new();
                let mut l_last = None;
                for _ in 0..iters.max(1) {
                    let r = lam.search_surface(&a, l_prep.as_ref(), &query)?;
                    l_runs.push((r.total_ms, r.coarse_ms, r.refine_ms));
                    l_last = Some(r);
                }
                l_runs.sort_by(|x, y| x.0.total_cmp(&y.0));
                let l_med = l_runs[l_runs.len() / 2];
                let l_rep = l_last.unwrap();
                let n_cmp = cpu_rep.matches.len().min(l_rep.matches.len());
                let exact_ranks = (0..n_cmp)
                    .filter(|&i| cpu_rep.matches[i].part_id == l_rep.matches[i].part_id)
                    .count();
                let cpu_set: std::collections::HashSet<&str> =
                    cpu_rep.matches.iter().map(|m| m.part_id.as_str()).collect();
                let shared = l_rep
                    .matches
                    .iter()
                    .filter(|m| cpu_set.contains(m.part_id.as_str()))
                    .count();
                println!(
                    "  Laminate (C99):   median={:.2} ms (coarse={:.2} ms, refine={:.2} ms) | parity vs CPU: {}/{} shared, {}/{} exact rank",
                    l_med.0, l_med.1, l_med.2, shared, n_cmp, exact_ranks, n_cmp
                );
            }
        }

        #[cfg(feature = "laminate")]
        Command::OptimizeAssembly {
            atlas,
            problem,
            json_out,
        } => {
            let a = Atlas::open(&atlas)?;
            let prob: AssemblyOptProblem = serde_json::from_str(
                &fs::read_to_string(&problem)
                    .with_context(|| format!("reading {}", problem.display()))?,
            )?;
            let rep = optimize_assembly(&a, &prob)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&rep)?);
            } else {
                println!(
                    "[{}] Optimized {} parts in {:.2} ms ({} outer iters, {} energy / {} VJP evals): energy {:.1} -> {:.1} | obstacle_overlap {:.2} -> {:.2} LDU | covered {:.3} -> {:.3}",
                    rep.backend,
                    rep.parts.len(),
                    rep.elapsed_ms,
                    rep.outer_iters,
                    rep.energy_evals,
                    rep.vjp_evals,
                    rep.initial_energy,
                    rep.final_energy,
                    rep.before_max_obstacle_overlap_ldu,
                    rep.after_max_obstacle_overlap_ldu,
                    rep.before_covered,
                    rep.after_covered
                );
                for (i, p) in rep.parts.iter().enumerate() {
                    println!(
                        "  part #{i} {:8} score {:6.0} -> {:6.0} (good {:6.0}->{:6.0}, out {:5.0}->{:5.0}) | moved {:.2} LDU, {:.2} deg | {}",
                        p.part_id,
                        p.before_score,
                        p.after_score,
                        p.before_good,
                        p.after_good,
                        p.before_out,
                        p.after_out,
                        p.delta_translation_ldu,
                        p.delta_rotation_deg,
                        trunc_utf8(&p.desc, 42)
                    );
                }
                for (i, s) in rep.sockets.iter().enumerate() {
                    println!(
                        "  socket #{i} (#{} <-> #{}) gap {:.2} -> {:.2} LDU | axis {:.2} -> {:.2} deg",
                        s.part_a,
                        s.part_b,
                        s.before_gap_ldu,
                        s.after_gap_ldu,
                        s.before_axis_deg,
                        s.after_axis_deg
                    );
                }
            }
        }

        Command::Mcp { atlas, backend } => {
            run_mcp_server(&atlas, backend)?;
        }
    }

    Ok(())
}

const MAX_PREPARED_SURFACES: usize = 32;
const MAX_MCP_SURFACE_POINTS: usize = 5_000_000;

struct McpState {
    surfaces: HashMap<String, Box<dyn PreparedSurface>>,
    skin_cache: PartSkinCache,
    next_id: u64,
}

/// Persistent stateful JSON-RPC 2.0 MCP server over stdio keeping `Atlas`, `ComputeBackend`,
/// and prepared surfaces hot across agent turns (implements `ping`, `-32700` parse errors,
/// panic isolation, and `prepare_surface`/`search_prepared_surface`/`release_surface`).
fn run_mcp_server(atlas_path: &PathBuf, choice: BackendChoice) -> Result<()> {
    let atlas = Atlas::open(atlas_path)?;
    let backend = make_backend(choice)?;
    let mut state = McpState {
        surfaces: HashMap::new(),
        skin_cache: PartSkinCache::new(),
        next_id: 1,
    };
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                writeln!(stdout, "{}", serde_json::to_string(&err_resp)?)?;
                stdout.flush()?;
                continue;
            }
        };
        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");

        let resp = match method {
            "initialize" => json!({
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "tenon", "version": env!("CARGO_PKG_VERSION") }
            }),
            "notifications/initialized" => continue,
            "ping" => json!({}),
            "tools/list" => {
                #[allow(unused_mut)]
                let mut tools = match json!([
                    {
                        "name": "atlas_info",
                        "description": "Return active compute backend, loaded LEGO atlas stats, and prepared surface count.",
                        "inputSchema": { "type": "object", "properties": {} }
                    },
                    {
                        "name": "prepare_surface",
                        "description": "Build and cache a 3D surface Voronoi grid (and upload to GPU) for repeated searches. Returns a surface_id.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "points": { "type": "array", "items": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 } },
                                "normals": { "type": "array", "items": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 } },
                                "cell": { "type": "number", "default": 4.0 },
                                "pad": { "type": "number", "default": 48.0 }
                            },
                            "required": ["points", "normals"]
                        }
                    },
                    {
                        "name": "search_prepared_surface",
                        "description": "Search catalog parts against a previously prepared surface_id (zero grid rebuild/upload). query.obstacles: parts already placed ([{part_id, rot, pos}]) that hits must keep clear of. query.within: [[min x, y, z], [max x, y, z]] in LDU that hits must stay inside, null for no limit. query.mirrorable: only parts with a mirror image. query.grid: {rot, origin, step} of a stud grid to keep parts square to, instead of turning them freely; needs no anchors. query.desc and query.exclude_desc: case-insensitive regular expressions on the part description, e.g. \"technic panel|slope.*curved\" and \"sticker|cardboard|cloth\".",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "surface_id": { "type": "string" },
                                "anchors": { "type": "array" },
                                "query": { "type": "object" }
                            },
                            "required": ["surface_id"]
                        }
                    },
                    {
                        "name": "release_surface",
                        "description": "Release a cached prepared surface_id.",
                        "inputSchema": {
                            "type": "object",
                            "properties": { "surface_id": { "type": "string" } },
                            "required": ["surface_id"]
                        }
                    },
                    {
                        "name": "search_surface",
                        "description": "One-shot 3D surface search from points + normals using the hot CPU/Metal backend.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "points": { "type": "array" },
                                "normals": { "type": "array" },
                                "anchors": { "type": "array" },
                                "query": { "type": "object" },
                                "cell": { "type": "number" },
                                "pad": { "type": "number" }
                            },
                            "required": ["points", "normals"]
                        }
                    },
                    {
                        "name": "search_outline",
                        "description": "Search catalog parts matching a 2D polygon outline via Fourier descriptors and unclipped rotated IoU.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "polygon": { "type": "array" },
                                "colors": { "type": "array" },
                                "top": { "type": "integer" },
                                "shortlist": { "type": "integer" },
                                "angle_step_deg": { "type": "number" }
                            },
                            "required": ["polygon"]
                        }
                    },
                    {
                        "name": "score_poses",
                        "description": "Score an arbitrary batch of placed parts ([{part_id, rot, pos}]) against a prepared surface_id without moving them. Returns per-pose rms, mean, max, near, covered, tilt, score, good, out.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "surface_id": { "type": "string" },
                                "poses": { "type": "array" },
                                "reach": { "type": "number" },
                                "cover": { "type": "number" },
                                "tol": { "type": "number" },
                                "off": { "type": "number" },
                                "out_penalty": { "type": "number" }
                            },
                            "required": ["surface_id", "poses"]
                        }
                    },
                    {
                        "name": "overlap_depths",
                        "description": "Fast batch overlap depth check for many candidate placements (candidates: [[{part_id, rot, pos}, ...], ...]) against fixed neighbor parts. Returns depths (LDU, 0 = clear) and missing_parts.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "candidates": { "type": "array" },
                                "fixed": { "type": "array" },
                                "tolerance_ldu": { "type": "number" }
                            },
                            "required": ["candidates"]
                        }
                    },
                    {
                        "name": "check_model",
                        "description": "Check a LEGO model: overlaps, joints (studs, pins, axles, bars, clips, tow balls, big ball joints, click/finger/tilt hinges, gears, chain links & sprockets, tyres on rims), connected groups (one group = holds together), turned_axles, and open connectors. Give either model_path (.ldr/.mpd) or parts ([{part_id, rot, pos}]).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "model_path": { "type": "string" },
                                "parts": { "type": "array" },
                                "tolerance_ldu": { "type": "number" }
                            }
                        }
                    },
                    {
                        "name": "free_connectors",
                        "description": "Find unmated connectors in a model whose outward insertion corridor is unobstructed by solid plastic. Give either model_path or parts, plus optional region, kinds, min_clearance_ldu, corridor_radius_ldu, tolerance_ldu.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "model_path": { "type": "string" },
                                "parts": { "type": "array" },
                                "region": { "type": "array" },
                                "kinds": { "type": "array", "items": { "type": "string" } },
                                "min_clearance_ldu": { "type": "number" },
                                "corridor_radius_ldu": { "type": "number" },
                                "tolerance_ldu": { "type": "number" }
                            }
                        }
                    },
                    {
                        "name": "check_sweep",
                        "description": "Sweep a moving sub-assembly (moving_indices) around (pivot, axis) across [angle_min_deg, angle_max_deg] and check collisions against stationary parts. Returns clear, safe_min_deg, safe_max_deg, worst_overlap_ldu, and hits.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "model_path": { "type": "string" },
                                "parts": { "type": "array" },
                                "moving_indices": { "type": "array", "items": { "type": "integer" } },
                                "pivot": { "type": "array", "items": { "type": "number" } },
                                "axis": { "type": "array", "items": { "type": "number" } },
                                "angle_min_deg": { "type": "number" },
                                "angle_max_deg": { "type": "number" },
                                "steps": { "type": "integer" },
                                "tolerance_ldu": { "type": "number" }
                            },
                            "required": ["moving_indices", "pivot", "axis", "angle_min_deg", "angle_max_deg"]
                        }
                    },
                    {
                        "name": "check_mobility",
                        "description": "Infinitesimal kinematic rigidity & DOF analysis of a LEGO model via exact rigid-cluster contraction + rank-revealing QR null space. Returns free_dofs (0 = fully rigid), rigid_bodies, movable_parts, and modes.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "model_path": { "type": "string" },
                                "parts": { "type": "array" },
                                "ground_indices": { "type": "array", "items": { "type": "integer" } },
                                "subset_indices": { "type": "array", "items": { "type": "integer" } },
                                "friction_pins_rigid": { "type": "boolean" },
                                "tolerance_ldu": { "type": "number" }
                            }
                        }
                    },
                    {
                        "name": "solve_two_pins",
                        "description": "Exact 2D rigid alignment of two local pins/holes onto two frame pins/holes in a plane orthogonal to plane_normal.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "local_a": { "type": "array" },
                                "local_b": { "type": "array" },
                                "frame_a": { "type": "array" },
                                "frame_b": { "type": "array" },
                                "plane_normal": { "type": "array" },
                                "base_rot": { "type": "array" },
                                "allow_swap": { "type": "boolean" },
                                "max_mismatch_ldu": { "type": "number" }
                            },
                            "required": ["local_a", "local_b", "frame_a", "frame_b", "plane_normal"]
                        }
                    },
                    {
                        "name": "solve_pin_and_link",
                        "description": "Exact 2D pin-and-link solver for tilted Technic mounts: pins local_pivot to frame_pivot and connects local_attach to candidate frame_anchors via standard Technic beams & L-beams, ranked by target angle, mismatch, and triangulation stiffness.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "local_pivot": { "type": "array" },
                                "local_attach": { "type": "array" },
                                "frame_pivot": { "type": "array" },
                                "frame_anchors": { "type": "array" },
                                "plane_normal": { "type": "array" },
                                "base_rot": { "type": "array" },
                                "target_angle_deg": { "type": "number" },
                                "angle_range_deg": { "type": "array" },
                                "link_lengths_ldu": { "type": "array" },
                                "max_mismatch_ldu": { "type": "number" },
                                "top": { "type": "integer" }
                            },
                            "required": ["local_pivot", "local_attach", "frame_pivot", "frame_anchors", "plane_normal"]
                        }
                    },
                    {
                        "name": "solve_ball_mount",
                        "description": "Solve 3-ball rigid tripod and 2-ball (+ 1-DOF roll sweep) tow-ball panel mounts enforcing the 38-degree sideways socket-plate cone limit and exact solid obstacle clearance.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "target_rot": { "type": "array" },
                                "target_pos": { "type": "array" },
                                "panel_anchors": { "type": "array" },
                                "frame_sockets": { "type": "array" },
                                "panel_parts": { "type": "array" },
                                "obstacles": { "type": "array" },
                                "mode": { "type": "string" },
                                "max_side_angle_deg": { "type": "number" },
                                "max_pair_error_ldu": { "type": "number" },
                                "roll_step_deg": { "type": "number" },
                                "tolerance_ldu": { "type": "number" },
                                "max_overlap_ldu": { "type": "number" },
                                "top": { "type": "integer" }
                            },
                            "required": ["target_rot", "target_pos", "panel_anchors", "frame_sockets"]
                        }
                    },
                    {
                        "name": "mirror_parts",
                        "description": "The placed parts ([{part_id, rot, pos}]) on the other side of x = 0, with the mirrored sister part where there is one; null for parts without a mirror image.",
                        "inputSchema": {
                            "type": "object",
                            "properties": { "parts": { "type": "array" } },
                            "required": ["parts"]
                        }
                    }
                ]) {
                    Value::Array(v) => v,
                    _ => unreachable!(),
                };
                #[cfg(feature = "laminate")]
                tools.push(json!({
                    "name": "optimize_assembly",
                    "description": "Jointly optimize 6-DOF poses of multiple coupled LEGO parts against target fairing surfaces, connector sockets, creases, clearance constraints, fixed solid obstacles (SDF repulsion), and smooth surface coverage (config.cover_weight) using Laminate @grad reverse-mode AD.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "surfaces": { "type": "array" },
                            "parts": { "type": "array" },
                            "sockets": { "type": "array" },
                            "creases": { "type": "array" },
                            "clearances": { "type": "array" },
                            "obstacles": { "type": "array" },
                            "config": {
                                "type": "object",
                                "properties": {
                                    "outer_iters": { "type": "integer" },
                                    "inner_steps": { "type": "integer" },
                                    "lr_rot": { "type": "number" },
                                    "lr_trans": { "type": "number" },
                                    "huber_delta": { "type": "number" },
                                    "out_margin": { "type": "number" },
                                    "out_weight": { "type": "number" },
                                    "norm_weight": { "type": "number" },
                                    "reg_weight": { "type": "number" },
                                    "capture_off": { "type": "number" },
                                    "capture_h": { "type": "number" },
                                    "eval_tol": { "type": "number" },
                                    "eval_off": { "type": "number" },
                                    "eval_out_penalty": { "type": "number" },
                                    "auto_clearance": { "type": "boolean" },
                                    "auto_clearance_weight": { "type": "number" },
                                    "obstacle_margin": { "type": "number" },
                                    "obstacle_weight": { "type": "number" },
                                    "obstacle_tolerance_ldu": { "type": "number" },
                                    "cover_weight": { "type": "number" },
                                    "cover_sigma": { "type": "number" }
                                }
                            }
                        },
                        "required": ["surfaces", "parts"]
                    }
                }));
                json!({ "tools": tools })
            }
            "tools/call" => {
                let name = req
                    .pointer("/params/name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let args = req
                    .pointer("/params/arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let call_res = catch_unwind(AssertUnwindSafe(|| {
                    dispatch_mcp_tool(&atlas, backend.as_ref(), &mut state, &name, args)
                }));
                match call_res {
                    Ok(Ok(text)) => json!({ "content": [{ "type": "text", "text": text }] }),
                    Ok(Err(e)) => {
                        json!({ "isError": true, "content": [{ "type": "text", "text": e.to_string() }] })
                    }
                    Err(_) => {
                        json!({ "isError": true, "content": [{ "type": "text", "text": "internal panic while running tool" }] })
                    }
                }
            }
            _ => json!({ "error": { "code": -32601, "message": format!("unknown method {method}") } }),
        };

        if let Some(id_val) = id {
            let envelope = if resp.get("error").is_some() {
                json!({ "jsonrpc": "2.0", "id": id_val, "error": resp["error"] })
            } else {
                json!({ "jsonrpc": "2.0", "id": id_val, "result": resp })
            };
            writeln!(stdout, "{}", serde_json::to_string(&envelope)?)?;
            stdout.flush()?;
        }
    }
    Ok(())
}

fn dispatch_mcp_tool(
    atlas: &Atlas,
    backend: &dyn ComputeBackend,
    state: &mut McpState,
    name: &str,
    args: Value,
) -> Result<String> {
    match name {
        "atlas_info" => Ok(serde_json::to_string_pretty(&json!({
            "backend": backend.name(),
            "part_count": atlas.parts().len(),
            "has_colors": atlas.has_colors(),
            "connectors": atlas.connectors().len(),
            "prepared_surfaces": state.surfaces.len(),
        }))?),
        "prepare_surface" => {
            if state.surfaces.len() >= MAX_PREPARED_SURFACES {
                bail!("too many prepared surfaces (max {MAX_PREPARED_SURFACES}); call release_surface first");
            }
            let cell = args.get("cell").and_then(|v| v.as_f64()).unwrap_or(4.0) as f32;
            let pad = args.get("pad").and_then(|v| v.as_f64()).unwrap_or(48.0) as f32;
            let pts: Vec<[f32; 3]> = serde_json::from_value(
                args.get("points").cloned().context("missing points")?,
            )?;
            let nrms: Vec<[f32; 3]> = serde_json::from_value(
                args.get("normals").cloned().context("missing normals")?,
            )?;
            if pts.is_empty() || pts.len() > MAX_MCP_SURFACE_POINTS {
                bail!("surface point count {} out of bounds (1..={MAX_MCP_SURFACE_POINTS})", pts.len());
            }
            let prep = backend.prepare_surface(&pts, &nrms, cell, pad)?;
            let build_ms = prep.grid().build_ms;
            let sites = prep.grid().sites.len();
            let dims = prep.grid().dims;
            let sid = format!("surf_{}", state.next_id);
            state.next_id += 1;
            state.surfaces.insert(sid.clone(), prep);
            Ok(serde_json::to_string(&json!({
                "surface_id": sid,
                "surface_build_ms": build_ms,
                "dims": dims,
                "compact_sites": sites
            }))?)
        }
        "search_prepared_surface" => {
            let sid = args
                .get("surface_id")
                .and_then(|v| v.as_str())
                .context("missing surface_id")?;
            let prep = state
                .surfaces
                .get(sid)
                .with_context(|| format!("unknown surface_id `{sid}`"))?;
            let mut query: SurfaceQuery = match args.get("query") {
                Some(q) => serde_json::from_value(q.clone())?,
                None => SurfaceQuery::default(),
            };
            if query.anchors.is_empty() {
                if let Some(ancs) = args.get("anchors") {
                    let specs: Vec<AnchorSpec> = serde_json::from_value(ancs.clone())?;
                    for a in specs {
                        match a {
                            AnchorSpec::Full(anc) => query.anchors.push(anc),
                            AnchorSpec::PosNormal { pos, normal } => {
                                query.anchors.push(Anchor::from_normal(pos, normal)?);
                            }
                        }
                    }
                }
            }
            let rep = backend.search_surface(atlas, prep.as_ref(), &query)?;
            Ok(serde_json::to_string(&json!({ "report": rep }))?)
        }
        "release_surface" => {
            let sid = args
                .get("surface_id")
                .and_then(|v| v.as_str())
                .context("missing surface_id")?;
            let removed = state.surfaces.remove(sid).is_some();
            Ok(serde_json::to_string(&json!({ "released": removed }))?)
        }
        "search_surface" => {
            let cell = args.get("cell").and_then(|v| v.as_f64()).unwrap_or(4.0) as f32;
            let pad = args.get("pad").and_then(|v| v.as_f64()).unwrap_or(48.0) as f32;
            let input: SurfaceInput = serde_json::from_value(args)?;
            let (pts, nrms, query) = input.into_parts()?;
            if pts.is_empty() || pts.len() > MAX_MCP_SURFACE_POINTS {
                bail!("surface point count {} out of bounds (1..={MAX_MCP_SURFACE_POINTS})", pts.len());
            }
            let prep = backend.prepare_surface(&pts, &nrms, cell, pad)?;
            let rep = backend.search_surface(atlas, prep.as_ref(), &query)?;
            Ok(serde_json::to_string(&json!({
                "surface_build_ms": prep.grid().build_ms,
                "report": rep
            }))?)
        }
        "search_outline" => {
            let q: OutlineQuery = serde_json::from_value(args)?;
            let rep = search_outline(atlas, &q);
            Ok(serde_json::to_string(&rep)?)
        }
        "score_poses" => {
            let sid = args
                .get("surface_id")
                .and_then(|v| v.as_str())
                .context("missing surface_id")?;
            let prep = state
                .surfaces
                .get(sid)
                .with_context(|| format!("unknown surface_id `{sid}`"))?;
            let q: PoseQuery = serde_json::from_value(args)?;
            let rep = score_poses_cached(atlas, prep.grid(), &q, &state.skin_cache)?;
            Ok(serde_json::to_string(&rep)?)
        }
        "overlap_depths" => {
            let tol = args
                .get("tolerance_ldu")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.35) as f32;
            let candidates: Vec<Vec<PlacedPart>> = serde_json::from_value(
                args.get("candidates").cloned().context("missing candidates")?,
            )?;
            let fixed: Vec<PlacedPart> = match args.get("fixed") {
                Some(f) => serde_json::from_value(f.clone())?,
                None => Vec::new(),
            };
            let rep = overlap_depths(atlas, &candidates, &fixed, tol);
            Ok(serde_json::to_string(&rep)?)
        }
        "check_model" => {
            let tol = args
                .get("tolerance_ldu")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.35) as f32;
            let placed = mcp_load_model_or_parts(&args)?;
            let rep = check_model(atlas, &placed, tol);
            Ok(serde_json::to_string(&rep)?)
        }
        "free_connectors" => {
            let placed = mcp_load_model_or_parts(&args)?;
            let query: FreeConnectorsQuery = serde_json::from_value(args)?;
            let rep = free_connectors(atlas, &placed, &query)?;
            Ok(serde_json::to_string(&rep)?)
        }
        "check_sweep" => {
            let placed = mcp_load_model_or_parts(&args)?;
            let query: SweepQuery = serde_json::from_value(args)?;
            let rep = check_sweep(atlas, &placed, &query)?;
            Ok(serde_json::to_string(&rep)?)
        }
        "check_mobility" => {
            let placed = mcp_load_model_or_parts(&args)?;
            let query: MobilityQuery = serde_json::from_value(args)?;
            let rep = check_mobility(atlas, &placed, &query)?;
            Ok(serde_json::to_string(&rep)?)
        }
        "solve_two_pins" => {
            let query: TwoPinsQuery = serde_json::from_value(args)?;
            Ok(serde_json::to_string(&solve_two_pins(&query)?)?)
        }
        "solve_pin_and_link" => {
            let query: PinAndLinkQuery = serde_json::from_value(args)?;
            Ok(serde_json::to_string(&solve_pin_and_link(&query)?)?)
        }
        "solve_ball_mount" => {
            let query: BallMountQuery = serde_json::from_value(args)?;
            Ok(serde_json::to_string(&solve_ball_mount(atlas, &query)?)?)
        }
        "mirror_parts" => {
            let parts: Vec<PlacedPart> =
                serde_json::from_value(args.get("parts").cloned().context("missing parts")?)?;
            Ok(serde_json::to_string(&mirror_parts(atlas, &parts)?)?)
        }
        #[cfg(feature = "laminate")]
        "optimize_assembly" => {
            let prob: AssemblyOptProblem = serde_json::from_value(args)?;
            let rep = optimize_assembly(atlas, &prob)?;
            Ok(serde_json::to_string(&rep)?)
        }
        _ => bail!("unknown tool {name}"),
    }
}

fn mcp_load_model_or_parts(args: &Value) -> Result<Vec<PlacedPart>> {
    match args.get("parts") {
        Some(parts) => Ok(serde_json::from_value(parts.clone())?),
        None => {
            let path = args.get("model_path").and_then(|v| v.as_str());
            load_model(&PathBuf::from(path.context("missing model_path or parts")?))
        }
    }
}
