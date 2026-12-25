//! Differentiable multi-part LEGO assembly pose optimizer powered by Laminate `@grad` AD.
//!
//! Jointly optimizes 6-DOF poses of `K` LEGO parts simultaneously against:
//! - One or more aerodynamic target surfaces (Charbonnier height + asymmetric fairing protrusion barrier + normal alignment)
//! - Inter-part LEGO connector mating constraints (stud/antistud, pin/pinhole, axle/axlehole, or seam joints)
//! - Target crease / mounting-point pulls
//! - Soft inter-part clearance barriers (optional auto-generated from atlas collision boxes)
//!
//! All derivatives are computed by the compiler-synthesized Laminate reverse-mode kernel
//! `lam_tenon__assemblyEnergy__vjp` (verified against central finite differences to ~1e-11).

use crate::ffi::{
    AssemblyVjpScratch, LamClearancePair, LamCoverObs, LamCreasePull, LamObstaclePush,
    LamOptWeights, LamPose6, LamSampleObs, LamSocketPair, call_assembly_energy,
    call_assembly_energy_vjp,
};
use anyhow::{Result, bail};
use tenon_atlas::Atlas;
use tenon_core::overlap::{DEFAULT_TOLERANCE_LDU, PlacedSolid, SolidContact};
use tenon_core::{SurfaceGrid, row_major_to_mat3};
use tenon_cpu::score_points_full;
use tenon_ldraw::PlacedPart;
use glam::{DMat3, DVec3, Mat3, Vec3};
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// One target aerodynamic surface (points + unit outward normals).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TargetSurfaceSpec {
    pub points: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    #[serde(default = "default_cell")]
    pub cell: f32,
    #[serde(default = "default_pad")]
    pub pad: f32,
}

fn default_cell() -> f32 {
    4.0
}
fn default_pad() -> f32 {
    24.0
}

/// One LEGO part participating in joint multi-part pose optimization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssemblyPartSpec {
    pub part_id: String,
    /// Index into `problem.surfaces` (default 0).
    #[serde(default)]
    pub surface_index: usize,
    /// Initial 3x3 row-major rotation matrix (LDraw convention).
    pub rotation: [[f32; 3]; 3],
    /// Initial translation in LDU.
    pub translation: [f32; 3],
    /// If true, freeze this part's pose while optimizing neighbors against it.
    #[serde(default)]
    pub locked: bool,
    /// Relative weight on this part's surface-fit observations.
    #[serde(default = "default_one_f64")]
    pub surface_weight: f64,
}

fn default_one_f64() -> f64 {
    1.0
}

/// Connector / seam mating constraint between two parts in the assembly.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SocketConstraintSpec {
    pub part_a: usize,
    pub pos_a: [f32; 3],
    pub axis_a: [f32; 3],
    pub part_b: usize,
    pub pos_b: [f32; 3],
    pub axis_b: [f32; 3],
    #[serde(default = "default_pos_weight")]
    pub pos_weight: f64,
    #[serde(default = "default_axis_weight")]
    pub axis_weight: f64,
}

fn default_pos_weight() -> f64 {
    4.0
}
fn default_axis_weight() -> f64 {
    120.0
}

/// Target crease / anchor point pulling a local point on one part toward a world point.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreaseConstraintSpec {
    pub part_index: usize,
    pub local_pos: [f32; 3],
    pub target_pos: [f32; 3],
    #[serde(default = "default_crease_weight")]
    pub weight: f64,
}

fn default_crease_weight() -> f64 {
    1.5
}

/// Soft clearance repulsion pair keeping two local probe points at least `min_dist` LDU apart.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClearanceConstraintSpec {
    pub part_a: usize,
    pub pos_a: [f32; 3],
    pub part_b: usize,
    pub pos_b: [f32; 3],
    pub min_dist: f64,
    #[serde(default = "default_clear_weight")]
    pub weight: f64,
}

fn default_clear_weight() -> f64 {
    3.0
}

/// Optimizer hyperparameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AssemblyOptConfig {
    /// Outer nearest-surface re-association rounds (default 8).
    pub outer_iters: usize,
    /// Gradient steps per outer round using `assemblyEnergy.vjp` (default 30).
    pub inner_steps: usize,
    /// Adam step size for axis-angle rotation coordinates in radians (default 0.025).
    pub lr_rot: f64,
    /// Adam step size for translation coordinates in LDU (default 1.0).
    pub lr_trans: f64,
    /// Charbonnier / pseudo-Huber transition scale in LDU (default 3.0).
    pub huber_delta: f64,
    /// Fairing protrusion margin in LDU before one-sided penalty activates (default 2.0).
    pub out_margin: f64,
    /// Fairing protrusion penalty weight (default 2.5).
    pub out_weight: f64,
    /// Surface normal alignment weight (default 35.0).
    pub norm_weight: f64,
    /// Gentle quadratic regularization toward initial pose (default 0.002).
    pub reg_weight: f64,
    /// Lateral capture radius (LDU) for nearest-surface association (default 18.0).
    pub capture_off: f32,
    /// Normal height capture radius (LDU) for nearest-surface association (default 30.0).
    pub capture_h: f32,
    /// Surface tolerance used for Tenon before/after evaluation (default 5.0).
    pub eval_tol: f32,
    /// Surface lateral offset used for Tenon before/after evaluation (default 7.0).
    pub eval_off: f32,
    /// Protrusion penalty used for Tenon before/after evaluation (default 0.8).
    pub eval_out_penalty: f32,
    /// Automatically add soft box-center clearance barriers between distinct parts (default false).
    pub auto_clearance: bool,
    /// Clearance weight when `auto_clearance` is enabled (default 2.0).
    pub auto_clearance_weight: f64,
    /// Fixed-obstacle SDF repulsion safety margin in LDU outside shrunk obstacle boxes (default 0.5).
    pub obstacle_margin: f64,
    /// Fixed-obstacle SDF repulsion weight (default 12.0; active whenever `problem.obstacles` is non-empty).
    pub obstacle_weight: f64,
    /// Solid-box shrink tolerance for fixed obstacles (default 0.35 LDU).
    pub obstacle_tolerance_ldu: f32,
    /// Smooth Gaussian surface-coverage pull weight (default 0.0 = off; e.g. 200.0 pulls panels to maximize coverage).
    pub cover_weight: f64,
    /// Bandwidth sigma (LDU) for smooth Gaussian coverage `1 - exp(-d^2 / sigma^2)` (default 8.0).
    pub cover_sigma: f64,
}

impl Default for AssemblyOptConfig {
    fn default() -> Self {
        Self {
            outer_iters: 8,
            inner_steps: 30,
            lr_rot: 0.025,
            lr_trans: 1.0,
            huber_delta: 3.0,
            out_margin: 2.0,
            out_weight: 2.5,
            norm_weight: 35.0,
            reg_weight: 0.002,
            capture_off: 18.0,
            capture_h: 30.0,
            eval_tol: 5.0,
            eval_off: 7.0,
            eval_out_penalty: 0.8,
            auto_clearance: false,
            auto_clearance_weight: 2.0,
            obstacle_margin: 0.5,
            obstacle_weight: 12.0,
            obstacle_tolerance_ldu: DEFAULT_TOLERANCE_LDU,
            cover_weight: 0.0,
            cover_sigma: 8.0,
        }
    }
}

/// Complete JSON-serializable multi-part optimization request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssemblyOptProblem {
    pub surfaces: Vec<TargetSurfaceSpec>,
    pub parts: Vec<AssemblyPartSpec>,
    #[serde(default)]
    pub sockets: Vec<SocketConstraintSpec>,
    #[serde(default)]
    pub creases: Vec<CreaseConstraintSpec>,
    #[serde(default)]
    pub clearances: Vec<ClearanceConstraintSpec>,
    /// Optional stationary world obstacles whose solid volumes moving parts are repelled out of.
    #[serde(default)]
    pub obstacles: Vec<PlacedPart>,
    #[serde(default)]
    pub config: AssemblyOptConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizedPartResult {
    pub part_id: String,
    pub desc: String,
    pub rotation: [[f32; 3]; 3],
    pub translation: [f32; 3],
    pub before_score: f32,
    pub before_good: f32,
    pub before_out: f32,
    pub after_score: f32,
    pub after_good: f32,
    pub after_out: f32,
    pub delta_translation_ldu: f32,
    pub delta_rotation_deg: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SocketGapSummary {
    pub part_a: usize,
    pub part_b: usize,
    pub before_gap_ldu: f32,
    pub after_gap_ldu: f32,
    pub before_axis_deg: f32,
    pub after_axis_deg: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssemblyOptReport {
    pub backend: String,
    pub parts: Vec<OptimizedPartResult>,
    pub sockets: Vec<SocketGapSummary>,
    pub initial_energy: f64,
    pub final_energy: f64,
    /// Deepest overlap against `problem.obstacles` before and after optimization (LDU).
    #[serde(default)]
    pub before_max_obstacle_overlap_ldu: f32,
    #[serde(default)]
    pub after_max_obstacle_overlap_ldu: f32,
    /// Mean smooth target surface coverage `[0, 1]` across surfaces before and after optimization.
    #[serde(default)]
    pub before_covered: f32,
    #[serde(default)]
    pub after_covered: f32,
    pub outer_iters: usize,
    pub energy_evals: usize,
    pub vjp_evals: usize,
    pub elapsed_ms: f64,
}

/// Convert a 3x3 rotation matrix to exact axis-angle vector `(rx, ry, rz)` in radians.
pub fn mat3_to_axis_angle(m: DMat3) -> DVec3 {
    let trace = m.x_axis.x + m.y_axis.y + m.z_axis.z;
    let cos_th = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
    let theta = cos_th.acos();
    let v = DVec3::new(
        m.y_axis.z - m.z_axis.y,
        m.z_axis.x - m.x_axis.z,
        m.x_axis.y - m.y_axis.x,
    );
    if theta < 1e-6 {
        return v * 0.5;
    }
    let sin_th = theta.sin();
    if sin_th.abs() > 1e-5 {
        return v * (theta / (2.0 * sin_th));
    }
    // Near pi: extract unit rotation axis from diagonal of (R + I) / 2
    let ax = ((m.x_axis.x + 1.0) * 0.5).max(0.0).sqrt();
    let ay = ((m.y_axis.y + 1.0) * 0.5).max(0.0).sqrt();
    let az = ((m.z_axis.z + 1.0) * 0.5).max(0.0).sqrt();
    let axis = if ax >= ay && ax >= az {
        let sx = ax.max(1e-12);
        DVec3::new(
            sx,
            (m.y_axis.x + m.x_axis.y) / (4.0 * sx),
            (m.z_axis.x + m.x_axis.z) / (4.0 * sx),
        )
    } else if ay >= az {
        let sy = ay.max(1e-12);
        DVec3::new(
            (m.y_axis.x + m.x_axis.y) / (4.0 * sy),
            sy,
            (m.z_axis.y + m.y_axis.z) / (4.0 * sy),
        )
    } else {
        let sz = az.max(1e-12);
        DVec3::new(
            (m.z_axis.x + m.x_axis.z) / (4.0 * sz),
            (m.z_axis.y + m.y_axis.z) / (4.0 * sz),
            sz,
        )
    };
    let len = axis.length();
    if len > 1e-12 {
        axis * (theta / len)
    } else {
        DVec3::ZERO
    }
}

/// Convert axis-angle vector `(rx, ry, rz)` into a 3x3 rotation matrix (exact match to `tenon.lam`).
pub fn axis_angle_to_mat3(w: DVec3) -> DMat3 {
    let th2 = w.length_squared();
    let (a, b) = if th2 < 1e-4 {
        (
            1.0 - th2 / 6.0 + (th2 * th2) / 120.0,
            0.5 - th2 / 24.0 + (th2 * th2) / 720.0,
        )
    } else {
        let th = th2.sqrt();
        (th.sin() / th, (1.0 - th.cos()) / th2)
    };
    let (x, y, z) = (w.x, w.y, w.z);
    let r0 = DVec3::new(1.0 - b * (y * y + z * z), b * x * y - a * z, b * x * z + a * y);
    let r1 = DVec3::new(b * x * y + a * z, 1.0 - b * (x * x + z * z), b * y * z - a * x);
    let r2 = DVec3::new(b * x * z - a * y, b * y * z + a * x, 1.0 - b * (x * x + y * y));
    // DMat3::from_cols takes column vectors, while r0/r1/r2 are rows:
    DMat3::from_cols(
        DVec3::new(r0.x, r1.x, r2.x),
        DVec3::new(r0.y, r1.y, r2.y),
        DVec3::new(r0.z, r1.z, r2.z),
    )
}

fn row_major_to_dmat3(r: [[f32; 3]; 3]) -> DMat3 {
    DMat3::from_cols(
        DVec3::new(r[0][0] as f64, r[1][0] as f64, r[2][0] as f64),
        DVec3::new(r[0][1] as f64, r[1][1] as f64, r[2][1] as f64),
        DVec3::new(r[0][2] as f64, r[1][2] as f64, r[2][2] as f64),
    )
}

fn dmat3_to_row_major_f32(m: DMat3) -> [[f32; 3]; 3] {
    [
        [m.x_axis.x as f32, m.y_axis.x as f32, m.z_axis.x as f32],
        [m.x_axis.y as f32, m.y_axis.y as f32, m.z_axis.y as f32],
        [m.x_axis.z as f32, m.y_axis.z as f32, m.z_axis.z as f32],
    ]
}

fn dmat3_to_mat3(m: DMat3) -> Mat3 {
    Mat3::from_cols(
        m.x_axis.as_vec3(),
        m.y_axis.as_vec3(),
        m.z_axis.as_vec3(),
    )
}

fn pose6_to_rt(p: LamPose6) -> (DMat3, DVec3) {
    (
        axis_angle_to_mat3(DVec3::new(p.rx, p.ry, p.rz)),
        DVec3::new(p.tx, p.ty, p.tz),
    )
}

/// Optimize a multi-part LEGO assembly using pre-built `SurfaceGrid`s (no fixed obstacles).
pub fn optimize_assembly_with_grids(
    atlas: &Atlas,
    grids: &[SurfaceGrid],
    parts: &[AssemblyPartSpec],
    sockets: &[SocketConstraintSpec],
    creases: &[CreaseConstraintSpec],
    clearances: &[ClearanceConstraintSpec],
    cfg: &AssemblyOptConfig,
) -> Result<AssemblyOptReport> {
    optimize_assembly_with_grids_and_obstacles(
        atlas, grids, parts, sockets, creases, clearances, &[], cfg,
    )
}

/// Optimize a multi-part LEGO assembly using pre-built `SurfaceGrid`s and optional fixed world obstacles.
#[allow(clippy::too_many_arguments)]
pub fn optimize_assembly_with_grids_and_obstacles(
    atlas: &Atlas,
    grids: &[SurfaceGrid],
    parts: &[AssemblyPartSpec],
    sockets: &[SocketConstraintSpec],
    creases: &[CreaseConstraintSpec],
    clearances: &[ClearanceConstraintSpec],
    obstacles: &[PlacedPart],
    cfg: &AssemblyOptConfig,
) -> Result<AssemblyOptReport> {
    let t0 = Instant::now();
    if parts.is_empty() {
        bail!("assembly optimization requires at least one part");
    }
    if grids.is_empty() {
        bail!("assembly optimization requires at least one target surface");
    }
    if !cfg.huber_delta.is_finite() || cfg.huber_delta <= 0.0 {
        bail!("config.huber_delta must be finite and > 0");
    }
    if !cfg.cover_sigma.is_finite() || cfg.cover_sigma <= 0.0 {
        bail!("config.cover_sigma must be finite and > 0");
    }
    if !(cfg.out_margin.is_finite()
        && cfg.out_weight.is_finite()
        && cfg.out_weight >= 0.0
        && cfg.norm_weight.is_finite()
        && cfg.norm_weight >= 0.0
        && cfg.reg_weight.is_finite()
        && cfg.reg_weight >= 0.0
        && cfg.obstacle_margin.is_finite()
        && cfg.obstacle_weight.is_finite()
        && cfg.obstacle_weight >= 0.0
        && cfg.auto_clearance_weight.is_finite()
        && cfg.auto_clearance_weight >= 0.0
        && cfg.cover_weight.is_finite()
        && cfg.cover_weight >= 0.0
        && cfg.lr_rot.is_finite()
        && cfg.lr_rot >= 0.0
        && cfg.lr_trans.is_finite()
        && cfg.lr_trans >= 0.0)
    {
        bail!("config contains non-finite or negative hyperparameters");
    }

    let k = parts.len();
    let mut part_indices = Vec::with_capacity(k);
    let mut centers = Vec::with_capacity(k);
    let mut initial_rt = Vec::with_capacity(k);
    let mut poses = Vec::with_capacity(k);

    for (idx, spec) in parts.iter().enumerate() {
        if spec.surface_index >= grids.len() {
            bail!(
                "part[{idx}] (`{}`) references surface_index {}, but only {} surfaces provided",
                spec.part_id,
                spec.surface_index,
                grids.len()
            );
        }
        let Some(p_idx) = atlas.part_index(&spec.part_id) else {
            bail!("part `{}` not found in atlas", spec.part_id);
        };
        let rec = &atlas.parts()[p_idx];
        let c_local = DVec3::new(
            0.5 * (rec.bbox_min[0] + rec.bbox_max[0]) as f64,
            0.5 * (rec.bbox_min[1] + rec.bbox_max[1]) as f64,
            0.5 * (rec.bbox_min[2] + rec.bbox_max[2]) as f64,
        );
        let r_init = row_major_to_dmat3(spec.rotation);
        if !(r_init.x_axis.is_finite() && r_init.y_axis.is_finite() && r_init.z_axis.is_finite()) {
            bail!("part[{idx}] (`{}`) has non-finite rotation", spec.part_id);
        }
        if r_init.determinant() <= 0.5 {
            bail!(
                "part[{idx}] (`{}`) rotation must be a proper rotation (det > 0; mirror parts via mirror_parts first)",
                spec.part_id
            );
        }
        let t_init = DVec3::new(
            spec.translation[0] as f64,
            spec.translation[1] as f64,
            spec.translation[2] as f64,
        );
        if !t_init.is_finite() {
            bail!("part[{idx}] (`{}`) has non-finite translation", spec.part_id);
        }
        // Center local coordinates around bbox center to decouple rotation and translation!
        let t_centered = t_init + r_init * c_local;
        let w = mat3_to_axis_angle(r_init);

        part_indices.push(p_idx);
        centers.push(c_local);
        initial_rt.push((r_init, t_init));
        poses.push(LamPose6 {
            rx: w.x,
            ry: w.y,
            rz: w.z,
            tx: t_centered.x,
            ty: t_centered.y,
            tz: t_centered.z,
        });
    }
    let init_poses = poses.clone();

    // Validate and convert socket constraints (shifted into centered local frame)
    let mut lam_sockets = Vec::with_capacity(sockets.len());
    for (i, s) in sockets.iter().enumerate() {
        if s.part_a >= k || s.part_b >= k {
            bail!("socket[{i}] references out-of-range part index");
        }
        let pa = DVec3::new(s.pos_a[0] as f64, s.pos_a[1] as f64, s.pos_a[2] as f64)
            - centers[s.part_a];
        let pb = DVec3::new(s.pos_b[0] as f64, s.pos_b[1] as f64, s.pos_b[2] as f64)
            - centers[s.part_b];
        let na = DVec3::new(s.axis_a[0] as f64, s.axis_a[1] as f64, s.axis_a[2] as f64)
            .normalize_or_zero();
        let nb = DVec3::new(s.axis_b[0] as f64, s.axis_b[1] as f64, s.axis_b[2] as f64)
            .normalize_or_zero();
        lam_sockets.push(LamSocketPair {
            part_a: s.part_a as i32,
            ax: pa.x,
            ay: pa.y,
            az: pa.z,
            anx: na.x,
            any: na.y,
            anz: na.z,
            part_b: s.part_b as i32,
            bx: pb.x,
            by: pb.y,
            bz: pb.z,
            bnx: nb.x,
            bny: nb.y,
            bnz: nb.z,
            pos_weight: s.pos_weight,
            axis_weight: s.axis_weight,
        });
    }

    let mut lam_creases = Vec::with_capacity(creases.len());
    for (i, c) in creases.iter().enumerate() {
        if c.part_index >= k {
            bail!("crease[{i}] references out-of-range part index {}", c.part_index);
        }
        let lp = DVec3::new(c.local_pos[0] as f64, c.local_pos[1] as f64, c.local_pos[2] as f64)
            - centers[c.part_index];
        lam_creases.push(LamCreasePull {
            part_idx: c.part_index as i32,
            lx: lp.x,
            ly: lp.y,
            lz: lp.z,
            tx: c.target_pos[0] as f64,
            ty: c.target_pos[1] as f64,
            tz: c.target_pos[2] as f64,
            weight: c.weight,
        });
    }

    let mut lam_clearances = Vec::with_capacity(clearances.len());
    for (i, cl) in clearances.iter().enumerate() {
        if cl.part_a >= k || cl.part_b >= k {
            bail!("clearance[{i}] references out-of-range part index");
        }
        let pa = DVec3::new(cl.pos_a[0] as f64, cl.pos_a[1] as f64, cl.pos_a[2] as f64)
            - centers[cl.part_a];
        let pb = DVec3::new(cl.pos_b[0] as f64, cl.pos_b[1] as f64, cl.pos_b[2] as f64)
            - centers[cl.part_b];
        lam_clearances.push(LamClearancePair {
            part_a: cl.part_a as i32,
            ax: pa.x,
            ay: pa.y,
            az: pa.z,
            part_b: cl.part_b as i32,
            bx: pb.x,
            by: pb.y,
            bz: pb.z,
            min_dist: cl.min_dist,
            weight: cl.weight,
        });
    }

    let weights = LamOptWeights {
        huber_delta: cfg.huber_delta,
        out_margin: cfg.out_margin,
        out_weight: cfg.out_weight,
        norm_weight: cfg.norm_weight,
        reg_weight: cfg.reg_weight,
    };

    // Prebuild stationary obstacle solids once
    let obstacle_solids: Vec<PlacedSolid> = obstacles
        .iter()
        .filter_map(|o| {
            let boxes = atlas.part_boxes(atlas.part_index(&o.part_id)?);
            PlacedSolid::new(
                boxes,
                row_major_to_mat3(o.rot),
                Vec3::from_array(o.pos),
                cfg.obstacle_tolerance_ldu,
            )
        })
        .collect();

    let use_auto_clearance = cfg.auto_clearance && k > 1 && cfg.auto_clearance_weight > 0.0;
    let use_fixed_obstacles = !obstacle_solids.is_empty() && cfg.obstacle_weight > 0.0;

    // Helper: gather nearest surface sites from SurfaceGrid (stratified to 256 pts/part for speed)
    let build_samples = |cur_poses: &[LamPose6], outer_iter: usize| -> Vec<LamSampleObs> {
        let tighten = if outer_iter + 2 >= cfg.outer_iters {
            0.75f32
        } else {
            1.0f32
        };
        let m2_gate = (cfg.capture_off * tighten).powi(2);
        let h_gate = cfg.capture_h * tighten;
        let mut obs = Vec::with_capacity(k * 256);

        for (i, &p_idx) in part_indices.iter().enumerate() {
            let sw = parts[i].surface_weight;
            if sw <= 0.0 {
                continue;
            }
            let grid = &grids[parts[i].surface_index];
            let fine = atlas.part_fine(p_idx);
            let step = (fine.len() / 256).max(1);
            let n_sub = fine.len().div_ceil(step).max(1);
            let (r_mat, t_centered) = pose6_to_rt(cur_poses[i]);
            let r_f32 = dmat3_to_mat3(r_mat);
            let t_f32 = t_centered.as_vec3();
            let c_f32 = centers[i].as_vec3();

            // Normalize per-part sample weight by point count so multi-part weights are scale-invariant
            let w_per_pt = sw * (256.0 / (n_sub as f64));
            let mut kept_for_part = 0usize;
            for sp in fine.iter().step_by(step) {
                let lp = Vec3::from_array(sp.pos) - c_f32;
                let ln = sp.normal();
                let q = r_f32 * lp + t_f32;
                let (h, m2, n_s) = grid.sd(q);
                if m2 > m2_gate || h.abs() > h_gate {
                    continue;
                }
                let qn = r_f32 * ln;
                if qn.dot(n_s).abs() < 0.45 {
                    continue;
                }
                let s_pos = q - n_s * h;
                obs.push(LamSampleObs {
                    part_idx: i as i32,
                    lx: lp.x as f64,
                    ly: lp.y as f64,
                    lz: lp.z as f64,
                    lnx: ln.x as f64,
                    lny: ln.y as f64,
                    lnz: ln.z as f64,
                    sx: s_pos.x as f64,
                    sy: s_pos.y as f64,
                    sz: s_pos.z as f64,
                    snx: n_s.x as f64,
                    sny: n_s.y as f64,
                    snz: n_s.z as f64,
                    weight: w_per_pt,
                });
                kept_for_part += 1;
            }
            // Fallback if part started far away: keep closest samples without tight gate so it pulls in!
            if kept_for_part < 8 {
                for sp in fine.iter().step_by((fine.len() / 64).max(1)) {
                    let lp = Vec3::from_array(sp.pos) - c_f32;
                    let ln = sp.normal();
                    let q = r_f32 * lp + t_f32;
                    let (h, _m2, n_s) = grid.sd(q);
                    let s_pos = q - n_s * h;
                    obs.push(LamSampleObs {
                        part_idx: i as i32,
                        lx: lp.x as f64,
                        ly: lp.y as f64,
                        lz: lp.z as f64,
                        lnx: ln.x as f64,
                        lny: ln.y as f64,
                        lnz: ln.z as f64,
                        sx: s_pos.x as f64,
                        sy: s_pos.y as f64,
                        sz: s_pos.z as f64,
                        snx: n_s.x as f64,
                        sny: n_s.y as f64,
                        snz: n_s.z as f64,
                        weight: w_per_pt * 0.5,
                    });
                }
            }
        }
        obs
    };

    // Precompute PlacedSolid once for locked assembly parts (avoids rebuilding thousands of
    // solid boxes on every active-set contact refresh).
    let locked_solids: Vec<Option<PlacedSolid>> = if use_fixed_obstacles || use_auto_clearance {
        (0..k)
            .map(|i| {
                if parts[i].locked {
                    let (r_mat, t_centered) = pose6_to_rt(poses[i]);
                    let t_world = (t_centered - r_mat * centers[i]).as_vec3();
                    PlacedSolid::new(
                        atlas.part_boxes(part_indices[i]),
                        dmat3_to_mat3(r_mat),
                        t_world,
                        cfg.obstacle_tolerance_ldu,
                    )
                } else {
                    None
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    // Helper: refresh active half-space repulsion planes from exact OBB SAT box-pair contacts
    // (`PlacedSolid::contacts`) + globally verified escape directions (`PlacedSolid::escape_vector`)
    // for BOTH stationary `problem.obstacles` AND (when `config.auto_clearance` is true) every
    // assembly part pair `(i, j)`.
    let build_obstacles = |cur_poses: &[LamPose6]| -> Vec<LamObstaclePush> {
        if !use_fixed_obstacles && !use_auto_clearance {
            return Vec::new();
        }
        const MAX_PAIR_CONTACTS: usize = 10;
        const PAIR_WEIGHT_SCALE: f64 = 8.0;
        // Proximity guard band beyond `obstacle_margin`: zero force while `sd >= margin`,
        // yet catches inner-loop Adam steps before they can cross back into overlap.
        let active_margin = (cfg.obstacle_margin.max(0.0) as f32) + 3.5;

        let part_frames: Vec<(Mat3, Vec3)> = (0..k)
            .map(|i| {
                let (r_mat, t_centered) = pose6_to_rt(cur_poses[i]);
                (dmat3_to_mat3(r_mat), t_centered.as_vec3())
            })
            .collect();

        let moving_solids: Vec<Option<PlacedSolid>> = (0..k)
            .map(|i| {
                if parts[i].locked {
                    None
                } else {
                    let (r_mat, t_centered) = pose6_to_rt(cur_poses[i]);
                    let t_world = (t_centered - r_mat * centers[i]).as_vec3();
                    PlacedSolid::new(
                        atlas.part_boxes(part_indices[i]),
                        dmat3_to_mat3(r_mat),
                        t_world,
                        cfg.obstacle_tolerance_ldu,
                    )
                }
            })
            .collect();
        let part_solid = |i: usize| -> Option<&PlacedSolid> {
            if parts[i].locked {
                locked_solids[i].as_ref()
            } else {
                moving_solids[i].as_ref()
            }
        };

        let select_spread = |cands: &[SolidContact], limit: usize| -> Vec<SolidContact> {
            let mut sorted: Vec<SolidContact> = cands.to_vec();
            sorted.sort_by(|a, b| b.depth.total_cmp(&a.depth));
            let mut picked: Vec<SolidContact> = Vec::with_capacity(limit);
            let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
            for c in &sorted {
                lo = lo.min(c.point);
                hi = hi.max(c.point);
            }
            let min_sep = ((hi - lo).length() / (limit as f32 * 0.75)).clamp(4.0, 24.0);
            let min_sep2 = min_sep * min_sep;
            for &c in &sorted {
                if picked.len() >= limit {
                    break;
                }
                if picked.iter().all(|p| p.point.distance_squared(c.point) >= min_sep2) {
                    picked.push(c);
                }
            }
            if picked.len() < limit {
                for &c in &sorted {
                    if picked.len() >= limit {
                        break;
                    }
                    if picked.iter().all(|p| p.point.distance_squared(c.point) > 1e-2) {
                        picked.push(c);
                    }
                }
            }
            picked
        };

        let mut out = Vec::new();
        let emit_push = |out: &mut Vec<LamObstaclePush>,
                         part_idx: usize,
                         contact_world: Vec3,
                         plane_p: Vec3,
                         normal: Vec3,
                         weight: f64| {
            let (r_f32, t_f32) = part_frames[part_idx];
            let lp = r_f32.transpose() * (contact_world - t_f32);
            out.push(LamObstaclePush {
                part_idx: part_idx as i32,
                lx: lp.x as f64,
                ly: lp.y as f64,
                lz: lp.z as f64,
                px: plane_p.x as f64,
                py: plane_p.y as f64,
                pz: plane_p.z as f64,
                nx: normal.x as f64,
                ny: normal.y as f64,
                nz: normal.z as f64,
                margin: cfg.obstacle_margin,
                weight,
            });
        };

        // 1. Stationary obstacle solids
        if use_fixed_obstacles {
            for i in 0..k {
                if parts[i].locked {
                    continue;
                }
                let Some(ps_i) = part_solid(i) else {
                    continue;
                };
                for obs in &obstacle_solids {
                    if !ps_i.may_touch(obs, active_margin) {
                        continue;
                    }
                    let contacts = ps_i.contacts(obs, active_margin);
                    if contacts.is_empty() {
                        continue;
                    }
                    let overlapping: Vec<SolidContact> =
                        contacts.iter().copied().filter(|c| c.depth > 0.0).collect();
                    let near_clear: Vec<SolidContact> =
                        contacts.iter().copied().filter(|c| c.depth <= 0.0).collect();
                    let mut esc_dir: Option<Vec3> = None;
                    if !overlapping.is_empty() {
                        if let Some((u_esc, s_clear)) = ps_i.escape_vector(obs, &overlapping) {
                            esc_dir = Some(u_esc);
                            let picked = select_spread(&overlapping, MAX_PAIR_CONTACTS);
                            let w_each = cfg.obstacle_weight
                                * (PAIR_WEIGHT_SCALE / (picked.len().max(1) as f64));
                            for c in picked {
                                emit_push(
                                    &mut out,
                                    i,
                                    c.point,
                                    c.point + u_esc * s_clear,
                                    u_esc,
                                    w_each,
                                );
                            }
                        }
                    }
                    let valid_near: Vec<SolidContact> = if let Some(u_esc) = esc_dir {
                        near_clear
                            .into_iter()
                            .filter(|c| c.normal.dot(u_esc) >= 0.1)
                            .collect()
                    } else {
                        near_clear
                    };
                    if !valid_near.is_empty() {
                        let picked = select_spread(&valid_near, MAX_PAIR_CONTACTS);
                        let w_each =
                            cfg.obstacle_weight * (PAIR_WEIGHT_SCALE / (picked.len().max(1) as f64));
                        for c in picked {
                            emit_push(
                                &mut out,
                                i,
                                c.point,
                                c.point + c.normal * c.depth,
                                c.normal,
                                w_each,
                            );
                        }
                    }
                }
            }
        }

        // 2. Inter-part `auto_clearance`: solve each unordered pair (i, j) once so both moving
        // parts receive exact anti-parallel escape normals (+u_esc on i, -u_esc on j).
        if use_auto_clearance {
            for i in 0..k {
                let Some(ps_i) = part_solid(i) else {
                    continue;
                };
                for j in (i + 1)..k {
                    if parts[i].locked && parts[j].locked {
                        continue;
                    }
                    let Some(ps_j) = part_solid(j) else {
                        continue;
                    };
                    if !ps_i.may_touch(ps_j, active_margin) {
                        continue;
                    }
                    let contacts = ps_i.contacts(ps_j, active_margin);
                    if contacts.is_empty() {
                        continue;
                    }
                    let both_moving = !parts[i].locked && !parts[j].locked;
                    let overlapping: Vec<SolidContact> =
                        contacts.iter().copied().filter(|c| c.depth > 0.0).collect();
                    let near_clear: Vec<SolidContact> =
                        contacts.iter().copied().filter(|c| c.depth <= 0.0).collect();
                    let mut esc_dir: Option<Vec3> = None;
                    if !overlapping.is_empty() {
                        if let Some((u_esc, s_clear)) = ps_i.escape_vector(ps_j, &overlapping) {
                            esc_dir = Some(u_esc);
                            let push_dist = if both_moving { 0.65 * s_clear } else { s_clear };
                            let picked = select_spread(&overlapping, MAX_PAIR_CONTACTS);
                            let w_each = cfg.auto_clearance_weight
                                * (PAIR_WEIGHT_SCALE / (picked.len().max(1) as f64));
                            for c in picked {
                                if !parts[i].locked {
                                    emit_push(
                                        &mut out,
                                        i,
                                        c.point,
                                        c.point + u_esc * push_dist,
                                        u_esc,
                                        w_each,
                                    );
                                }
                                if !parts[j].locked {
                                    emit_push(
                                        &mut out,
                                        j,
                                        c.point,
                                        c.point - u_esc * push_dist,
                                        -u_esc,
                                        w_each,
                                    );
                                }
                            }
                        }
                    }
                    let valid_near: Vec<SolidContact> = if let Some(u_esc) = esc_dir {
                        near_clear
                            .into_iter()
                            .filter(|c| c.normal.dot(u_esc) >= 0.1)
                            .collect()
                    } else {
                        near_clear
                    };
                    if !valid_near.is_empty() {
                        let picked = select_spread(&valid_near, MAX_PAIR_CONTACTS);
                        let w_each = cfg.auto_clearance_weight
                            * (PAIR_WEIGHT_SCALE / (picked.len().max(1) as f64));
                        for c in picked {
                            if !parts[i].locked {
                                emit_push(
                                    &mut out,
                                    i,
                                    c.point,
                                    c.point + c.normal * c.depth,
                                    c.normal,
                                    w_each,
                                );
                            }
                            if !parts[j].locked {
                                let p_j = c.point + c.normal * c.depth;
                                emit_push(&mut out, j, p_j, c.point, -c.normal, w_each);
                            }
                        }
                    }
                }
            }
        }
        out
    };

    // Helper: pair target surface sites with nearest local skin point for smooth coverage maximization
    let build_covers = |cur_poses: &[LamPose6]| -> Vec<LamCoverObs> {
        if cfg.cover_weight <= 0.0 || !cfg.cover_sigma.is_finite() || cfg.cover_sigma <= 0.0 {
            return Vec::new();
        }
        let inv_sigma2 = 1.0 / (cfg.cover_sigma * cfg.cover_sigma);
        let max_d2 = ((3.5 * cfg.cover_sigma) as f32).powi(2);
        // Precompute world positions of 128 stratified skin points per part
        let part_skins: Vec<(usize, Vec<(Vec3, Vec3)>)> = (0..k)
            .map(|i| {
                let (r_mat, t_centered) = pose6_to_rt(cur_poses[i]);
                let r_f32 = dmat3_to_mat3(r_mat);
                let t_f32 = t_centered.as_vec3();
                let c_f32 = centers[i].as_vec3();
                let fine = atlas.part_fine(part_indices[i]);
                let step = (fine.len() / 128).max(1);
                let pts = fine
                    .iter()
                    .step_by(step)
                    .map(|sp| {
                        let lp = Vec3::from_array(sp.pos) - c_f32;
                        (lp, r_f32 * lp + t_f32)
                    })
                    .collect();
                (parts[i].surface_index, pts)
            })
            .collect();

        let mut out = Vec::new();
        for (si, grid) in grids.iter().enumerate() {
            if grid.sites.is_empty() {
                continue;
            }
            let site_step = (grid.sites.len() / 256).max(1);
            let n_sites = grid.sites.len().div_ceil(site_step).max(1) as f64;
            let w_site = cfg.cover_weight / n_sites;
            for s in grid.sites.iter().step_by(site_step) {
                let sp = Vec3::from_array(s.pos);
                let mut best: Option<(f32, usize, Vec3)> = None;
                for (i, (part_si, skin_pts)) in part_skins.iter().enumerate() {
                    if *part_si != si {
                        continue;
                    }
                    for &(lp, wp) in skin_pts {
                        let d2 = wp.distance_squared(sp);
                        if d2 < max_d2 && best.is_none_or(|(bd, _, _)| d2 < bd) {
                            best = Some((d2, i, lp));
                        }
                    }
                }
                if let Some((_, pi, lp)) = best {
                    out.push(LamCoverObs {
                        part_idx: pi as i32,
                        lx: lp.x as f64,
                        ly: lp.y as f64,
                        lz: lp.z as f64,
                        sx: sp.x as f64,
                        sy: sp.y as f64,
                        sz: sp.z as f64,
                        inv_sigma2,
                        weight: w_site,
                    });
                }
            }
        }
        out
    };

    let eval_obstacle_overlap = |cur_poses: &[LamPose6]| -> f32 {
        if obstacle_solids.is_empty() {
            return 0.0;
        }
        let mut worst = 0.0f32;
        for i in 0..k {
            let (r_opt, t_centered) = pose6_to_rt(cur_poses[i]);
            let t_opt = (t_centered - r_opt * centers[i]).as_vec3();
            let Some(ps) = PlacedSolid::new(
                atlas.part_boxes(part_indices[i]),
                dmat3_to_mat3(r_opt),
                t_opt,
                cfg.obstacle_tolerance_ldu,
            ) else {
                continue;
            };
            for obs in &obstacle_solids {
                if ps.may_touch(obs, 0.0) {
                    worst = worst.max(ps.overlap(Vec3::ZERO, obs, f32::INFINITY));
                }
            }
        }
        worst
    };

    let eval_covered = |cur_poses: &[LamPose6]| -> f32 {
        let sigma = cfg.cover_sigma.max(1.0) as f32;
        let inv_s2 = 1.0 / (sigma * sigma);
        let part_skins: Vec<(usize, Vec<Vec3>)> = (0..k)
            .map(|i| {
                let (r_mat, t_centered) = pose6_to_rt(cur_poses[i]);
                let r_f32 = dmat3_to_mat3(r_mat);
                let t_f32 = t_centered.as_vec3();
                let c_f32 = centers[i].as_vec3();
                let fine = atlas.part_fine(part_indices[i]);
                let step = (fine.len() / 256).max(1);
                let pts = fine
                    .iter()
                    .step_by(step)
                    .map(|sp| r_f32 * (Vec3::from_array(sp.pos) - c_f32) + t_f32)
                    .collect();
                (parts[i].surface_index, pts)
            })
            .collect();
        let mut total_cov = 0.0f32;
        let mut total_sites = 0usize;
        for (si, grid) in grids.iter().enumerate() {
            let step = (grid.sites.len() / 256).max(1);
            for s in grid.sites.iter().step_by(step) {
                let sp = Vec3::from_array(s.pos);
                let mut best_d2 = f32::INFINITY;
                for (psi, pts) in &part_skins {
                    if *psi != si {
                        continue;
                    }
                    for &wp in pts {
                        best_d2 = best_d2.min(wp.distance_squared(sp));
                    }
                }
                if best_d2.is_finite() {
                    total_cov += (-best_d2 * inv_s2).exp();
                }
                total_sites += 1;
            }
        }
        if total_sites > 0 {
            total_cov / (total_sites as f32)
        } else {
            0.0
        }
    };

    // Evaluate before scores and socket gaps
    let before_scores: Vec<(f32, f32, f32)> = (0..k)
        .map(|i| {
            let p_idx = part_indices[i];
            let rec = &atlas.parts()[p_idx];
            let fine = atlas.part_fine(p_idx);
            let pt_area = rec.total_area / (fine.len().max(1) as f32);
            let (r, t) = initial_rt[i];
            score_points_full(
                &grids[parts[i].surface_index],
                fine,
                pt_area,
                dmat3_to_mat3(r),
                t.as_vec3(),
                cfg.eval_tol,
                cfg.eval_off,
                cfg.eval_out_penalty,
            )
        })
        .collect();

    let eval_socket_gap = |cur_poses: &[LamPose6], s: &LamSocketPair| -> (f32, f32) {
        let (ra, ta) = pose6_to_rt(cur_poses[s.part_a as usize]);
        let (rb, tb) = pose6_to_rt(cur_poses[s.part_b as usize]);
        let pa = ra * DVec3::new(s.ax, s.ay, s.az) + ta;
        let pb = rb * DVec3::new(s.bx, s.by, s.bz) + tb;
        let na = (ra * DVec3::new(s.anx, s.any, s.anz)).normalize_or_zero();
        let nb = (rb * DVec3::new(s.bnx, s.bny, s.bnz)).normalize_or_zero();
        let gap = (pa - pb).length() as f32;
        // Ideal mated connectors are anti-parallel (na . nb == -1) -> angle = acos(-na.nb)
        let cos_err = (-na.dot(nb)).clamp(-1.0, 1.0);
        let deg = cos_err.acos().to_degrees() as f32;
        (gap, deg)
    };

    let before_sockets: Vec<(f32, f32)> = lam_sockets
        .iter()
        .map(|s| eval_socket_gap(&poses, s))
        .collect();

    let before_max_obstacle_overlap_ldu = eval_obstacle_overlap(&poses);
    let before_covered = eval_covered(&poses);

    let mut scratch = AssemblyVjpScratch::default();
    let mut energy_evals = 0usize;
    let mut vjp_evals = 0usize;

    let initial_samples = build_samples(&poses, 0);
    let initial_obstacles = build_obstacles(&poses);
    let initial_covers = build_covers(&poses);
    let initial_energy = call_assembly_energy(
        &poses,
        &init_poses,
        &initial_samples,
        &lam_sockets,
        &lam_creases,
        &lam_clearances,
        &initial_obstacles,
        &initial_covers,
        weights,
    )?;
    energy_evals += 1;

    // Adam moment buffers (6 DOFs per part)
    let mut m1 = vec![[0.0f64; 6]; k];
    let mut m2 = vec![[0.0f64; 6]; k];
    let beta1 = 0.85f64;
    let beta2 = 0.99f64;
    let eps = 1e-8f64;
    let total_steps = (cfg.outer_iters * cfg.inner_steps).max(1) as f64;
    let mut global_step = 0usize;

    let mut last_samples = initial_samples;
    let mut last_obstacles = initial_obstacles;
    let mut last_covers = initial_covers;
    for outer in 0..cfg.outer_iters {
        if outer > 0 {
            last_samples = build_samples(&poses, outer);
            last_obstacles = build_obstacles(&poses);
            last_covers = build_covers(&poses);
            // Softly damp Adam momentum on re-association so the new correspondences settle smoothly
            for i in 0..k {
                for d in 0..6 {
                    m1[i][d] *= 0.35;
                }
            }
        }

        let mut best_round_poses = poses.clone();
        let mut best_round_e = call_assembly_energy(
            &poses,
            &init_poses,
            &last_samples,
            &lam_sockets,
            &lam_creases,
            &lam_clearances,
            &last_obstacles,
            &last_covers,
            weights,
        )?;
        energy_evals += 1;

        let obs_refresh_stride = if use_fixed_obstacles || use_auto_clearance {
            12usize
        } else {
            usize::MAX
        };

        for inner in 0..cfg.inner_steps {
            if inner > 0 && inner % obs_refresh_stride == 0 {
                // Active-set contact refresh: keep curved-shell half-space planes fresh so parts
                // cannot slide or tilt around stale contact planes during long inner runs.
                poses = best_round_poses.clone();
                last_obstacles = build_obstacles(&poses);
                for i in 0..k {
                    for d in 0..6 {
                        m1[i][d] *= 0.5;
                    }
                }
                best_round_e = call_assembly_energy(
                    &poses,
                    &init_poses,
                    &last_samples,
                    &lam_sockets,
                    &lam_creases,
                    &lam_clearances,
                    &last_obstacles,
                    &last_covers,
                    weights,
                )?;
                energy_evals += 1;
            }
            let grads = call_assembly_energy_vjp(
                &poses,
                &init_poses,
                &last_samples,
                &lam_sockets,
                &lam_creases,
                &lam_clearances,
                &last_obstacles,
                &last_covers,
                weights,
                &mut scratch,
            )?;
            vjp_evals += 1;
            global_step += 1;

            // Smooth cosine step-size annealing from 1.0 -> 0.12
            let frac = (global_step as f64) / total_steps;
            let anneal = 0.12 + 0.88 * 0.5 * (1.0 + (std::f64::consts::PI * frac).cos());
            let lr_r = cfg.lr_rot * anneal;
            let lr_t = cfg.lr_trans * anneal;
            let bc1 = 1.0 - beta1.powi(global_step as i32);
            let bc2 = 1.0 - beta2.powi(global_step as i32);

            let mut max_step_norm = 0.0f64;
            for i in 0..k {
                if parts[i].locked {
                    continue;
                }
                let g = [
                    grads[i].rx,
                    grads[i].ry,
                    grads[i].rz,
                    grads[i].tx,
                    grads[i].ty,
                    grads[i].tz,
                ];
                let mut delta = [0.0f64; 6];
                for d in 0..6 {
                    m1[i][d] = beta1 * m1[i][d] + (1.0 - beta1) * g[d];
                    m2[i][d] = beta2 * m2[i][d] + (1.0 - beta2) * g[d] * g[d];
                    let mh = m1[i][d] / bc1;
                    let vh = m2[i][d] / bc2;
                    let lr = if d < 3 { lr_r } else { lr_t };
                    let step = lr * mh / (vh.sqrt() + eps);
                    delta[d] = if d < 3 {
                        step.clamp(-0.08, 0.08)
                    } else {
                        step.clamp(-4.0, 4.0)
                    };
                    max_step_norm = max_step_norm.max(delta[d].abs());
                }
                poses[i].rx -= delta[0];
                poses[i].ry -= delta[1];
                poses[i].rz -= delta[2];
                poses[i].tx -= delta[3];
                poses[i].ty -= delta[4];
                poses[i].tz -= delta[5];
            }

            // Evaluate forward energy every 4 steps (and on convergence/last step) to keep best
            // round pose without paying a redundant full forward pass on every single VJP step.
            let check_e = (inner + 1) % 4 == 0
                || inner + 1 == cfg.inner_steps
                || max_step_norm < 1e-5;
            if check_e {
                let cur_e = call_assembly_energy(
                    &poses,
                    &init_poses,
                    &last_samples,
                    &lam_sockets,
                    &lam_creases,
                    &lam_clearances,
                    &last_obstacles,
                    &last_covers,
                    weights,
                )?;
                energy_evals += 1;
                if cur_e < best_round_e {
                    best_round_e = cur_e;
                    best_round_poses.clone_from_slice(&poses);
                }
            }
            if max_step_norm < 1e-5 {
                break;
            }
        }
        poses = best_round_poses;
    }

    let final_samples = build_samples(&poses, cfg.outer_iters);
    let final_obstacles = build_obstacles(&poses);
    let final_covers = build_covers(&poses);
    let final_energy = call_assembly_energy(
        &poses,
        &init_poses,
        &final_samples,
        &lam_sockets,
        &lam_creases,
        &lam_clearances,
        &final_obstacles,
        &final_covers,
        weights,
    )?;
    energy_evals += 1;

    let after_max_obstacle_overlap_ldu = eval_obstacle_overlap(&poses);
    let after_covered = eval_covered(&poses);

    // Un-center translations back to LDraw local origin and compute final Tenon scores
    let mut part_results = Vec::with_capacity(k);
    for i in 0..k {
        let p_idx = part_indices[i];
        let rec = &atlas.parts()[p_idx];
        let fine = atlas.part_fine(p_idx);
        let pt_area = rec.total_area / (fine.len().max(1) as f32);
        let (r_opt, t_centered_opt) = pose6_to_rt(poses[i]);
        let t_opt = t_centered_opt - r_opt * centers[i];

        let (after_score, after_good, after_out) = score_points_full(
            &grids[parts[i].surface_index],
            fine,
            pt_area,
            dmat3_to_mat3(r_opt),
            t_opt.as_vec3(),
            cfg.eval_tol,
            cfg.eval_off,
            cfg.eval_out_penalty,
        );

        let (r_init, t_init) = initial_rt[i];
        let d_rot = mat3_to_axis_angle(r_opt * r_init.transpose()).length().to_degrees() as f32;
        let d_trans = (t_opt - t_init).length() as f32;

        part_results.push(OptimizedPartResult {
            part_id: parts[i].part_id.clone(),
            desc: atlas.part_desc(p_idx).to_string(),
            rotation: dmat3_to_row_major_f32(r_opt),
            translation: [t_opt.x as f32, t_opt.y as f32, t_opt.z as f32],
            before_score: before_scores[i].0,
            before_good: before_scores[i].1,
            before_out: before_scores[i].2,
            after_score,
            after_good,
            after_out,
            delta_translation_ldu: d_trans,
            delta_rotation_deg: d_rot,
        });
    }

    let socket_results: Vec<SocketGapSummary> = lam_sockets
        .iter()
        .enumerate()
        .map(|(idx, s)| {
            let (after_gap, after_deg) = eval_socket_gap(&poses, s);
            SocketGapSummary {
                part_a: s.part_a as usize,
                part_b: s.part_b as usize,
                before_gap_ldu: before_sockets[idx].0,
                after_gap_ldu: after_gap,
                before_axis_deg: before_sockets[idx].1,
                after_axis_deg: after_deg,
            }
        })
        .collect();

    Ok(AssemblyOptReport {
        backend: "laminate-ad-c99".to_string(),
        parts: part_results,
        sockets: socket_results,
        initial_energy,
        final_energy,
        before_max_obstacle_overlap_ldu,
        after_max_obstacle_overlap_ldu,
        before_covered,
        after_covered,
        outer_iters: cfg.outer_iters,
        energy_evals,
        vjp_evals,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Optimize a complete JSON-described multi-part LEGO assembly problem.
pub fn optimize_assembly(atlas: &Atlas, problem: &AssemblyOptProblem) -> Result<AssemblyOptReport> {
    let mut grids = Vec::with_capacity(problem.surfaces.len());
    for surf in &problem.surfaces {
        grids.push(SurfaceGrid::try_build(
            &surf.points,
            &surf.normals,
            surf.cell,
            surf.pad,
        )?);
    }
    optimize_assembly_with_grids_and_obstacles(
        atlas,
        &grids,
        &problem.parts,
        &problem.sockets,
        &problem.creases,
        &problem.clearances,
        &problem.obstacles,
        &problem.config,
    )
}
