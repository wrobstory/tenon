//! v0.2 geometry, clearance, and kinematic solvers built on Tenon's solid boxes and connector graph:
//! - [`free_connectors`]: clear-mouth open connector queries (corridor clear of solid plastic)
//! - [`solve_two_pins`] & [`solve_pin_and_link`]: exact 2D tilted Technic mounting solvers
//! - [`solve_ball_mount`]: 2-ball (+ roll sweep) & 3-ball tripod panel mounting solver respecting the
//!   38-degree sideways socket-plate cone limit and solid obstacle clearance
//! - [`check_sweep`]: swept-angle collision verification for moving sub-assemblies (forks, swingarms)
//! - [`check_mobility`]: infinitesimal kinematic rigidity / DOF analysis via rigid-cluster contraction
//!   and rank-revealing column-pivoted Householder QR null space

use crate::verify::analyze_model;
use anyhow::{Result, bail};
use glam::{DVec3, Mat3, Vec3};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::time::Instant;
use tenon_atlas::Atlas;
use tenon_core::overlap::{DEFAULT_TOLERANCE_LDU, PlacedSolid};
use tenon_core::{mat3_to_row_major, rodrigues, row_major_to_mat3};
use tenon_ldraw::{ConnectorKind, PlacedPart};

// ============================================================================
// 1. Clear-mouth open connector queries (`free_connectors`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FreeConnectorsQuery {
    /// Optional 3D region filter `[[xmin, ymin, zmin], [xmax, ymax, zmax]]` (`None` = unbounded).
    pub region: [[Option<f32>; 3]; 2],
    /// Optional whitelist of connector kinds (empty = all open connectors).
    pub kinds: Vec<ConnectorKind>,
    /// Minimum unobstructed corridor length extending outward from the connector mouth (LDU).
    pub min_clearance_ldu: f32,
    /// Corridor cylinder radius tested against other parts' solid boxes (LDU).
    pub corridor_radius_ldu: f32,
    /// Solid-box shrink tolerance matching `check_model` (LDU).
    pub tolerance_ldu: f32,
}

impl Default for FreeConnectorsQuery {
    fn default() -> Self {
        Self {
            region: [[None; 3]; 2],
            kinds: Vec::new(),
            min_clearance_ldu: 16.0,
            corridor_radius_ldu: 4.5,
            tolerance_ldu: DEFAULT_TOLERANCE_LDU,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FreeConnector {
    pub part_index: usize,
    pub part_id: String,
    pub kind: ConnectorKind,
    pub pos: [f32; 3],
    pub axis: [f32; 3],
    pub half_len: f32,
    /// Outward insertion directions whose corridor of `min_clearance_ldu` is clear of all other parts.
    pub clear_dirs: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FreeConnectorsReport {
    pub total_open: usize,
    pub clear_count: usize,
    pub connectors: Vec<FreeConnector>,
    pub missing_parts: Vec<String>,
    pub elapsed_ms: f64,
}

/// Find unmated connectors in `model` whose insertion mouth/corridor is unobstructed by solid plastic.
pub fn free_connectors(
    atlas: &Atlas,
    model: &[PlacedPart],
    query: &FreeConnectorsQuery,
) -> Result<FreeConnectorsReport> {
    let t0 = Instant::now();
    if !query.min_clearance_ldu.is_finite() || query.min_clearance_ldu <= 0.0 {
        bail!("min_clearance_ldu must be positive and finite");
    }
    if !query.corridor_radius_ldu.is_finite() || query.corridor_radius_ldu < 0.0 {
        bail!("corridor_radius_ldu must be non-negative and finite");
    }

    let mut analysis = analyze_model(atlas, model, query.tolerance_ldu, false);
    let total_open = analysis.conns.iter().filter(|c| !c.mated).count();

    let lo = Vec3::from_array(query.region[0].map(|v| v.unwrap_or(f32::NEG_INFINITY)));
    let hi = Vec3::from_array(query.region[1].map(|v| v.unwrap_or(f32::INFINITY)));

    // Pre-index existing solids by part index
    let solids: Vec<(usize, &PlacedSolid)> = analysis
        .solids
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.as_ref().map(|sol| (i, sol)))
        .collect();

    let open_indices: Vec<usize> = analysis
        .conns
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            !c.mated
                && (query.kinds.is_empty() || query.kinds.contains(&c.kind))
                && c.pos.cmpge(lo).all()
                && c.pos.cmple(hi).all()
        })
        .map(|(i, _)| i)
        .collect();

    let connectors: Vec<FreeConnector> = open_indices
        .par_iter()
        .filter_map(|&ci| {
            let c = &analysis.conns[ci];
            let mut candidates: Vec<(Vec3, Vec3)> = Vec::with_capacity(2);
            match c.kind {
                ConnectorKind::Stud => {
                    candidates.push((c.pos + c.axis * 5.0, c.axis));
                }
                ConnectorKind::AntiStud => {
                    candidates.push((c.pos + c.axis * 2.0, c.axis));
                }
                ConnectorKind::BallSocket | ConnectorKind::BallLargeSocket => {
                    if c.arm.length_squared() > 0.25 && c.kind == ConnectorKind::BallSocket {
                        let open_dir = c.arm.normalize();
                        candidates.push((c.pos + open_dir * 6.0, open_dir));
                    } else {
                        candidates.push((c.pos + c.axis * 6.0, c.axis));
                        candidates.push((c.pos - c.axis * 6.0, -c.axis));
                    }
                }
                _ => {
                    let offset = c.half_len + 1.5;
                    candidates.push((c.pos + c.axis * offset, c.axis));
                    candidates.push((c.pos - c.axis * offset, -c.axis));
                }
            }

            let mut clear_dirs: Vec<[f32; 3]> = Vec::new();
            for (start, dir) in candidates {
                let end = start + dir * query.min_clearance_ldu;
                let blocked = solids.iter().any(|&(pi, sol)| {
                    pi != c.part_index && sol.segment_hits(start, end, query.corridor_radius_ldu)
                });
                if !blocked {
                    clear_dirs.push(dir.to_array());
                }
            }
            (!clear_dirs.is_empty()).then(|| FreeConnector {
                part_index: c.part_index,
                part_id: model[c.part_index].part_id.clone(),
                kind: c.kind,
                pos: c.pos.to_array(),
                axis: c.axis.to_array(),
                half_len: c.half_len,
                clear_dirs,
            })
        })
        .collect();

    analysis.missing.sort_unstable();
    analysis.missing.dedup();

    Ok(FreeConnectorsReport {
        total_open,
        clear_count: connectors.len(),
        connectors,
        missing_parts: analysis.missing,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

// ============================================================================
// 2. Exact 2D Technic mounting solvers (`solve_two_pins`, `solve_pin_and_link`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TwoPinsQuery {
    pub local_a: [f32; 3],
    pub local_b: [f32; 3],
    pub frame_a: [f32; 3],
    pub frame_b: [f32; 3],
    /// Pin axis (normal to the 2D mounting plane).
    pub plane_normal: [f32; 3],
    /// Optional base orientation whose local mounting plane matches `plane_normal` (default identity).
    #[serde(default)]
    pub base_rot: Option<[[f32; 3]; 3]>,
    /// Also consider swapping `a <-> b` (180-degree in-plane reversal).
    #[serde(default = "default_true")]
    pub allow_swap: bool,
    /// Maximum tolerated spacing difference `|dist(local) - dist(frame)|` in LDU (default 2.5).
    #[serde(default = "default_two_pin_tol")]
    pub max_mismatch_ldu: f32,
}

fn default_true() -> bool {
    true
}
fn default_two_pin_tol() -> f32 {
    2.5
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TwoPinsSolution {
    pub rot: [[f32; 3]; 3],
    pub pos: [f32; 3],
    pub angle_deg: f32,
    pub mismatch_ldu: f32,
    pub error_a_ldu: f32,
    pub error_b_ldu: f32,
    pub swapped: bool,
}

/// Exact 2D in-plane rigid placement aligning two local holes/pins onto two frame holes/pins.
pub fn solve_two_pins(query: &TwoPinsQuery) -> Result<Vec<TwoPinsSolution>> {
    let n = Vec3::from_array(query.plane_normal);
    if !n.is_finite() || n.length_squared() < 1e-8 {
        bail!("plane_normal must be finite and non-zero");
    }
    let n = n.normalize();
    let r0 = match query.base_rot {
        Some(m) => validate_proper_rot(m, "base_rot")?,
        None => Mat3::IDENTITY,
    };
    let la = Vec3::from_array(query.local_a);
    let lb = Vec3::from_array(query.local_b);
    let fa = Vec3::from_array(query.frame_a);
    let fb = Vec3::from_array(query.frame_b);
    if !(la.is_finite() && lb.is_finite() && fa.is_finite() && fb.is_finite()) {
        bail!("two-pin coordinates must be finite");
    }

    let lv0 = r0 * (lb - la);
    let lv_plane = lv0 - lv0.dot(n) * n;
    let fv = fb - fa;
    let fv_plane = fv - fv.dot(n) * n;
    let d_local = lv_plane.length();
    let d_frame = fv_plane.length();
    if d_local < 1e-3 || d_frame < 1e-3 {
        bail!("two-pin endpoints must be distinct in the mounting plane");
    }
    let mismatch = (d_local - d_frame).abs();
    if mismatch > query.max_mismatch_ldu {
        return Ok(Vec::new());
    }

    let mut out = Vec::new();
    let candidates = if query.allow_swap {
        vec![(false, fa, fb), (true, fb, fa)]
    } else {
        vec![(false, fa, fb)]
    };

    for (swapped, ta, tb) in candidates {
        let target_v = tb - ta;
        let target_plane = target_v - target_v.dot(n) * n;
        let u_from = lv_plane.normalize();
        let u_to = target_plane.normalize();
        let cos = u_from.dot(u_to).clamp(-1.0, 1.0);
        let sin = u_from.cross(u_to).dot(n);
        let angle = sin.atan2(cos);
        let rot = rodrigues(n * angle) * r0;

        // Center any tiny spacing mismatch equally between the two pins
        let mid_local = rot * (0.5 * (la + lb));
        let mid_frame = 0.5 * (ta + tb);
        let pos = mid_frame - mid_local;
        let wa = rot * la + pos;
        let wb = rot * lb + pos;
        out.push(TwoPinsSolution {
            rot: mat3_to_row_major(rot),
            pos: pos.to_array(),
            angle_deg: angle.to_degrees(),
            mismatch_ldu: mismatch,
            error_a_ldu: wa.distance(ta),
            error_b_ldu: wb.distance(tb),
            swapped,
        });
    }
    out.sort_by(|a, b| a.mismatch_ldu.total_cmp(&b.mismatch_ldu));
    Ok(out)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PinAndLinkQuery {
    pub local_pivot: [f32; 3],
    pub local_attach: [f32; 3],
    pub frame_pivot: [f32; 3],
    pub frame_anchors: Vec<[f32; 3]>,
    /// Shared pin axis normal to the 2D linkage plane.
    pub plane_normal: [f32; 3],
    #[serde(default)]
    pub base_rot: Option<[[f32; 3]; 3]>,
    /// Optional desired tilt angle (degrees) around `plane_normal` for ranking.
    #[serde(default)]
    pub target_angle_deg: Option<f32>,
    /// Optional allowed rotation window `[min_deg, max_deg]`.
    #[serde(default)]
    pub angle_range_deg: Option<[f32; 2]>,
    /// Custom link lengths (LDU); empty uses standard LEGO Technic beam & L-beam spans.
    #[serde(default)]
    pub link_lengths_ldu: Vec<f32>,
    /// Max circle-intersection tolerance (LDU) for near-tangent fits (default 1.5).
    #[serde(default = "default_link_tol")]
    pub max_mismatch_ldu: f32,
    #[serde(default = "default_top_20")]
    pub top: usize,
}

fn default_link_tol() -> f32 {
    1.5
}
fn default_top_20() -> usize {
    20
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PinAndLinkSolution {
    pub rot: [[f32; 3]; 3],
    pub pos: [f32; 3],
    pub angle_deg: f32,
    pub anchor_index: usize,
    pub frame_anchor: [f32; 3],
    pub attach_world: [f32; 3],
    pub link_length_ldu: f32,
    pub link_label: String,
    pub link_angle_deg: f32,
    pub mismatch_ldu: f32,
    /// `|sin(angle between part arm and link)|` in `[0, 1]` (1.0 = orthogonal triangle, maximally stiff).
    pub stiffness: f32,
}

fn standard_technic_links() -> Vec<(f32, &'static str)> {
    vec![
        (20.0, "2L beam (20 LDU)"),
        (28.284_271, "2x2 L-beam diag (28.28 LDU)"),
        (40.0, "3L beam (40 LDU)"),
        (44.721_36, "3x2 L-beam (44.72 LDU)"),
        (56.568_542, "3x3 L-beam (56.57 LDU)"),
        (60.0, "4L beam (60 LDU)"),
        (63.245_552, "4x2 L-beam (63.25 LDU)"),
        (72.111_02, "4x3 L-beam (72.11 LDU)"),
        (80.0, "5L beam (80 LDU)"),
        (82.462_11, "5x2 L-beam (82.46 LDU)"),
        (84.852_81, "4x4 L-beam (84.85 LDU)"),
        (89.442_72, "5x3 L-beam (89.44 LDU)"),
        (100.0, "6L beam (100 LDU)"),
        (101.980_39, "6x2 L-beam (101.98 LDU)"),
        (107.703_3, "6x3 L-beam (107.70 LDU)"),
        (120.0, "7L beam (120 LDU)"),
        (140.0, "8L beam (140 LDU)"),
        (160.0, "9L beam (160 LDU)"),
    ]
}

/// Exact 2D pin-and-link solver: pins `local_pivot` at `frame_pivot`, then intersects the attach
/// circle with standard Technic link circles centered at every candidate `frame_anchors`.
pub fn solve_pin_and_link(query: &PinAndLinkQuery) -> Result<Vec<PinAndLinkSolution>> {
    let n = Vec3::from_array(query.plane_normal);
    if !n.is_finite() || n.length_squared() < 1e-8 {
        bail!("plane_normal must be finite and non-zero");
    }
    let n = n.normalize();
    let r0 = match query.base_rot {
        Some(m) => validate_proper_rot(m, "base_rot")?,
        None => Mat3::IDENTITY,
    };
    let lp = Vec3::from_array(query.local_pivot);
    let la = Vec3::from_array(query.local_attach);
    let fp = Vec3::from_array(query.frame_pivot);
    if !(lp.is_finite() && la.is_finite() && fp.is_finite()) {
        bail!("pin-and-link coordinates must be finite");
    }

    let arm0 = r0 * (la - lp);
    let arm_axial = arm0.dot(n);
    let arm_plane = arm0 - arm_axial * n;
    let r1 = arm_plane.length();
    if r1 < 1e-3 {
        bail!("local_attach must be offset from local_pivot in the mounting plane");
    }
    let u_arm0 = arm_plane / r1;

    // Orthonormal 2D basis in the plane orthogonal to `n`
    let e_u = if n.x.abs() < 0.9 {
        Vec3::X.cross(n).normalize()
    } else {
        Vec3::Y.cross(n).normalize()
    };
    let e_v = n.cross(e_u).normalize();

    let links: Vec<(f32, String)> = if query.link_lengths_ldu.is_empty() {
        standard_technic_links()
            .into_iter()
            .map(|(l, s)| (l, s.to_string()))
            .collect()
    } else {
        query
            .link_lengths_ldu
            .iter()
            .copied()
            .filter(|l| l.is_finite() && *l > 0.0)
            .map(|l| (l, format!("custom ({l:.2} LDU)")))
            .collect()
    };

    let mut sols: Vec<PinAndLinkSolution> = Vec::new();
    for (ai, &anc_arr) in query.frame_anchors.iter().enumerate() {
        let anc = Vec3::from_array(anc_arr);
        if !anc.is_finite() {
            continue;
        }
        let d_vec = anc - fp;
        let d_plane = d_vec - d_vec.dot(n) * n;
        let dist = d_plane.length();
        if dist < 1e-3 {
            continue;
        }
        let ex = d_plane / dist;
        let ey = n.cross(ex).normalize();

        for (r2, label) in &links {
            // Exact circle-circle intersection + near-tangent tolerance
            let sum = r1 + *r2;
            let diff = (r1 - *r2).abs();
            let (x_a, h_vals, mismatch) = if dist <= sum && dist >= diff {
                let x = (r1 * r1 - *r2 * *r2 + dist * dist) / (2.0 * dist);
                let h2 = (r1 * r1 - x * x).max(0.0);
                let h = h2.sqrt();
                if h < 1e-4 {
                    (x, vec![0.0], 0.0)
                } else {
                    (x, vec![h, -h], 0.0)
                }
            } else {
                let gap = if dist > sum { dist - sum } else { diff - dist };
                if gap > query.max_mismatch_ldu {
                    continue;
                }
                let x = if dist > sum { r1 } else if r1 >= *r2 { r1 } else { -r1 };
                (x, vec![0.0], gap)
            };

            for h in h_vals {
                let attach_plane = fp + ex * x_a + ey * h;
                let attach_world = attach_plane + n * arm_axial;
                let u_to = (attach_plane - fp).normalize();
                let cos = u_arm0.dot(u_to).clamp(-1.0, 1.0);
                let sin = u_arm0.cross(u_to).dot(n);
                let angle = sin.atan2(cos);
                let angle_deg = angle.to_degrees();

                if let Some([amin, amax]) = query.angle_range_deg {
                    if !angle_in_range_deg(angle_deg, amin, amax) {
                        continue;
                    }
                }

                let rot = rodrigues(n * angle) * r0;
                let pos = fp - rot * lp;

                let link_dir = (attach_plane - (fp + d_plane)).normalize_or_zero();
                let stiffness = u_to.cross(link_dir).dot(n).abs().clamp(0.0, 1.0);
                let link_angle_deg = link_dir.dot(e_v).atan2(link_dir.dot(e_u)).to_degrees();

                sols.push(PinAndLinkSolution {
                    rot: mat3_to_row_major(rot),
                    pos: pos.to_array(),
                    angle_deg,
                    anchor_index: ai,
                    frame_anchor: anc_arr,
                    attach_world: attach_world.to_array(),
                    link_length_ldu: *r2,
                    link_label: label.clone(),
                    link_angle_deg,
                    mismatch_ldu: mismatch,
                    stiffness,
                });
            }
        }
    }

    sols.sort_by(|a, b| {
        if let Some(target) = query.target_angle_deg {
            let da = angular_diff_deg(a.angle_deg, target);
            let db = angular_diff_deg(b.angle_deg, target);
            da.total_cmp(&db)
                .then_with(|| a.mismatch_ldu.total_cmp(&b.mismatch_ldu))
                .then_with(|| b.stiffness.total_cmp(&a.stiffness))
        } else {
            a.mismatch_ldu
                .total_cmp(&b.mismatch_ldu)
                .then_with(|| b.stiffness.total_cmp(&a.stiffness))
        }
    });
    sols.truncate(query.top.max(1));
    Ok(sols)
}

#[inline]
fn angular_diff_deg(a: f32, b: f32) -> f32 {
    let mut d = (a - b) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    d.abs()
}

fn angle_in_range_deg(angle_deg: f32, amin: f32, amax: f32) -> bool {
    if amax - amin >= 360.0 {
        return true;
    }
    let norm = |x: f32| (x - amin).rem_euclid(360.0);
    norm(angle_deg) <= (amax - amin).rem_euclid(360.0) + 1e-4
}

fn validate_proper_rot(m: [[f32; 3]; 3], name: &str) -> Result<Mat3> {
    let r = row_major_to_mat3(m);
    if !(r.x_axis.is_finite() && r.y_axis.is_finite() && r.z_axis.is_finite()) {
        bail!("{name} contains non-finite entries");
    }
    let err = (r.transpose() * r - Mat3::IDENTITY)
        .to_cols_array()
        .iter()
        .map(|v| v.abs())
        .fold(0.0f32, f32::max);
    if err > 0.05 || (r.determinant() - 1.0).abs() > 0.05 {
        bail!("{name} must be a proper orthonormal rotation matrix (det=+1)");
    }
    Ok(r)
}

// ============================================================================
// 3. 2-ball (+ roll) & 3-ball tripod panel mounting solver (`solve_ball_mount`)
// ============================================================================

/// A ball/socket mounting anchor on the panel being positioned (in panel-local coordinates).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PanelBallAnchor {
    pub pos: [f32; 3],
    /// Unit vector pointing from ball center out toward the panel/neck (tested against socket 38-deg cone).
    /// Leave `[0, 0, 0]` to skip directional cone filtering on this anchor.
    #[serde(default)]
    pub neck_dir: [f32; 3],
}

/// A target tow-ball socket (or ball) fixed on the chassis/frame (in world coordinates).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameBallSocket {
    pub pos: [f32; 3],
    /// Outward mouth direction of the socket (e.g. `-Z` of `joint8socket1.dat`). `[0, 0, 0]` = unrestricted.
    #[serde(default)]
    pub opening: [f32; 3],
    /// Sideways wall axis of the socket plate where the 38-degree mechanical stop applies.
    /// `[0, 0, 0]` = unrestricted sideways cone.
    #[serde(default)]
    pub side_axis: [f32; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BallMountQuery {
    /// Desired target panel rotation (row-major 3x3).
    pub target_rot: [[f32; 3]; 3],
    /// Desired target panel origin in world LDU.
    pub target_pos: [f32; 3],
    /// Panel-local ball/socket points to mate onto `frame_sockets`.
    pub panel_anchors: Vec<PanelBallAnchor>,
    /// Fixed chassis-side socket/ball positions and optional cone frames.
    pub frame_sockets: Vec<FrameBallSocket>,
    /// Optional panel parts (in panel-local coordinates) checked for solid collisions against `obstacles`.
    #[serde(default)]
    pub panel_parts: Vec<PlacedPart>,
    /// Optional stationary world obstacles to avoid.
    #[serde(default)]
    pub obstacles: Vec<PlacedPart>,
    /// `"auto"` (try 3-ball tripod first, fallback to 2-ball), `"three_ball"`, or `"two_ball"`.
    #[serde(default = "default_ball_mode")]
    pub mode: String,
    /// Maximum sideways angle into a socket-plate jaw wall (degrees; LEGO tow-ball socket limit is 38).
    #[serde(default = "default_cone_deg")]
    pub max_side_angle_deg: f32,
    /// Max pairwise distance error between panel anchors and frame sockets (LDU, default 3.0).
    #[serde(default = "default_pair_err")]
    pub max_pair_error_ldu: f32,
    /// Roll sweep step (degrees) for 2-ball solutions (default 5.0).
    #[serde(default = "default_roll_step")]
    pub roll_step_deg: f32,
    /// Solid-box overlap tolerance (default 0.35 LDU).
    #[serde(default = "default_tol")]
    pub tolerance_ldu: f32,
    /// Maximum tolerated obstacle overlap depth (default 0.0 LDU).
    #[serde(default)]
    pub max_overlap_ldu: f32,
    #[serde(default = "default_top_20")]
    pub top: usize,
}

fn default_ball_mode() -> String {
    "auto".to_string()
}
fn default_cone_deg() -> f32 {
    38.0
}
fn default_pair_err() -> f32 {
    3.0
}
fn default_roll_step() -> f32 {
    5.0
}
fn default_tol() -> f32 {
    DEFAULT_TOLERANCE_LDU
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BallMountSolution {
    /// `"three_ball"` or `"two_ball"`.
    pub kind: String,
    pub rot: [[f32; 3]; 3],
    pub pos: [f32; 3],
    /// Matched `(panel_anchor_idx, frame_socket_idx)` pairs.
    pub matched_pairs: Vec<(usize, usize)>,
    /// Residual ball-to-socket center distance per matched pair (LDU).
    pub ball_errors_ldu: Vec<f32>,
    pub max_ball_error_ldu: f32,
    /// Sideways angle into each socket wall (degrees; 0 if unrestricted).
    pub side_angles_deg: Vec<f32>,
    pub max_side_angle_deg: f32,
    /// Translation shift relative to `target_pos` (LDU).
    pub pose_shift_ldu: f32,
    /// Rotation difference relative to `target_rot` (degrees).
    pub pose_tilt_deg: f32,
    /// Deepest obstacle overlap depth (LDU; 0 if clear or no panel_parts/obstacles supplied).
    pub max_overlap_ldu: f32,
}

/// Solve 3-ball rigid tripod and/or 2-ball (+ 1-DOF roll sweep) panel mounts respecting the
/// 38-degree sideways socket-plate cone limit and exact `PlacedSolid` obstacle clearance.
pub fn solve_ball_mount(atlas: &Atlas, query: &BallMountQuery) -> Result<Vec<BallMountSolution>> {
    if query.panel_anchors.len() < 2 || query.frame_sockets.len() < 2 {
        bail!("solve_ball_mount requires at least 2 panel_anchors and 2 frame_sockets");
    }
    if query.panel_anchors.len() > 64 || query.frame_sockets.len() > 256 {
        bail!(
            "solve_ball_mount input too large (max 64 panel_anchors, 256 frame_sockets; got {} and {})",
            query.panel_anchors.len(),
            query.frame_sockets.len()
        );
    }
    if !matches!(query.mode.as_str(), "auto" | "three_ball" | "two_ball") {
        bail!(
            "invalid solve_ball_mount mode `{}` (expected \"auto\", \"three_ball\", or \"two_ball\")",
            query.mode
        );
    }
    let target_r = validate_proper_rot(query.target_rot, "target_rot")?;
    let target_t = Vec3::from_array(query.target_pos);
    if !target_t.is_finite() {
        bail!("target_pos must be finite");
    }
    let sin_limit = query.max_side_angle_deg.clamp(1.0, 89.9).to_radians().sin();

    // Prebuild stationary obstacle solids and panel-local solids ONCE (avoids rebuilding WorldBoxes per pose!)
    let obstacle_solids: Vec<PlacedSolid> = query
        .obstacles
        .par_iter()
        .filter_map(|o| {
            let boxes = atlas.part_boxes(atlas.part_index(&o.part_id)?);
            PlacedSolid::new(
                boxes,
                row_major_to_mat3(o.rot),
                Vec3::from_array(o.pos),
                query.tolerance_ldu,
            )
        })
        .collect();

    let panel_local_solids: Vec<PlacedSolid> = query
        .panel_parts
        .iter()
        .filter_map(|p| {
            let idx = atlas.part_index(&p.part_id)?;
            PlacedSolid::new(
                atlas.part_boxes(idx),
                row_major_to_mat3(p.rot),
                Vec3::from_array(p.pos),
                query.tolerance_ldu,
            )
        })
        .collect();

    let eval_overlap = |rot: Mat3, pos: Vec3| -> f32 {
        if obstacle_solids.is_empty() || panel_local_solids.is_empty() {
            return 0.0;
        }
        let mut worst = 0.0f32;
        for local_ps in &panel_local_solids {
            let ps = local_ps.rotated_around(rot, Vec3::ZERO);
            for obs in &obstacle_solids {
                if ps.may_touch(obs, pos.length() + 1.0) {
                    worst = worst.max(ps.overlap(pos, obs, query.max_overlap_ldu + 0.01));
                    if worst > query.max_overlap_ldu {
                        return worst;
                    }
                }
            }
        }
        worst
    };

    let check_cones = |rot: Mat3, pairs: &[(usize, usize)]| -> Option<(Vec<f32>, f32)> {
        let mut angles = Vec::with_capacity(pairs.len());
        let mut worst = 0.0f32;
        for &(pi, fi) in pairs {
            let neck_local = Vec3::from_array(query.panel_anchors[pi].neck_dir);
            let sock = &query.frame_sockets[fi];
            let open = Vec3::from_array(sock.opening);
            let side = Vec3::from_array(sock.side_axis);
            if neck_local.length_squared() < 1e-4
                || (open.length_squared() < 1e-4 && side.length_squared() < 1e-4)
            {
                angles.push(0.0);
                continue;
            }
            let d = (rot * neck_local).normalize();
            if open.length_squared() > 1e-4 && d.dot(open.normalize()) < -0.05 {
                return None;
            }
            let s_deg = if side.length_squared() > 1e-4 {
                let s_abs = d.dot(side.normalize()).abs().min(1.0);
                if s_abs > sin_limit {
                    return None;
                }
                s_abs.asin().to_degrees()
            } else {
                0.0
            };
            worst = worst.max(s_deg);
            angles.push(s_deg);
        }
        Some((angles, worst))
    };

    let pose_delta = |rot: Mat3, pos: Vec3| -> (f32, f32) {
        let shift = pos.distance(target_t);
        let rel = target_r.transpose() * rot;
        let tr = rel.x_axis.x + rel.y_axis.y + rel.z_axis.z;
        let tilt = (((tr - 1.0) * 0.5).clamp(-1.0, 1.0)).acos().to_degrees();
        (shift, tilt)
    };

    let try_three = query.mode != "two_ball"
        && query.panel_anchors.len() >= 3
        && query.frame_sockets.len() >= 3;
    let try_two = query.mode != "three_ball";

    let mut solutions: Vec<BallMountSolution> = Vec::new();
    let np = query.panel_anchors.len();
    let nf = query.frame_sockets.len();

    // Stage A: 3-ball rigid tripod mounts
    if try_three {
        let p_pos: Vec<Vec3> = query
            .panel_anchors
            .iter()
            .map(|a| Vec3::from_array(a.pos))
            .collect();
        let f_pos: Vec<Vec3> = query
            .frame_sockets
            .iter()
            .map(|s| Vec3::from_array(s.pos))
            .collect();

        for i0 in 0..np {
            for i1 in (i0 + 1)..np {
                let dp01 = p_pos[i0].distance(p_pos[i1]);
                for i2 in (i1 + 1)..np {
                    let dp02 = p_pos[i0].distance(p_pos[i2]);
                    let dp12 = p_pos[i1].distance(p_pos[i2]);
                    // Require non-collinear triangle
                    if (p_pos[i1] - p_pos[i0]).cross(p_pos[i2] - p_pos[i0]).length() < 1.0 {
                        continue;
                    }
                    for j0 in 0..nf {
                        for j1 in 0..nf {
                            if j1 == j0 || (f_pos[j0].distance(f_pos[j1]) - dp01).abs() > query.max_pair_error_ldu {
                                continue;
                            }
                            for j2 in 0..nf {
                                if j2 == j0
                                    || j2 == j1
                                    || (f_pos[j0].distance(f_pos[j2]) - dp02).abs() > query.max_pair_error_ldu
                                    || (f_pos[j1].distance(f_pos[j2]) - dp12).abs() > query.max_pair_error_ldu
                                {
                                    continue;
                                }
                                let Some((rot, pos)) = fit_rigid_3pts(
                                    [p_pos[i0], p_pos[i1], p_pos[i2]],
                                    [f_pos[j0], f_pos[j1], f_pos[j2]],
                                ) else {
                                    continue;
                                };
                                let pairs = [(i0, j0), (i1, j1), (i2, j2)];
                                let errs: Vec<f32> = pairs
                                    .iter()
                                    .map(|&(pi, fi)| (rot * p_pos[pi] + pos).distance(f_pos[fi]))
                                    .collect();
                                let max_err = errs.iter().copied().fold(0.0f32, f32::max);
                                if max_err > query.max_pair_error_ldu {
                                    continue;
                                }
                                let Some((side_angles, max_side)) = check_cones(rot, &pairs) else {
                                    continue;
                                };
                                let ov = eval_overlap(rot, pos);
                                if ov > query.max_overlap_ldu {
                                    continue;
                                }
                                let (shift, tilt) = pose_delta(rot, pos);
                                solutions.push(BallMountSolution {
                                    kind: "three_ball".to_string(),
                                    rot: mat3_to_row_major(rot),
                                    pos: pos.to_array(),
                                    matched_pairs: pairs.to_vec(),
                                    ball_errors_ldu: errs,
                                    max_ball_error_ldu: max_err,
                                    side_angles_deg: side_angles,
                                    max_side_angle_deg: max_side,
                                    pose_shift_ldu: shift,
                                    pose_tilt_deg: tilt,
                                    max_overlap_ldu: ov,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    // Stage B: 2-ball mounts with 1-DOF roll sweep around the ball-to-ball axis
    if try_two && (query.mode == "two_ball" || solutions.is_empty()) {
        let p_pos: Vec<Vec3> = query
            .panel_anchors
            .iter()
            .map(|a| Vec3::from_array(a.pos))
            .collect();
        let f_pos: Vec<Vec3> = query
            .frame_sockets
            .iter()
            .map(|s| Vec3::from_array(s.pos))
            .collect();
        let step_deg = query.roll_step_deg.clamp(1.0, 45.0);
        let n_half = (180.0 / step_deg).ceil() as i32;

        for i0 in 0..np {
            for i1 in (i0 + 1)..np {
                let d_p = p_pos[i1] - p_pos[i0];
                let len_p = d_p.length();
                if len_p < 1.0 {
                    continue;
                }
                for j0 in 0..nf {
                    for j1 in 0..nf {
                        if j1 == j0 {
                            continue;
                        }
                        let d_f = f_pos[j1] - f_pos[j0];
                        let len_f = d_f.length();
                        if (len_p - len_f).abs() > query.max_pair_error_ldu || len_f < 1.0 {
                            continue;
                        }
                        // Minimal rotation bringing `target_r * d_p` onto `d_f`
                        let u_cur = (target_r * d_p).normalize();
                        let u_dst = d_f / len_f;
                        let r_align = minimal_rotation_between(u_cur, u_dst) * target_r;
                        let mid_p = 0.5 * (p_pos[i0] + p_pos[i1]);
                        let mid_f = 0.5 * (f_pos[j0] + f_pos[j1]);
                        let pairs = [(i0, j0), (i1, j1)];

                        // Sweep roll around `u_dst` starting from 0 (closest to target_r) outward
                        let mut best_for_pair: Option<BallMountSolution> = None;
                        for k in 0..=n_half {
                            let angles: &[f32] = if k == 0 {
                                &[0.0]
                            } else {
                                &[k as f32 * step_deg, -(k as f32) * step_deg]
                            };
                            for &roll_deg in angles {
                                let rot = rodrigues(u_dst * roll_deg.to_radians()) * r_align;
                                let pos = mid_f - rot * mid_p;
                                let Some((side_angles, max_side)) = check_cones(rot, &pairs) else {
                                    continue;
                                };
                                let ov = eval_overlap(rot, pos);
                                if ov > query.max_overlap_ldu {
                                    continue;
                                }
                                let errs = vec![
                                    (rot * p_pos[i0] + pos).distance(f_pos[j0]),
                                    (rot * p_pos[i1] + pos).distance(f_pos[j1]),
                                ];
                                let max_err = errs[0].max(errs[1]);
                                let (shift, tilt) = pose_delta(rot, pos);
                                best_for_pair = Some(BallMountSolution {
                                    kind: "two_ball".to_string(),
                                    rot: mat3_to_row_major(rot),
                                    pos: pos.to_array(),
                                    matched_pairs: pairs.to_vec(),
                                    ball_errors_ldu: errs,
                                    max_ball_error_ldu: max_err,
                                    side_angles_deg: side_angles,
                                    max_side_angle_deg: max_side,
                                    pose_shift_ldu: shift,
                                    pose_tilt_deg: tilt,
                                    max_overlap_ldu: ov,
                                });
                                break;
                            }
                            if best_for_pair.is_some() {
                                break;
                            }
                        }
                        if let Some(sol) = best_for_pair {
                            solutions.push(sol);
                        }
                    }
                }
            }
        }
    }

    solutions.sort_by(|a, b| {
        let rank_a = a.pose_shift_ldu + 1.5 * a.pose_tilt_deg + 4.0 * a.max_ball_error_ldu;
        let rank_b = b.pose_shift_ldu + 1.5 * b.pose_tilt_deg + 4.0 * b.max_ball_error_ldu;
        (b.kind == "three_ball")
            .cmp(&(a.kind == "three_ball"))
            .then_with(|| rank_a.total_cmp(&rank_b))
    });
    solutions.truncate(query.top.max(1));
    Ok(solutions)
}

/// Exact rigid transform `(R, t)` fitting 3 non-collinear local points `p` onto world points `q`
/// via triangle orthonormal basis alignment followed by exact Kabsch cross-covariance refinement.
fn fit_rigid_3pts(p: [Vec3; 3], q: [Vec3; 3]) -> Option<(Mat3, Vec3)> {
    let pc = (p[0] + p[1] + p[2]) / 3.0;
    let qc = (q[0] + q[1] + q[2]) / 3.0;

    let build_frame = |a: Vec3, b: Vec3, c: Vec3| -> Option<Mat3> {
        let e1 = (b - a).normalize_or_zero();
        let e3 = (b - a).cross(c - a).normalize_or_zero();
        if e1.length_squared() < 0.5 || e3.length_squared() < 0.5 {
            return None;
        }
        let e2 = e3.cross(e1).normalize();
        Some(Mat3::from_cols(e1, e2, e3))
    };
    let fp = build_frame(p[0], p[1], p[2])?;
    let fq = build_frame(q[0], q[1], q[2])?;
    let mut r = fq * fp.transpose();

    // 4 quick Gauss-Newton SO(3) refinement steps minimize exact sum_k ||R(p_k - pc) - (q_k - qc)||^2
    // even when triangle edge lengths have slight (~1-2 LDU) mismatch!
    for _ in 0..4 {
        let mut grad = Vec3::ZERO;
        let mut h = Mat3::ZERO;
        for k in 0..3 {
            let rp = r * (p[k] - pc);
            let dq = q[k] - qc;
            grad += rp.cross(rp - dq);
            let rp2 = rp.length_squared();
            h += Mat3::from_diagonal(Vec3::splat(rp2))
                - Mat3::from_cols(rp * rp.x, rp * rp.y, rp * rp.z);
        }
        let h_reg = h + Mat3::from_diagonal(Vec3::splat(1e-4));
        if h_reg.determinant().abs() < 1e-10 {
            break;
        }
        let dw = h_reg.inverse() * (-grad);
        if dw.length_squared() < 1e-10 {
            break;
        }
        r = rodrigues(dw) * r;
    }
    let t = qc - r * pc;
    Some((r, t))
}

fn minimal_rotation_between(a: Vec3, b: Vec3) -> Mat3 {
    let a = a.normalize();
    let b = b.normalize();
    let c = a.dot(b).clamp(-1.0, 1.0);
    if c > 0.999_999 {
        return Mat3::IDENTITY;
    }
    if c < -0.999_999 {
        let ortho = if a.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        let axis = a.cross(ortho).normalize();
        return rodrigues(axis * std::f32::consts::PI);
    }
    let axis = a.cross(b).normalize();
    rodrigues(axis * c.acos())
}

// ============================================================================
// 4. Swept-motion collision check (`check_sweep`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SweepQuery {
    /// Indices into `model` of the moving sub-assembly (e.g. steering fork + wheel + handlebars).
    pub moving_indices: Vec<usize>,
    /// World point on the hinge/steering pivot axis.
    pub pivot: [f32; 3],
    /// World direction of the rotation axis.
    pub axis: [f32; 3],
    /// Minimum sweep angle in degrees (e.g. -30.0).
    pub angle_min_deg: f32,
    /// Maximum sweep angle in degrees (e.g. +30.0).
    pub angle_max_deg: f32,
    /// Number of angular samples across `[angle_min_deg, angle_max_deg]` (default 25).
    #[serde(default = "default_sweep_steps")]
    pub steps: usize,
    /// Solid-box shrink tolerance matching `check_model` (default 0.35 LDU).
    #[serde(default = "default_tol")]
    pub tolerance_ldu: f32,
}

fn default_sweep_steps() -> usize {
    25
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SweepCollision {
    pub moving_idx: usize,
    pub part_moving: String,
    pub static_idx: usize,
    pub part_static: String,
    pub first_angle_deg: f32,
    pub worst_angle_deg: f32,
    pub max_overlap_ldu: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SweepReport {
    pub clear: bool,
    pub steps_checked: usize,
    /// Widest collision-free angle interval containing 0 degrees (or `angle_min_deg` if 0 is outside range).
    pub safe_min_deg: f32,
    pub safe_max_deg: f32,
    pub worst_overlap_ldu: f32,
    pub worst_angle_deg: f32,
    pub hits: Vec<SweepCollision>,
    pub missing_parts: Vec<String>,
    pub elapsed_ms: f64,
}

/// Sweep `query.moving_indices` around `(pivot, axis)` from `angle_min_deg..=angle_max_deg`
/// and detect collisions against all remaining stationary parts in `model`.
pub fn check_sweep(atlas: &Atlas, model: &[PlacedPart], query: &SweepQuery) -> Result<SweepReport> {
    let t0 = Instant::now();
    let pivot = Vec3::from_array(query.pivot);
    let axis = Vec3::from_array(query.axis);
    if !pivot.is_finite() || !axis.is_finite() || axis.length_squared() < 1e-8 {
        bail!("sweep pivot and axis must be finite with non-zero axis");
    }
    if !query.angle_min_deg.is_finite()
        || !query.angle_max_deg.is_finite()
        || query.angle_min_deg > query.angle_max_deg
    {
        bail!(
            "invalid sweep angle range [{}, {}]",
            query.angle_min_deg,
            query.angle_max_deg
        );
    }
    let axis = axis.normalize();
    let steps = query.steps.clamp(2, 720);

    let mut is_moving = vec![false; model.len()];
    for &idx in &query.moving_indices {
        if idx >= model.len() {
            bail!("moving index {idx} out of bounds for model of {} parts", model.len());
        }
        is_moving[idx] = true;
    }

    let solids: Vec<Option<PlacedSolid>> = model
        .par_iter()
        .map(|p| {
            let boxes = atlas.part_boxes(atlas.part_index(&p.part_id)?);
            PlacedSolid::new(
                boxes,
                row_major_to_mat3(p.rot),
                Vec3::from_array(p.pos),
                query.tolerance_ldu,
            )
        })
        .collect();

    let mut moving: Vec<(usize, PlacedSolid, f32)> = Vec::new();
    let mut statics: Vec<(usize, PlacedSolid)> = Vec::new();
    let mut missing_parts: Vec<String> = Vec::new();

    for (i, (p, sol)) in model.iter().zip(solids).enumerate() {
        let Some(s) = sol else {
            missing_parts.push(p.part_id.clone());
            continue;
        };
        if is_moving[i] {
            // Maximum radius of this solid's corners from `pivot` for fast spherical pruning
            let mut max_r = 0.0f32;
            for cx in [s.min.x, s.max.x] {
                for cy in [s.min.y, s.max.y] {
                    for cz in [s.min.z, s.max.z] {
                        max_r = max_r.max(Vec3::new(cx, cy, cz).distance(pivot));
                    }
                }
            }
            moving.push((i, s, max_r));
        } else {
            statics.push((i, s));
        }
    }
    missing_parts.sort_unstable();
    missing_parts.dedup();

    // Prune stationary parts that are strictly outside the swept sphere of all moving parts
    let max_sweep_r = moving.iter().map(|(_, _, r)| *r).fold(0.0f32, f32::max);
    let candidate_statics: Vec<(usize, &PlacedSolid)> = statics
        .iter()
        .filter(|(_, s)| {
            let clamped = pivot.clamp(s.min, s.max);
            clamped.distance(pivot) <= max_sweep_r + 1.0
        })
        .map(|(i, s)| (*i, s))
        .collect();

    let angles: Vec<f32> = (0..steps)
        .map(|k| {
            let u = (k as f32) / ((steps - 1) as f32);
            query.angle_min_deg + u * (query.angle_max_deg - query.angle_min_deg)
        })
        .collect();

    // Evaluate all sweep steps in parallel
    let step_hits: Vec<(f32, Vec<(usize, usize, f32)>)> = angles
        .par_iter()
        .map(|&ang_deg| {
            let dr = rodrigues(axis * ang_deg.to_radians());
            let mut hits = Vec::new();
            for (mi, ms, _) in &moving {
                let rot_s = ms.rotated_around(dr, pivot);
                for &(si, ss) in &candidate_statics {
                    if rot_s.may_touch(ss, 0.0) {
                        let d = rot_s.overlap(Vec3::ZERO, ss, f32::INFINITY);
                        if d > 0.0 {
                            hits.push((*mi, si, d));
                        }
                    }
                }
            }
            (ang_deg, hits)
        })
        .collect();

    // Compute widest contiguous clear window around reference angle (0 deg if in range, else start)
    let ref_ang = if (query.angle_min_deg..=query.angle_max_deg).contains(&0.0) {
        0.0
    } else {
        query.angle_min_deg
    };
    let ref_step = angles
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (**a - ref_ang).abs().total_cmp(&(**b - ref_ang).abs()))
        .map(|(i, _)| i)
        .unwrap_or(0);

    let (safe_min_deg, safe_max_deg) = if !step_hits[ref_step].1.is_empty() {
        (angles[ref_step], angles[ref_step])
    } else {
        let mut lo_i = ref_step;
        while lo_i > 0 && step_hits[lo_i - 1].1.is_empty() {
            lo_i -= 1;
        }
        let mut hi_i = ref_step;
        while hi_i + 1 < steps && step_hits[hi_i + 1].1.is_empty() {
            hi_i += 1;
        }
        (angles[lo_i], angles[hi_i])
    };

    let mut by_pair: FxHashMap<(usize, usize), SweepCollision> = FxHashMap::default();
    let mut worst_overlap = 0.0f32;
    let mut worst_angle = ref_ang;
    for (ang, hits) in &step_hits {
        for &(mi, si, d) in hits {
            if d > worst_overlap {
                worst_overlap = d;
                worst_angle = *ang;
            }
            by_pair
                .entry((mi, si))
                .and_modify(|e| {
                    if (*ang - ref_ang).abs() < (e.first_angle_deg - ref_ang).abs() {
                        e.first_angle_deg = *ang;
                    }
                    if d > e.max_overlap_ldu {
                        e.max_overlap_ldu = d;
                        e.worst_angle_deg = *ang;
                    }
                })
                .or_insert_with(|| SweepCollision {
                    moving_idx: mi,
                    part_moving: model[mi].part_id.clone(),
                    static_idx: si,
                    part_static: model[si].part_id.clone(),
                    first_angle_deg: *ang,
                    worst_angle_deg: *ang,
                    max_overlap_ldu: d,
                });
        }
    }
    let mut hits: Vec<SweepCollision> = by_pair.into_values().collect();
    hits.sort_by(|a, b| {
        b.max_overlap_ldu
            .total_cmp(&a.max_overlap_ldu)
            .then_with(|| (a.moving_idx, a.static_idx).cmp(&(b.moving_idx, b.static_idx)))
    });

    Ok(SweepReport {
        clear: hits.is_empty(),
        steps_checked: steps,
        safe_min_deg,
        safe_max_deg,
        worst_overlap_ldu: worst_overlap,
        worst_angle_deg: worst_angle,
        hits,
        missing_parts,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

// ============================================================================
// 5. Infinitesimal kinematic rigidity / DOF analysis (`check_mobility`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MobilityQuery {
    /// Part indices fixed to world ground. If empty, automatically grounds the most-connected part
    /// in the largest joint component.
    pub ground_indices: Vec<usize>,
    /// Optional subset of part indices to analyze (empty = entire model).
    pub subset_indices: Vec<usize>,
    /// If true, Technic pins lock spin around their axis; if false (default), pins can rotate like hinges.
    pub friction_pins_rigid: bool,
    pub tolerance_ldu: f32,
}

impl Default for MobilityQuery {
    fn default() -> Self {
        Self {
            ground_indices: Vec::new(),
            subset_indices: Vec::new(),
            friction_pins_rigid: false,
            tolerance_ldu: DEFAULT_TOLERANCE_LDU,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MobilityMode {
    pub mode_index: usize,
    /// `"rotation"`, `"translation"`, or `"mixed"`.
    pub kind: String,
    pub moving_part_count: usize,
    /// Up to 16 part indices moving in this DOF mode.
    pub sample_parts: Vec<usize>,
    /// Dominant unit rotation or translation axis if well-defined.
    pub axis: Option<[f32; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MobilityReport {
    pub analyzed_parts: usize,
    pub contracted_clusters: usize,
    pub ground_indices: Vec<usize>,
    /// Total infinitesimal degrees of freedom (0 = fully rigid structure).
    pub free_dofs: usize,
    /// Number of completely disconnected (unconstrained to ground) floating rigid clusters.
    #[serde(default)]
    pub floating_bodies: usize,
    /// Groups of parts that move as a single rigid body across all free modes (ground body first).
    pub rigid_bodies: Vec<Vec<usize>>,
    /// All analyzed parts that can move relative to ground.
    pub movable_parts: Vec<usize>,
    pub modes: Vec<MobilityMode>,
    pub elapsed_ms: f64,
}

/// Analyze infinitesimal kinematic rigidity and free degrees of freedom of a LEGO model.
///
/// First contracts pairs of clusters connected by rank-6 (fully rigid) joint sets via exact
/// 6x6 Cholesky checks, then computes the exact null space of the remaining global twist constraint
/// matrix using online Householder QR compression + column-pivoted rank-revealing QR in `f64`.
pub fn check_mobility(
    atlas: &Atlas,
    model: &[PlacedPart],
    query: &MobilityQuery,
) -> Result<MobilityReport> {
    let t0 = Instant::now();
    if model.is_empty() {
        return Ok(MobilityReport {
            analyzed_parts: 0,
            contracted_clusters: 0,
            ground_indices: Vec::new(),
            free_dofs: 0,
            floating_bodies: 0,
            rigid_bodies: Vec::new(),
            movable_parts: Vec::new(),
            modes: Vec::new(),
            elapsed_ms: 0.0,
        });
    }

    let analysis = analyze_model(atlas, model, query.tolerance_ldu, false);

    // Filter active parts
    let mut active_flag = vec![false; model.len()];
    if query.subset_indices.is_empty() {
        for (i, p) in model.iter().enumerate() {
            if atlas.part_index(&p.part_id).is_some() {
                active_flag[i] = true;
            }
        }
    } else {
        for &i in &query.subset_indices {
            if i >= model.len() {
                bail!("subset index {i} out of bounds for model of {} parts", model.len());
            }
            if atlas.part_index(&model[i].part_id).is_none() {
                bail!("subset part index {i} (`{}`) is not in the atlas", model[i].part_id);
            }
            active_flag[i] = true;
        }
    }
    let active_parts: Vec<usize> = (0..model.len()).filter(|&i| active_flag[i]).collect();
    if active_parts.is_empty() {
        return Ok(MobilityReport {
            analyzed_parts: 0,
            contracted_clusters: 0,
            ground_indices: Vec::new(),
            free_dofs: 0,
            floating_bodies: 0,
            rigid_bodies: Vec::new(),
            movable_parts: Vec::new(),
            modes: Vec::new(),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    // Active joints
    let active_joints: Vec<_> = analysis
        .kin_joints
        .iter()
        .copied()
        .filter(|kj| active_flag[kj.part_a] && active_flag[kj.part_b] && kj.part_a != kj.part_b)
        .collect();

    // Determine ground parts
    let ground_indices: Vec<usize> = if !query.ground_indices.is_empty() {
        for &g in &query.ground_indices {
            if g >= model.len() || !active_flag[g] {
                bail!("ground index {g} is not in the analyzed model");
            }
        }
        let mut g = query.ground_indices.clone();
        g.sort_unstable();
        g.dedup();
        g
    } else {
        // Pick the highest-degree part INSIDE the largest connected joint component
        let mut adj: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        let mut deg = vec![0usize; model.len()];
        for kj in &active_joints {
            adj.entry(kj.part_a).or_default().push(kj.part_b);
            adj.entry(kj.part_b).or_default().push(kj.part_a);
            deg[kj.part_a] += 1;
            deg[kj.part_b] += 1;
        }
        let mut seen = vec![false; model.len()];
        let mut best_comp: Vec<usize> = Vec::new();
        for &start in &active_parts {
            if seen[start] {
                continue;
            }
            seen[start] = true;
            let mut comp = vec![start];
            let mut st = vec![start];
            while let Some(u) = st.pop() {
                if let Some(nbs) = adj.get(&u) {
                    for &v in nbs {
                        if !seen[v] {
                            seen[v] = true;
                            comp.push(v);
                            st.push(v);
                        }
                    }
                }
            }
            if comp.len() > best_comp.len() {
                best_comp = comp;
            }
        }
        let best = best_comp
            .into_iter()
            .max_by_key(|&i| (deg[i], std::cmp::Reverse(i)))
            .unwrap();
        vec![best]
    };

    // Map global part index -> local 0..n_active
    let mut part_to_local = vec![usize::MAX; model.len()];
    for (li, &pi) in active_parts.iter().enumerate() {
        part_to_local[pi] = li;
    }
    let n_active = active_parts.len();
    let part_centers: Vec<DVec3> = active_parts
        .iter()
        .map(|&pi| {
            let p = &model[pi];
            let c_local = atlas
                .part_index(&p.part_id)
                .map(|ai| Vec3::from_array(atlas.parts()[ai].bbox_center()))
                .unwrap_or(Vec3::ZERO);
            let w = row_major_to_mat3(p.rot) * c_local + Vec3::from_array(p.pos);
            w.as_dvec3()
        })
        .collect();

    // Build per-joint relative constraint rows (around world origin for invariance during cluster merging!)
    // Twist of body B around world origin: velocity at point `p` is `v + w x p` (with angular scale L = 100 LDU).
    const L_SCALE: f64 = 100.0;

    // Union-Find for iterative exact rank-6 rigid-cluster contraction
    let mut parent: Vec<usize> = (0..n_active).collect();
    fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    // Pre-merge all explicitly grounded parts into one ground cluster
    let g0_local = part_to_local[ground_indices[0]];
    for &gi in &ground_indices[1..] {
        let ra = uf_find(&mut parent, g0_local);
        let rb = uf_find(&mut parent, part_to_local[gi]);
        if ra != rb {
            parent[rb] = ra;
        }
    }

    // Generate elementary 6-DOF constraint equations `c . (twist_a - twist_b) = 0` in world-origin twist frame
    // Twist vector `u = [v_x, v_y, v_z, L*w_x, L*w_y, L*w_z]`.
    // Velocity at point `p`: `v + (w x p) = v - (p x w)` -> row along unit dir `d`: `[d, (p x d) / L]`!
    // Angular constraint along unit dir `d`: `[0, d]`!
    let mut pair_eqs: Vec<(usize, usize, [f64; 6])> = Vec::with_capacity(active_joints.len() * 5);
    for kj in &active_joints {
        let a = part_to_local[kj.part_a];
        let b = part_to_local[kj.part_b];
        let p = kj.pos.as_dvec3();
        let u = kj.axis.as_dvec3().normalize_or_zero();
        if u.length_squared() < 0.25 {
            continue;
        }
        let ref_v = if u.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
        let e1 = u.cross(ref_v).normalize();
        let e2 = u.cross(e1).normalize();

        let trans_row = |dir: DVec3| -> [f64; 6] {
            let m = p.cross(dir) / L_SCALE;
            [dir.x, dir.y, dir.z, m.x, m.y, m.z]
        };
        let rot_row = |dir: DVec3| -> [f64; 6] { [0.0, 0.0, 0.0, dir.x, dir.y, dir.z] };

        use ConnectorKind::*;
        match (kj.kind_a, kj.kind_b) {
            (Stud, AntiStud) | (AntiStud, Stud) | (Stud, PinHole) => {
                pair_eqs.push((a, b, trans_row(DVec3::X)));
                pair_eqs.push((a, b, trans_row(DVec3::Y)));
                pair_eqs.push((a, b, trans_row(DVec3::Z)));
                pair_eqs.push((a, b, rot_row(e1)));
                pair_eqs.push((a, b, rot_row(e2)));
            }
            (Pin, PinHole) | (PinHole, Pin) => {
                pair_eqs.push((a, b, trans_row(DVec3::X)));
                pair_eqs.push((a, b, trans_row(DVec3::Y)));
                pair_eqs.push((a, b, trans_row(DVec3::Z)));
                pair_eqs.push((a, b, rot_row(e1)));
                pair_eqs.push((a, b, rot_row(e2)));
                if query.friction_pins_rigid {
                    pair_eqs.push((a, b, rot_row(u)));
                }
            }
            (Axle, AxleHole) | (AxleHole, Axle) => {
                pair_eqs.push((a, b, trans_row(e1)));
                pair_eqs.push((a, b, trans_row(e2)));
                pair_eqs.push((a, b, rot_row(DVec3::X)));
                pair_eqs.push((a, b, rot_row(DVec3::Y)));
                pair_eqs.push((a, b, rot_row(DVec3::Z)));
            }
            (Axle, PinHole)
            | (PinHole, Axle)
            | (Bar, BarHole)
            | (BarHole, Bar)
            | (Bar, Stud)
            | (Bar, AxleHole) => {
                pair_eqs.push((a, b, trans_row(e1)));
                pair_eqs.push((a, b, trans_row(e2)));
                pair_eqs.push((a, b, rot_row(e1)));
                pair_eqs.push((a, b, rot_row(e2)));
            }
            (Ball, BallSocket)
            | (BallSocket, Ball)
            | (BallLarge, BallLargeSocket)
            | (BallLargeSocket, BallLarge) => {
                pair_eqs.push((a, b, trans_row(DVec3::X)));
                pair_eqs.push((a, b, trans_row(DVec3::Y)));
                pair_eqs.push((a, b, trans_row(DVec3::Z)));
            }
            (Hinge, Hinge) | (ChainPin, ChainSocket) | (ChainSocket, ChainPin) => {
                pair_eqs.push((a, b, trans_row(DVec3::X)));
                pair_eqs.push((a, b, trans_row(DVec3::Y)));
                pair_eqs.push((a, b, trans_row(DVec3::Z)));
                pair_eqs.push((a, b, rot_row(e1)));
                pair_eqs.push((a, b, rot_row(e2)));
            }
            (WheelRim, Tyre) | (Tyre, WheelRim) => {
                pair_eqs.push((a, b, trans_row(DVec3::X)));
                pair_eqs.push((a, b, trans_row(DVec3::Y)));
                pair_eqs.push((a, b, trans_row(DVec3::Z)));
                pair_eqs.push((a, b, rot_row(DVec3::X)));
                pair_eqs.push((a, b, rot_row(DVec3::Y)));
                pair_eqs.push((a, b, rot_row(DVec3::Z)));
            }
            (Gear, Gear) | (ChainPin, Gear) => {
                // Tangential pitch contact velocity constraint along `u` (tangent vector)
                pair_eqs.push((a, b, trans_row(u)));
            }
            _ => {}
        }
    }

    // Exact structural reduction BEFORE global QR:
    // Stage 1: Fixpoint loop of (a) exact rank-6 Cholesky cluster contraction +
    //          (b) exact coaxial hinge-pin elimination (eliminates Technic pins spinning freely
    //          around one axis while imposing exact direct hinge constraints between the beams
    //          they join, allowing two parallel pins to contract beams into one rigid cluster!).
    // Stage 2: Exact recursive tree-leaf peeling (any ungrounded degree-1 cluster attached to one
    //          neighbor by rank r < 6 contributes exact (6 - r) independent local DOFs without
    //          affecting the remaining closed-loop 2-core).
    // Stage 3: Per-connected-component block-diagonal QR solve (isolated clusters trivially get
    //          6 rigid-body DOFs in O(1); closed loops solve only their own compact component).
    let mut eliminated = vec![false; n_active];
    let mut extra_free_dofs = 0usize;
    let mut extra_rigid_bodies: Vec<Vec<usize>> = Vec::new();
    let mut extra_movable_parts: Vec<usize> = Vec::new();
    let mut extra_modes: Vec<MobilityMode> = Vec::new();

    // Helper: add 5 exact hinge constraint rows between clusters (a, b) along line (p, u)
    let push_hinge_eqs = |eqs: &mut Vec<(usize, usize, [f64; 6])>, a: usize, b: usize, p: DVec3, u: DVec3| {
        let ref_v = if u.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
        let e1 = u.cross(ref_v).normalize();
        let e2 = u.cross(e1).normalize();
        let tr = |dir: DVec3| -> [f64; 6] {
            let m = p.cross(dir) / L_SCALE;
            [dir.x, dir.y, dir.z, m.x, m.y, m.z]
        };
        let rr = |dir: DVec3| -> [f64; 6] { [0.0, 0.0, 0.0, dir.x, dir.y, dir.z] };
        eqs.push((a, b, tr(DVec3::X)));
        eqs.push((a, b, tr(DVec3::Y)));
        eqs.push((a, b, tr(DVec3::Z)));
        eqs.push((a, b, rr(e1)));
        eqs.push((a, b, rr(e2)));
    };

    // Track coaxial hinge pins (single-axis revolute connectors when !friction_pins_rigid)
    let mut pin_axis_info: Vec<Option<(DVec3, DVec3)>> = vec![None; n_active];
    let mut pin_eligible = vec![true; n_active];
    if query.friction_pins_rigid {
        pin_eligible.fill(false);
    } else {
        for kj in &active_joints {
            let a = part_to_local[kj.part_a];
            let b = part_to_local[kj.part_b];
            let is_pin_hinge = matches!(
                (kj.kind_a, kj.kind_b),
                (ConnectorKind::Pin, ConnectorKind::PinHole)
                    | (ConnectorKind::PinHole, ConnectorKind::Pin)
            );
            let p = kj.pos.as_dvec3();
            let u = kj.axis.as_dvec3().normalize_or_zero();
            for &li in &[a, b] {
                if !is_pin_hinge || u.length_squared() < 0.25 {
                    pin_eligible[li] = false;
                } else if pin_eligible[li] {
                    match pin_axis_info[li] {
                        None => pin_axis_info[li] = Some((p, u)),
                        Some((p0, u0)) => {
                            let d = p - p0;
                            let perp2 = (d - d.dot(u0) * u0).length_squared();
                            if u.dot(u0).abs() < 0.995 || perp2 > 1.0 {
                                pin_eligible[li] = false;
                            }
                        }
                    }
                }
            }
        }
        // Only single-part pin bodies (e.g. 2780, 6558, 4274) that act purely as pins (not beams!)
        // Wait: a single-hole beam with 1 pin ALSO satisfies `pin_eligible` — and eliminating a
        // degree-1 hinge body IS ALSO 100% exact if it only sits on that 1 coaxial line!
        // Ground parts are never eliminated.
        for &gi in &ground_indices {
            pin_eligible[part_to_local[gi]] = false;
        }
    }

    loop {
        let mut progress = false;

        // (a) Iterative exact rank-6 pairwise cluster contraction (shifted to a pair-local
        // reference point so merging is 100% translation-invariant even far from the world origin!)
        loop {
            let mut by_cluster_pair: FxHashMap<(usize, usize), Vec<[f64; 6]>> = FxHashMap::default();
            for &(a, b, row) in &pair_eqs {
                let ra = uf_find(&mut parent, a);
                let rb = uf_find(&mut parent, b);
                if ra == rb || eliminated[ra] || eliminated[rb] {
                    continue;
                }
                by_cluster_pair
                    .entry((ra.min(rb), ra.max(rb)))
                    .or_default()
                    .push(row);
            }
            let mut merged_any = false;
            for ((ca, cb), rows) in by_cluster_pair {
                if rows.len() < 6 {
                    continue;
                }
                let p_ref = 0.5 * (part_centers[ca] + part_centers[cb]);
                let mut gram = [[0.0f64; 6]; 6];
                for row in rows {
                    let d = DVec3::new(row[0], row[1], row[2]);
                    let m = DVec3::new(row[3], row[4], row[5]) - p_ref.cross(d) / L_SCALE;
                    let srow = [d.x, d.y, d.z, m.x, m.y, m.z];
                    for i in 0..6 {
                        for j in i..6 {
                            gram[i][j] += srow[i] * srow[j];
                        }
                    }
                }
                for i in 0..6 {
                    for j in 0..i {
                        gram[i][j] = gram[j][i];
                    }
                }
                if is_spd_rank6(&gram, 1e-5) {
                    let ra = uf_find(&mut parent, ca);
                    let rb = uf_find(&mut parent, cb);
                    if ra != rb {
                        parent[rb] = ra;
                        pin_eligible[ra] = false;
                        pin_eligible[rb] = false;
                        merged_any = true;
                        progress = true;
                    }
                }
            }
            if !merged_any {
                break;
            }
        }

        // (b) Exact coaxial pin elimination: any remaining single-part ungrounded coaxial pin
        // cluster bridging neighbors along `(p0, u)` contributes 1 exact local spin DOF and
        // transfers exact 5-constraint hinge equations directly between its neighbors!
        let ground_root_now = uf_find(&mut parent, g0_local);
        let mut neighbors_of: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for &(a, b, _) in &pair_eqs {
            let ra = uf_find(&mut parent, a);
            let rb = uf_find(&mut parent, b);
            if ra == rb || eliminated[ra] || eliminated[rb] {
                continue;
            }
            if pin_eligible[ra] && ra != ground_root_now {
                let list = neighbors_of.entry(ra).or_default();
                if !list.contains(&rb) {
                    list.push(rb);
                }
            }
            if pin_eligible[rb] && rb != ground_root_now {
                let list = neighbors_of.entry(rb).or_default();
                if !list.contains(&ra) {
                    list.push(ra);
                }
            }
        }

        let mut new_hinges: Vec<(usize, usize, [f64; 6])> = Vec::new();
        let mut pin_roots: Vec<usize> = neighbors_of.keys().copied().collect();
        pin_roots.sort_unstable();
        for pin_root in pin_roots {
            let nbs = &neighbors_of[&pin_root];
            // Never eliminate a pin if any of its neighbors was already eliminated in this pass
            // (prevents breaking pin-joiner-pin chains; the next pass handles skipped pins cleanly!).
            if eliminated[pin_root] || nbs.is_empty() || nbs.iter().any(|&nb| eliminated[nb]) {
                continue;
            }
            let Some((p0, u0)) = pin_axis_info[pin_root] else {
                continue;
            };
            eliminated[pin_root] = true;
            progress = true;
            extra_free_dofs += 1;
            let global_pi = active_parts[pin_root];
            extra_movable_parts.push(global_pi);
            extra_rigid_bodies.push(vec![global_pi]);
            extra_modes.push(MobilityMode {
                mode_index: 0,
                kind: "rotation".to_string(),
                moving_part_count: 1,
                sample_parts: vec![global_pi],
                axis: Some(u0.as_vec3().to_array()),
            });
            // Bridge all neighbors with exact direct 5-constraint hinges along (p0, u0)
            let anchor = nbs[0];
            for &other in &nbs[1..] {
                if other != anchor {
                    push_hinge_eqs(&mut new_hinges, anchor, other, p0, u0);
                }
            }
        }
        if !new_hinges.is_empty() {
            pair_eqs.extend(new_hinges);
        }

        if !progress {
            break;
        }
    }

    // Collect surviving clusters (excluding already-eliminated coaxial pins)
    let ground_root = uf_find(&mut parent, g0_local);
    let mut cluster_members: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    for li in 0..n_active {
        let r = uf_find(&mut parent, li);
        if !eliminated[r] {
            cluster_members.entry(r).or_default().push(li);
        }
    }

    // Filter active inter-cluster equations for Stage 2 & Stage 3
    let mut active_eqs: Vec<(usize, usize, [f64; 6])> = Vec::new();
    for &(a, b, row) in &pair_eqs {
        let ra = uf_find(&mut parent, a);
        let rb = uf_find(&mut parent, b);
        if ra != rb && !eliminated[ra] && !eliminated[rb] {
            active_eqs.push((ra, rb, row));
        }
    }

    // Stage 2: Exact recursive tree-leaf peeling!
    // Any ungrounded surviving cluster `L` with edges to ONLY ONE distinct neighbor cluster `P`
    // has block-triangular coupling: removing `L` never alters the rest's null space, and `L`'s
    // own local 6x6 constraint matrix determines its exact (6 - rank) DOFs and mode types/axes!
    loop {
        let mut adj_eqs: FxHashMap<usize, Vec<(usize, [f64; 6])>> = FxHashMap::default();
        for &(ra, rb, row) in &active_eqs {
            if eliminated[ra] || eliminated[rb] {
                continue;
            }
            adj_eqs.entry(ra).or_default().push((rb, row));
            adj_eqs.entry(rb).or_default().push((ra, row));
        }
        let mut peeled_any = false;
        let mut leaf_candidates: Vec<usize> = adj_eqs
            .iter()
            .filter_map(|(&r, list)| {
                if r == ground_root || eliminated[r] || list.is_empty() {
                    return None;
                }
                let first_nb = list[0].0;
                list.iter().all(|&(nb, _)| nb == first_nb).then_some(r)
            })
            .collect();
        leaf_candidates.sort_unstable();

        for leaf in leaf_candidates {
            if eliminated[leaf] {
                continue;
            }
            let Some(list) = adj_eqs.get(&leaf) else {
                continue;
            };
            let nb = list[0].0;
            if eliminated[nb] {
                continue;
            }
            let mem = &cluster_members[&leaf];
            let c_leaf = mem.iter().map(|&li| part_centers[li]).sum::<DVec3>() / (mem.len() as f64);
            let mut local_qr = OnlineQr::new(6);
            for &(_, row) in list {
                let d = DVec3::new(row[0], row[1], row[2]);
                let m = DVec3::new(row[3], row[4], row[5]);
                let ml = m - c_leaf.cross(d) / L_SCALE;
                local_qr.push_sparse_row(&[d.x, d.y, d.z, ml.x, ml.y, ml.z], 0, 5);
            }
            let r6 = local_qr.finish_r();
            let local_null = null_space_from_r(&r6, 6, 1e-5);
            if local_null.is_empty() {
                // Rank-6 leaf merges straight into neighbor (should already be caught, safety net)
                let rn = uf_find(&mut parent, nb);
                parent[leaf] = rn;
                let moved = cluster_members.remove(&leaf).unwrap_or_default();
                cluster_members.entry(rn).or_default().extend(moved);
                for eq in &mut active_eqs {
                    if eq.0 == leaf {
                        eq.0 = rn;
                    }
                    if eq.1 == leaf {
                        eq.1 = rn;
                    }
                }
                peeled_any = true;
                continue;
            }

            eliminated[leaf] = true;
            peeled_any = true;
            extra_free_dofs += local_null.len();
            let mut leaf_parts: Vec<usize> = mem.iter().map(|&li| active_parts[li]).collect();
            leaf_parts.sort_unstable();
            extra_movable_parts.extend(&leaf_parts);
            for z in &local_null {
                let vc = DVec3::new(z[0], z[1], z[2]);
                let lw = DVec3::new(z[3], z[4], z[5]);
                let wn = lw.length();
                let vn = vc.length();
                let (kind, axis) = if wn > 1e-3 && wn >= 0.25 * vn {
                    let k = if vn > 0.25 * wn && vc.dot(lw.normalize()).abs() > 0.2 * vn {
                        "mixed"
                    } else {
                        "rotation"
                    };
                    (k.to_string(), Some(lw.normalize().as_vec3().to_array()))
                } else if vn > 1e-3 {
                    ("translation".to_string(), Some(vc.normalize().as_vec3().to_array()))
                } else {
                    ("mixed".to_string(), None)
                };
                extra_modes.push(MobilityMode {
                    mode_index: 0,
                    kind,
                    moving_part_count: leaf_parts.len(),
                    sample_parts: leaf_parts.iter().copied().take(16).collect(),
                    axis,
                });
            }
            extra_rigid_bodies.push(leaf_parts);
        }

        if !peeled_any {
            break;
        }
        active_eqs.retain(|&(ra, rb, _)| ra != rb && !eliminated[ra] && !eliminated[rb]);
    }

    // Collect remaining ungrounded 2-core + isolated clusters
    let ground_root = uf_find(&mut parent, g0_local);
    let mut remaining_free: Vec<usize> = cluster_members
        .keys()
        .copied()
        .filter(|&r| r != ground_root && !eliminated[r])
        .collect();
    remaining_free.sort_unstable();
    let contracted_clusters = 1 + remaining_free.len() + extra_rigid_bodies.len();

    let mut ground_body: Vec<usize> = cluster_members
        .get(&ground_root)
        .into_iter()
        .flatten()
        .map(|&li| active_parts[li])
        .collect();
    let mut free_bodies: Vec<Vec<usize>> = extra_rigid_bodies;
    let mut movable_parts: Vec<usize> = extra_movable_parts;
    let mut modes: Vec<MobilityMode> = extra_modes;
    let mut total_free_dofs = extra_free_dofs;
    let mut floating_bodies = 0usize;

    // Stage 3: Partition remaining free clusters into connected components (edges into ground
    // anchor a component to ground without merging two independent sub-mechanisms!).
    if !remaining_free.is_empty() {
        let mut comp_adj: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        let mut touches_ground: rustc_hash::FxHashSet<usize> = Default::default();
        let mut eqs_by_root: FxHashMap<usize, Vec<(usize, usize, [f64; 6])>> = FxHashMap::default();
        for &(ra, rb, row) in &active_eqs {
            if ra == ground_root {
                touches_ground.insert(rb);
                eqs_by_root.entry(rb).or_default().push((ra, rb, row));
            } else if rb == ground_root {
                touches_ground.insert(ra);
                eqs_by_root.entry(ra).or_default().push((ra, rb, row));
            } else {
                comp_adj.entry(ra).or_default().push(rb);
                comp_adj.entry(rb).or_default().push(ra);
                eqs_by_root.entry(ra).or_default().push((ra, rb, row));
            }
        }

        let mut visited: rustc_hash::FxHashSet<usize> = Default::default();
        for &start in &remaining_free {
            if !visited.insert(start) {
                continue;
            }
            let mut comp = vec![start];
            let mut stack = vec![start];
            while let Some(u) = stack.pop() {
                if let Some(nbs) = comp_adj.get(&u) {
                    for &v in nbs {
                        if visited.insert(v) {
                            comp.push(v);
                            stack.push(v);
                        }
                    }
                }
            }
            comp.sort_unstable();

            // Fast path: isolated single cluster with zero edges to ground = exact 6 rigid-body DOFs!
            if comp.len() == 1 && !touches_ground.contains(&comp[0]) {
                let mut parts_here: Vec<usize> = cluster_members[&comp[0]]
                    .iter()
                    .map(|&li| active_parts[li])
                    .collect();
                parts_here.sort_unstable();
                total_free_dofs += 6;
                floating_bodies += 1;
                movable_parts.extend(&parts_here);
                for (kind, ax) in [
                    ("translation", [1.0, 0.0, 0.0]),
                    ("translation", [0.0, 1.0, 0.0]),
                    ("translation", [0.0, 0.0, 1.0]),
                    ("rotation", [1.0, 0.0, 0.0]),
                    ("rotation", [0.0, 1.0, 0.0]),
                    ("rotation", [0.0, 0.0, 1.0]),
                ] {
                    modes.push(MobilityMode {
                        mode_index: 0,
                        kind: kind.to_string(),
                        moving_part_count: parts_here.len(),
                        sample_parts: parts_here.iter().copied().take(16).collect(),
                        axis: Some(ax),
                    });
                }
                free_bodies.push(parts_here);
                continue;
            }

            // BFS cluster ordering starting from ground-adjacent clusters keeps the sparse
            // upper-triangular R factor tightly banded for blazing-fast Givens insertion!
            let mut bfs_order: Vec<usize> = Vec::with_capacity(comp.len());
            let mut in_bfs: rustc_hash::FxHashSet<usize> = Default::default();
            let mut queue = std::collections::VecDeque::new();
            for &r in &comp {
                if touches_ground.contains(&r) && in_bfs.insert(r) {
                    queue.push_back(r);
                }
            }
            if queue.is_empty() && in_bfs.insert(comp[0]) {
                queue.push_back(comp[0]);
            }
            while let Some(u) = queue.pop_front() {
                bfs_order.push(u);
                if let Some(nbs) = comp_adj.get(&u) {
                    for &v in nbs {
                        if in_bfs.insert(v) {
                            queue.push_back(v);
                        }
                    }
                }
            }
            for &r in &comp {
                if in_bfs.insert(r) {
                    bfs_order.push(r);
                }
            }
            let comp = bfs_order;

            let n_free = comp.len();
            let n_cols = n_free * 6;
            if n_cols > 3600 {
                bail!(
                    "check_mobility has a single closed-loop component with {n_free} clusters ({n_cols} DOFs > 3600 limit); \
                     pass `subset_indices` to analyze a sub-assembly"
                );
            }

            let mut root_to_free: FxHashMap<usize, usize> = FxHashMap::default();
            for (fi, &r) in comp.iter().enumerate() {
                root_to_free.insert(r, fi);
            }
            let cluster_centroids: Vec<DVec3> = comp
                .iter()
                .map(|r| {
                    let mem = &cluster_members[r];
                    mem.iter().map(|&li| part_centers[li]).sum::<DVec3>() / (mem.len() as f64)
                })
                .collect();

            let mut qr = OnlineQr::new(n_cols);
            let mut row_buf = vec![0.0f64; n_cols];
            for &r in &comp {
                if let Some(eqs) = eqs_by_root.get(&r) {
                    for &(ra, rb, row) in eqs {
                        let d = DVec3::new(row[0], row[1], row[2]);
                        let m = DVec3::new(row[3], row[4], row[5]);
                        let mut lo = n_cols;
                        let mut hi = 0usize;
                        if let Some(&fa) = root_to_free.get(&ra) {
                            let ml = m - cluster_centroids[fa].cross(d) / L_SCALE;
                            let base = fa * 6;
                            row_buf[base] = d.x;
                            row_buf[base + 1] = d.y;
                            row_buf[base + 2] = d.z;
                            row_buf[base + 3] = ml.x;
                            row_buf[base + 4] = ml.y;
                            row_buf[base + 5] = ml.z;
                            lo = lo.min(base);
                            hi = hi.max(base + 5);
                        }
                        if let Some(&fb) = root_to_free.get(&rb) {
                            let ml = m - cluster_centroids[fb].cross(d) / L_SCALE;
                            let base = fb * 6;
                            row_buf[base] = -d.x;
                            row_buf[base + 1] = -d.y;
                            row_buf[base + 2] = -d.z;
                            row_buf[base + 3] = -ml.x;
                            row_buf[base + 4] = -ml.y;
                            row_buf[base + 5] = -ml.z;
                            lo = lo.min(base);
                            hi = hi.max(base + 5);
                        }
                        if lo <= hi {
                            qr.push_sparse_row(&row_buf, lo, hi);
                            row_buf[lo..=hi].fill(0.0);
                        }
                    }
                }
            }

            let r_mat = qr.finish_r();
            let null_basis = null_space_from_r(&r_mat, n_cols, 1e-5);
            total_free_dofs += null_basis.len();

            let world_twists: Vec<Vec<[f64; 6]>> = (0..n_free)
                .map(|fi| {
                    let c = cluster_centroids[fi];
                    null_basis
                        .iter()
                        .map(|z| {
                            let base = fi * 6;
                            let vc = DVec3::new(z[base], z[base + 1], z[base + 2]);
                            let w = DVec3::new(z[base + 3], z[base + 4], z[base + 5]) / L_SCALE;
                            let v0 = vc - w.cross(c);
                            [v0.x, v0.y, v0.z, w.x * L_SCALE, w.y * L_SCALE, w.z * L_SCALE]
                        })
                        .collect()
                })
                .collect();

            let mut comp_bodies: Vec<(usize, Vec<usize>)> = Vec::new();
            for fi in 0..n_free {
                let is_zero = world_twists[fi]
                    .iter()
                    .all(|t| t.iter().all(|v| v.abs() < 1e-4));
                let parts_here: Vec<usize> = cluster_members[&comp[fi]]
                    .iter()
                    .map(|&li| active_parts[li])
                    .collect();
                if is_zero {
                    ground_body.extend(parts_here);
                } else {
                    movable_parts.extend(&parts_here);
                    if let Some((_, members)) = comp_bodies.iter_mut().find(|(rep, _)| {
                        world_twists[*rep].iter().zip(&world_twists[fi]).all(|(a, b)| {
                            (0..6).all(|k| (a[k] - b[k]).abs() < 1e-3)
                        })
                    }) {
                        members.extend(parts_here);
                    } else {
                        comp_bodies.push((fi, parts_here));
                    }
                }
            }
            for (_, mut v) in comp_bodies {
                v.sort_unstable();
                free_bodies.push(v);
            }

            for z in &null_basis {
                let mut mode_parts: Vec<usize> = Vec::new();
                let mut best_w = DVec3::ZERO;
                let mut best_v = DVec3::ZERO;
                let mut max_w = 0.0f64;
                let mut max_v = 0.0f64;
                for fi in 0..n_free {
                    let base = fi * 6;
                    let vc = DVec3::new(z[base], z[base + 1], z[base + 2]);
                    let lw = DVec3::new(z[base + 3], z[base + 4], z[base + 5]);
                    let wn = lw.length();
                    let vn = vc.length();
                    if wn > 1e-3 || vn > 1e-3 {
                        mode_parts.extend(cluster_members[&comp[fi]].iter().map(|&li| active_parts[li]));
                        if wn > max_w {
                            max_w = wn;
                            best_w = lw;
                        }
                        if vn > max_v {
                            max_v = vn;
                            best_v = vc;
                        }
                    }
                }
                mode_parts.sort_unstable();
                let (kind, axis) = if max_w > 1e-3 && max_w >= 0.25 * max_v {
                    let k = if max_v > 0.25 * max_w && best_v.dot(best_w.normalize()).abs() > 0.2 * max_v {
                        "mixed"
                    } else {
                        "rotation"
                    };
                    (k.to_string(), Some(best_w.normalize().as_vec3().to_array()))
                } else if max_v > 1e-3 {
                    ("translation".to_string(), Some(best_v.normalize().as_vec3().to_array()))
                } else {
                    ("mixed".to_string(), None)
                };
                modes.push(MobilityMode {
                    mode_index: 0,
                    kind,
                    moving_part_count: mode_parts.len(),
                    sample_parts: mode_parts.into_iter().take(16).collect(),
                    axis,
                });
            }
        }
    }

    ground_body.sort_unstable();
    movable_parts.sort_unstable();
    let mut rigid_bodies: Vec<Vec<usize>> = Vec::with_capacity(1 + free_bodies.len());
    rigid_bodies.push(ground_body);
    for b in &mut free_bodies {
        b.sort_unstable();
    }
    free_bodies.sort_by_key(|b| (std::cmp::Reverse(b.len()), b.first().copied().unwrap_or(0)));
    rigid_bodies.extend(free_bodies);
    // Present multi-part mechanism modes first (ahead of 1-part pin self-spins)
    modes.sort_by_key(|m| (std::cmp::Reverse(m.moving_part_count), m.sample_parts.first().copied().unwrap_or(0)));
    modes.truncate(16);
    for (idx, m) in modes.iter_mut().enumerate() {
        m.mode_index = idx;
    }

    Ok(MobilityReport {
        analyzed_parts: n_active,
        contracted_clusters,
        ground_indices,
        free_dofs: total_free_dofs,
        floating_bodies,
        rigid_bodies,
        movable_parts,
        modes,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// True if symmetric 6x6 matrix `g` is SPD with all Cholesky diagonal pivots > `eps`.
fn is_spd_rank6(g: &[[f64; 6]; 6], eps: f64) -> bool {
    let mut l = [[0.0f64; 6]; 6];
    let mut max_diag = 0.0f64;
    for i in 0..6 {
        max_diag = max_diag.max(g[i][i]);
    }
    if max_diag <= eps {
        return false;
    }
    let thresh = eps * max_diag.max(1.0);
    for i in 0..6 {
        for j in 0..=i {
            let mut sum = g[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if sum <= thresh || !sum.is_finite() {
                    return false;
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    true
}

/// Sparse-range Givens QR compressor maintaining an `n x n` upper-triangular matrix `R`
/// directly in row-major order. Each incoming sparse constraint row (at most 12 non-zeros)
/// updates only active banded columns via contiguous SIMD-friendly Givens rotations (~100x faster
/// than dense Householder on BFS-ordered LEGO kinematic graphs!).
struct OnlineQr {
    n: usize,
    r: Vec<f64>,
    /// Rightmost non-zero column index `>= k` in row `k` (only valid when `r[k * n + k] != 0.0`).
    r_end: Vec<usize>,
    /// Reusable row buffer for sparse Givens insertion.
    w: Vec<f64>,
}

impl OnlineQr {
    fn new(n: usize) -> Self {
        Self {
            n,
            r: vec![0.0; n * n],
            r_end: vec![0; n],
            w: vec![0.0; n],
        }
    }

    fn push_sparse_row(&mut self, row: &[f64], lo: usize, mut hi: usize) {
        let n = self.n;
        self.w[lo..=hi].copy_from_slice(&row[lo..=hi]);
        let mut k = lo;
        while k <= hi {
            let wk = self.w[k];
            if wk.abs() < 1e-15 {
                self.w[k] = 0.0;
                k += 1;
                continue;
            }
            let rk = self.r[k * n + k];
            if rk == 0.0 {
                // Empty pivot row: drop `w[k..=hi]` straight into `R[k, k..=hi]` with zero rotations!
                self.r[k * n + k..=k * n + hi].copy_from_slice(&self.w[k..=hi]);
                self.r_end[k] = hi;
                self.w[k..=hi].fill(0.0);
                return;
            }
            let hyp = rk.hypot(wk);
            let c = rk / hyp;
            let s = wk / hyp;
            let j_end = self.r_end[k].max(hi);
            let r_row = &mut self.r[k * n..k * n + n];
            r_row[k] = hyp;
            self.w[k] = 0.0;
            // Contiguous row-major Givens update across active band `k+1..=j_end`
            for j in (k + 1)..=j_end {
                let rv = r_row[j];
                let wv = self.w[j];
                r_row[j] = c * rv + s * wv;
                self.w[j] = -s * rv + c * wv;
            }
            self.r_end[k] = j_end;
            hi = j_end;
            k += 1;
        }
        self.w[lo..=hi].fill(0.0);
    }

    fn finish_r(self) -> Vec<f64> {
        self.r
    }
}

/// Column-pivoted Householder QR on an `n x n` row-major matrix `r_in`, stored column-major for
/// contiguous SIMD access + LAPACK `dgeqp3`-style norm downdating + Rayon parallelism on large components.
fn null_space_from_r(r_in: &[f64], n: usize, rel_tol: f64) -> Vec<Vec<f64>> {
    if n == 0 {
        return Vec::new();
    }
    // Transpose into column-major `a[j * n + i] = R[i, j]`
    let mut a = vec![0.0f64; n * n];
    for i in 0..n {
        let src = &r_in[i * n..(i + 1) * n];
        for j in 0..n {
            let v = src[j];
            if v != 0.0 {
                a[j * n + i] = v;
            }
        }
    }
    let mut perm: Vec<usize> = (0..n).collect();
    let mut col_norm2: Vec<f64> = (0..n)
        .map(|j| a[j * n..(j + 1) * n].iter().map(|v| v * v).sum())
        .collect();
    let mut orig_norm2 = col_norm2.clone();

    let mut max_diag = 0.0f64;
    let mut rank = 0usize;

    for k in 0..n {
        let mut best_j = k;
        let mut best_n2 = col_norm2[k];
        for j in (k + 1)..n {
            if col_norm2[j] > best_n2 {
                best_n2 = col_norm2[j];
                best_j = j;
            }
        }
        if best_j != k {
            perm.swap(k, best_j);
            col_norm2.swap(k, best_j);
            orig_norm2.swap(k, best_j);
            let (left, right) = a.split_at_mut(best_j * n);
            left[k * n..(k + 1) * n].swap_with_slice(&mut right[..n]);
        }
        // Exact norm of pivot column from rows k..n
        let norm2: f64 = a[k * n + k..(k + 1) * n].iter().map(|v| v * v).sum();
        let norm = norm2.sqrt();
        if k == 0 {
            max_diag = norm;
        }
        if norm <= rel_tol * max_diag.max(1.0) {
            break;
        }
        rank = k + 1;

        let x0 = a[k * n + k];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;
        let v_norm2 = norm2 - x0 * x0 + v0 * v0;
        if v_norm2 > 1e-28 {
            let inv_beta = 2.0 / v_norm2;
            a[k * n + k] = alpha;
            let (pivot_half, rest) = a.split_at_mut((k + 1) * n);
            let piv_tail = &pivot_half[k * n + k + 1..(k + 1) * n];
            let cn_rest = &mut col_norm2[k + 1..];
            let on_rest = &mut orig_norm2[k + 1..];
            let apply_col = |(col, (cn, on)): (&mut [f64], (&mut f64, &mut f64))| {
                let (col_k, tail) = col[k..].split_first_mut().unwrap();
                if *cn <= 0.0 && *col_k == 0.0 {
                    return;
                }
                let mut dot = v0 * *col_k;
                for (pv, tv) in piv_tail.iter().zip(tail.iter()) {
                    dot += pv * tv;
                }
                if dot != 0.0 {
                    let scale = inv_beta * dot;
                    *col_k -= scale * v0;
                    for (pv, tv) in piv_tail.iter().zip(tail.iter_mut()) {
                        *tv -= scale * pv;
                    }
                }
                // Fast O(1) norm downdate with automatic exact recomputation on severe cancellation
                let downdated = *cn - (*col_k) * (*col_k);
                if downdated <= 1e-4 * *on {
                    let exact: f64 = tail.iter().map(|v| v * v).sum();
                    *cn = exact;
                    *on = exact;
                } else {
                    *cn = downdated;
                }
            };
            if n - (k + 1) >= 96 {
                rest.par_chunks_mut(n)
                    .zip(cn_rest.par_iter_mut().zip(on_rest.par_iter_mut()))
                    .for_each(apply_col);
            } else {
                rest.chunks_mut(n)
                    .zip(cn_rest.iter_mut().zip(on_rest.iter_mut()))
                    .for_each(apply_col);
            }
            pivot_half[k * n + k + 1..(k + 1) * n].fill(0.0);
        }
    }

    let nullity = n - rank;
    if nullity == 0 {
        return Vec::new();
    }

    // Back-substitute `R11 * y = -R12[:, f]` for each free column `f in rank..n` (column-major `a[j*n + i]`)
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(nullity);
    for f in rank..n {
        let mut y = vec![0.0f64; n];
        y[f] = 1.0;
        for i in (0..rank).rev() {
            let mut sum = -a[f * n + i];
            for j in (i + 1)..rank {
                sum -= a[j * n + i] * y[j];
            }
            let diag = a[i * n + i];
            y[i] = if diag.abs() > 1e-14 { sum / diag } else { 0.0 };
        }
        let mut z = vec![0.0f64; n];
        for (p_idx, &orig_col) in perm.iter().enumerate() {
            z[orig_col] = y[p_idx];
        }
        // Modified Gram-Schmidt orthonormalization
        for prev in &basis {
            let dot: f64 = z.iter().zip(prev).map(|(u, v)| u * v).sum();
            for (u, v) in z.iter_mut().zip(prev) {
                *u -= dot * v;
            }
        }
        let nrm = z.iter().map(|v| v * v).sum::<f64>().sqrt();
        if nrm > 1e-12 {
            for v in &mut z {
                *v /= nrm;
            }
            basis.push(z);
        }
    }
    basis
}
