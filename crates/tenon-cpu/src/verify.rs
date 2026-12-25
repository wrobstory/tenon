//! Clean-room static collision and directional 1:1 connector verification (<5 ms).
//!
//! Uses stud-excluded clipped collision sub-boxes (eliminating false 3.3 LDU stud overlaps
//! on stacked bricks!), relative-frame SAT caching per part pair, and directional one-to-one
//! connector mating (e.g. `Stud` -Y mates with `AntiStud` +Y on the stud grid).

use tenon_atlas::Atlas;
use tenon_core::row_major_to_mat3;
use tenon_ldraw::{ConnectorKind, PlacedPart};
use glam::{Mat3, Vec3};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollisionPair {
    pub idx_a: usize,
    pub part_a: String,
    pub idx_b: usize,
    pub part_b: String,
    pub min_overlap_ldu: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldConnector {
    pub part_index: usize,
    pub part_id: String,
    pub kind: ConnectorKind,
    pub pos: [f32; 3],
    pub axis: [f32; 3],
    pub mated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCheckReport {
    pub parts_checked: usize,
    pub missing_from_atlas: usize,
    pub collision_count: usize,
    pub mated_connectors: usize,
    pub open_connectors: usize,
    pub elapsed_ms: f64,
    pub collisions: Vec<CollisionPair>,
    pub open_sockets: Vec<WorldConnector>,
}

#[derive(Clone, Copy)]
struct WorldObb {
    center: Vec3,
    axes: [Vec3; 3],
    half: Vec3,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

impl WorldObb {
    fn from_local(min: Vec3, max: Vec3, rot: Mat3, pos: Vec3, shrink: f32) -> Option<Self> {
        let orig_half = 0.5 * (max - min);
        if orig_half.x <= 0.05 && orig_half.y <= 0.05 && orig_half.z <= 0.05 {
            return None;
        }
        // Preserve thin parts by clamping shrunk half-extent to at least 0.05 LDU
        let half = (orig_half - Vec3::splat(shrink)).max(Vec3::splat(0.05).min(orig_half));
        let local_c = 0.5 * (min + max);
        let center = rot * local_c + pos;
        let axes = [rot.x_axis, rot.y_axis, rot.z_axis];
        let ext = Vec3::new(
            axes[0].x.abs() * half.x + axes[1].x.abs() * half.y + axes[2].x.abs() * half.z,
            axes[0].y.abs() * half.x + axes[1].y.abs() * half.y + axes[2].y.abs() * half.z,
            axes[0].z.abs() * half.x + axes[1].z.abs() * half.y + axes[2].z.abs() * half.z,
        );
        Some(Self {
            center,
            axes,
            half,
            aabb_min: center - ext,
            aabb_max: center + ext,
        })
    }
}

struct InternalConnector {
    part_index: usize,
    kind: ConnectorKind,
    pos: Vec3,
    axis: Vec3,
    mated: bool,
}

/// Check a placed LEGO model for static overlaps (with `tolerance_ldu` shrink for LEGO clutch)
/// and classify directional 1:1 mated vs open clean-room connectors.
pub fn check_model(atlas: &Atlas, model: &[PlacedPart], tolerance_ldu: f32) -> ModelCheckReport {
    let t0 = Instant::now();

    let mut part_obbs: Vec<(Vec3, Vec3, Mat3, Vec<WorldObb>)> = Vec::with_capacity(model.len());
    let mut conns: Vec<InternalConnector> = Vec::new();
    let mut missing = 0usize;

    for (pi, placed) in model.iter().enumerate() {
        let rot = row_major_to_mat3(placed.rot);
        let pos = Vec3::from_array(placed.pos);
        let Some(aidx) = atlas.part_index(&placed.part_id) else {
            missing += 1;
            part_obbs.push((Vec3::ZERO, Vec3::ZERO, rot, Vec::new()));
            continue;
        };

        let mut obbs = Vec::new();
        let mut wmin = Vec3::splat(f32::INFINITY);
        let mut wmax = Vec3::splat(f32::NEG_INFINITY);
        for b in atlas.part_boxes(aidx) {
            if let Some(obb) = WorldObb::from_local(
                Vec3::from_array(b.min),
                Vec3::from_array(b.max),
                rot,
                pos,
                tolerance_ldu,
            ) {
                wmin = wmin.min(obb.aabb_min);
                wmax = wmax.max(obb.aabb_max);
                obbs.push(obb);
            }
        }
        part_obbs.push((wmin, wmax, rot, obbs));

        for c in atlas.part_connectors(aidx) {
            let Some(kind) = ConnectorKind::from_u32(c.kind) else {
                continue;
            };
            let wpos = rot * Vec3::from_array(c.pos) + pos;
            let waxis = (rot * Vec3::from_array(c.axis)).normalize_or_zero();
            conns.push(InternalConnector {
                part_index: pi,
                kind,
                pos: wpos,
                axis: waxis,
                mated: false,
            });
        }
    }

    // Sweep-and-prune along X (zero hash-set allocations, O(N log N + K)!)
    let mut order: Vec<usize> = (0..model.len())
        .filter(|&i| !part_obbs[i].3.is_empty())
        .collect();
    order.sort_unstable_by(|&a, &b| part_obbs[a].0.x.total_cmp(&part_obbs[b].0.x));

    let mut collisions = Vec::new();
    for oi in 0..order.len() {
        let a = order[oi];
        let (min_a, max_a, rot_a, obbs_a) = &part_obbs[a];
        for &b in &order[oi + 1..] {
            let (min_b, max_b, rot_b, obbs_b) = &part_obbs[b];
            if min_b.x > max_a.x {
                break;
            }
            if min_a.y > max_b.y || max_a.y < min_b.y || min_a.z > max_b.z || max_a.z < min_b.z {
                continue;
            }
            // Precompute relative rotation matrix R = A^T * B once per part pair!
            let rel_r = rot_a.transpose() * *rot_b;
            let abs_r = Mat3::from_cols(
                rel_r.x_axis.abs() + Vec3::splat(1e-5),
                rel_r.y_axis.abs() + Vec3::splat(1e-5),
                rel_r.z_axis.abs() + Vec3::splat(1e-5),
            );
            let mut max_pen = 0.0f32;
            for oa in obbs_a {
                for ob in obbs_b {
                    if aabb_overlap(oa.aabb_min, oa.aabb_max, ob.aabb_min, ob.aabb_max) {
                        if let Some(pen) = obb_sat_fast(oa, ob, rel_r, abs_r) {
                            if pen > max_pen {
                                max_pen = pen;
                            }
                        }
                    }
                }
            }
            if max_pen > 0.0 {
                let (ia, ib) = if a < b { (a, b) } else { (b, a) };
                collisions.push(CollisionPair {
                    idx_a: ia,
                    part_a: model[ia].part_id.clone(),
                    idx_b: ib,
                    part_b: model[ib].part_id.clone(),
                    min_overlap_ldu: max_pen,
                });
            }
        }
    }

    // Spatial-hash 1:1 directional connector mating (8-LDU buckets)
    let ccell = 8.0f32;
    let inv_ccell = 1.0 / ccell;
    let mut cgrid: FxHashMap<(i32, i32, i32), Vec<usize>> = FxHashMap::default();
    for (i, c) in conns.iter().enumerate() {
        let key = (
            (c.pos.x * inv_ccell).floor() as i32,
            (c.pos.y * inv_ccell).floor() as i32,
            (c.pos.z * inv_ccell).floor() as i32,
        );
        cgrid.entry(key).or_default().push(i);
    }

    let mut mated_pairs = 0usize;
    let n_conns = conns.len();
    for i in 0..n_conns {
        if conns[i].mated {
            continue;
        }
        let pi = conns[i].pos;
        let ai = conns[i].axis;
        let ki = conns[i].kind;
        let part_i = conns[i].part_index;
        let bx = (pi.x * inv_ccell).floor() as i32;
        let by = (pi.y * inv_ccell).floor() as i32;
        let bz = (pi.z * inv_ccell).floor() as i32;

        let mut best_j: Option<(f32, usize)> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(bucket) = cgrid.get(&(bx + dx, by + dy, bz + dz)) else {
                        continue;
                    };
                    for &j in bucket {
                        if j <= i || conns[j].mated || conns[j].part_index == part_i {
                            continue;
                        }
                        if !connectors_mate_physically(ki, ai, conns[j].kind, conns[j].axis) {
                            continue;
                        }
                        // Separate axial and radial tolerances (2.5 LDU lateral, 5.0 LDU axial)
                        let dv = conns[j].pos - pi;
                        let axial = dv.dot(ai).abs();
                        let radial2 = (dv.length_squared() - axial * axial).max(0.0);
                        if axial <= 5.0 && radial2 <= 2.5 * 2.5 {
                            let d2 = dv.length_squared();
                            if best_j.is_none_or(|(bd, _)| d2 < bd) {
                                best_j = Some((d2, j));
                            }
                        }
                    }
                }
            }
        }

        if let Some((_, j)) = best_j {
            conns[i].mated = true;
            conns[j].mated = true;
            mated_pairs += 1;
        }
    }

    let mated_connectors = mated_pairs * 2;
    let open_sockets: Vec<WorldConnector> = conns
        .into_iter()
        .filter(|c| !c.mated)
        .map(|c| WorldConnector {
            part_index: c.part_index,
            part_id: model[c.part_index].part_id.clone(),
            kind: c.kind,
            pos: c.pos.to_array(),
            axis: c.axis.to_array(),
            mated: false,
        })
        .collect();
    let open_connectors = open_sockets.len();

    ModelCheckReport {
        parts_checked: model.len(),
        missing_from_atlas: missing,
        collision_count: collisions.len(),
        mated_connectors,
        open_connectors,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        collisions,
        open_sockets,
    }
}

/// Physical directional connector compatibility:
/// - `Stud` (-Y) mates with `AntiStud` (+Y) or `PinHole` when axes are antiparallel (`dot < -0.96`)
/// - `Axle` mates with `AxleHole` when axes are collinear (`|dot| > 0.96`)
/// - Two empty `PinHole`s do NOT mate without a pin!
#[inline]
fn connectors_mate_physically(a: ConnectorKind, ax_a: Vec3, b: ConnectorKind, ax_b: Vec3) -> bool {
    use ConnectorKind::*;
    let d = ax_a.dot(ax_b);
    match (a, b) {
        (Stud, AntiStud) | (AntiStud, Stud) => d < -0.96,
        (Stud, PinHole) | (PinHole, Stud) => d.abs() > 0.96,
        (Axle, AxleHole) | (AxleHole, Axle) => d.abs() > 0.96,
        _ => false,
    }
}

#[inline]
fn aabb_overlap(min_a: Vec3, max_a: Vec3, min_b: Vec3, max_b: Vec3) -> bool {
    min_a.x <= max_b.x
        && max_a.x >= min_b.x
        && min_a.y <= max_b.y
        && max_a.y >= min_b.y
        && min_a.z <= max_b.z
        && max_a.z >= min_b.z
}

/// Relative-frame Gottschalk 15-axis OBB SAT using precomputed `rel_r = A^T * B` and `abs_r`.
fn obb_sat_fast(a: &WorldObb, b: &WorldObb, r: Mat3, ar: Mat3) -> Option<f32> {
    let diff = b.center - a.center;
    let t = Vec3::new(
        diff.dot(a.axes[0]),
        diff.dot(a.axes[1]),
        diff.dot(a.axes[2]),
    );
    let ea = a.half;
    let eb = b.half;
    let mut min_pen = f32::INFINITY;

    // 3 axes of A
    for i in 0..3 {
        let ra = ea[i];
        let rb = eb.x * ar.x_axis[i] + eb.y * ar.y_axis[i] + eb.z * ar.z_axis[i];
        let pen = ra + rb - t[i].abs();
        if pen <= 0.0 {
            return None;
        }
        min_pen = min_pen.min(pen);
    }

    // 3 axes of B
    for j in 0..3 {
        let col = r.col(j);
        let acol = ar.col(j);
        let ra = ea.x * acol.x + ea.y * acol.y + ea.z * acol.z;
        let rb = eb[j];
        let pen = ra + rb - t.dot(col).abs();
        if pen <= 0.0 {
            return None;
        }
        min_pen = min_pen.min(pen);
    }

    // 9 cross-product axes A_i x B_j
    let r_rows = [
        [r.x_axis.x, r.y_axis.x, r.z_axis.x],
        [r.x_axis.y, r.y_axis.y, r.z_axis.y],
        [r.x_axis.z, r.y_axis.z, r.z_axis.z],
    ];
    let ar_rows = [
        [ar.x_axis.x, ar.y_axis.x, ar.z_axis.x],
        [ar.x_axis.y, ar.y_axis.y, ar.z_axis.y],
        [ar.x_axis.z, ar.y_axis.z, ar.z_axis.z],
    ];

    for i in 0..3 {
        let i1 = (i + 1) % 3;
        let i2 = (i + 2) % 3;
        for j in 0..3 {
            let j1 = (j + 1) % 3;
            let j2 = (j + 2) % 3;
            let ra = ea[i1] * ar_rows[i2][j] + ea[i2] * ar_rows[i1][j];
            let rb = eb[j1] * ar_rows[i][j2] + eb[j2] * ar_rows[i][j1];
            let proj = (t[i2] * r_rows[i1][j] - t[i1] * r_rows[i2][j]).abs();
            let raw_pen = ra + rb - proj;
            if raw_pen <= 0.0 {
                return None;
            }
            let axis_len2 = r_rows[i1][j] * r_rows[i1][j] + r_rows[i2][j] * r_rows[i2][j];
            if axis_len2 > 1e-6 {
                min_pen = min_pen.min(raw_pen * axis_len2.sqrt().recip());
            }
        }
    }

    Some(min_pen)
}
