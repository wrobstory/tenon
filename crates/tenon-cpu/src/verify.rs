//! Clean-room static collision and directional 1:1 connector verification .
//!
//! Uses boxes cut from each part's solid volume (`tenon_atlas::solid`), so pins in holes, studs in
//! tubes and curved shells do not count as overlaps, relative-frame SAT caching per part pair, and
//! directional one-to-one connector mating (e.g. `Stud` -Y mates with `AntiStud` +Y on the stud grid).

use tenon_atlas::{Atlas, SolidBox};
use tenon_core::row_major_to_mat3;
use tenon_ldraw::{ConnectorKind, PlacedPart};
use glam::{Mat3, Vec3};
use rayon::prelude::*;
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
    pub half_len: f32,
    pub mated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCheckReport {
    pub parts_checked: usize,
    pub missing_from_atlas: usize,
    /// Names of the parts that could not be checked, each once.
    #[serde(default)]
    pub missing_parts: Vec<String>,
    pub collision_count: usize,
    pub mated_connectors: usize,
    pub open_connectors: usize,
    pub elapsed_ms: f64,
    pub collisions: Vec<CollisionPair>,
    pub open_sockets: Vec<WorldConnector>,
    /// Pairs of parts held together by at least one stud, pin or axle. Clips, bars, ball joints and
    /// hinges are not recognized yet, so a part missing here is not necessarily loose.
    #[serde(default)]
    pub joints: Vec<(usize, usize)>,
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
        if !orig_half.is_finite() || orig_half.max_element() <= 0.05 {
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

/// A placed part with its solid boxes, still in part coordinates.
struct PlacedBoxes<'a> {
    index: usize,
    min: Vec3,
    max: Vec3,
    rot: Mat3,
    pos: Vec3,
    boxes: &'a [SolidBox],
}

/// Deepest overlap of the two parts' solid boxes after shrinking each by `shrink`, if any.
fn overlap_depth(a: &PlacedBoxes, b: &PlacedBoxes, shrink: f32) -> Option<f32> {
    let (lo, hi) = (a.min.max(b.min), a.max.min(b.max));
    let in_reach = |p: &PlacedBoxes| -> Vec<WorldObb> {
        p.boxes
            .iter()
            .filter_map(|x| {
                WorldObb::from_local(x.min(), x.max(), p.rot, p.pos, shrink)
            })
            .filter(|o| aabb_overlap(o.aabb_min, o.aabb_max, lo, hi))
            .collect()
    };
    let obbs_a = in_reach(a);
    if obbs_a.is_empty() {
        return None;
    }
    let mut obbs_b = in_reach(b);
    obbs_b.sort_unstable_by(|p, q| p.aabb_min.x.total_cmp(&q.aabb_min.x));
    let widest = obbs_b.iter().map(|o| o.aabb_max.x - o.aabb_min.x).fold(0.0, f32::max);
    // Relative rotation R = A^T * B, once per part pair
    let rel_r = a.rot.transpose() * b.rot;
    let abs_r = Mat3::from_cols(
        rel_r.x_axis.abs() + Vec3::splat(1e-5),
        rel_r.y_axis.abs() + Vec3::splat(1e-5),
        rel_r.z_axis.abs() + Vec3::splat(1e-5),
    );
    let mut depth = 0.0f32;
    for oa in &obbs_a {
        let first = obbs_b.partition_point(|o| o.aabb_min.x < oa.aabb_min.x - widest);
        for ob in &obbs_b[first..] {
            if ob.aabb_min.x > oa.aabb_max.x {
                break;
            }
            if aabb_overlap(oa.aabb_min, oa.aabb_max, ob.aabb_min, ob.aabb_max) {
                if let Some(d) = obb_sat_fast(oa, ob, rel_r, abs_r) {
                    depth = depth.max(d);
                }
            }
        }
    }
    (depth > 0.0).then_some(depth)
}

struct InternalConnector {
    part_index: usize,
    kind: ConnectorKind,
    pos: Vec3,
    axis: Vec3,
    half_len: f32,
    mated: bool,
}

/// Check a placed LEGO model for static overlaps (with `tolerance_ldu` shrink for LEGO clutch)
/// and classify directional 1:1 mated vs open clean-room connectors.
pub fn check_model(atlas: &Atlas, model: &[PlacedPart], tolerance_ldu: f32) -> ModelCheckReport {
    let t0 = Instant::now();

    let mut placed_boxes: Vec<PlacedBoxes> = Vec::with_capacity(model.len());
    let mut conns: Vec<InternalConnector> = Vec::new();
    let mut missing: Vec<String> = Vec::new();

    for (pi, placed) in model.iter().enumerate() {
        let rot = row_major_to_mat3(placed.rot);
        let pos = Vec3::from_array(placed.pos);
        let Some(aidx) = atlas.part_index(&placed.part_id) else {
            missing.push(placed.part_id.clone());
            continue;
        };

        let boxes = atlas.part_boxes(aidx);
        let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for b in boxes {
            lo = lo.min(b.min());
            hi = hi.max(b.max());
        }
        if let Some(o) = WorldObb::from_local(lo, hi, rot, pos, tolerance_ldu) {
            placed_boxes.push(PlacedBoxes {
                index: pi,
                min: o.aabb_min,
                max: o.aabb_max,
                rot,
                pos,
                boxes,
            });
        }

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
                half_len: c.half_len,
                mated: false,
            });
        }
    }

    // Sweep-and-prune along X, then look closely only where two parts' bounding boxes meet
    placed_boxes.sort_unstable_by(|a, b| a.min.x.total_cmp(&b.min.x));
    let mut near: Vec<(usize, usize)> = Vec::new();
    for (i, a) in placed_boxes.iter().enumerate() {
        for (j, b) in placed_boxes.iter().enumerate().skip(i + 1) {
            if b.min.x > a.max.x {
                break;
            }
            if aabb_overlap(a.min, a.max, b.min, b.max) {
                near.push((i, j));
            }
        }
    }
    let mut collisions: Vec<CollisionPair> = near
        .par_iter()
        .filter_map(|&(i, j)| {
            let (mut a, mut b) = (&placed_boxes[i], &placed_boxes[j]);
            if a.index > b.index {
                std::mem::swap(&mut a, &mut b);
            }
            let depth = overlap_depth(a, b, tolerance_ldu)?;
            Some(CollisionPair {
                idx_a: a.index,
                part_a: model[a.index].part_id.clone(),
                idx_b: b.index,
                part_b: model[b.index].part_id.clone(),
                min_overlap_ldu: depth,
            })
        })
        .collect();
    collisions.sort_unstable_by_key(|c| (c.idx_a, c.idx_b));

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

    let mut joints: Vec<(usize, usize)> = Vec::new();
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
            joints.push((conns[i].part_index, conns[j].part_index));
        }
    }

    // Pins and axles go through any number of holes. Every shaft against every hole:
    // ponytail: quadratic, fine for 5,000 parts; use a grid if models get much bigger
    use ConnectorKind::{Axle, AxleHole, Pin, PinHole, Stud};
    let holes: Vec<usize> =
        (0..n_conns).filter(|&i| matches!(conns[i].kind, AxleHole | PinHole)).collect();
    let shafts: Vec<usize> =
        (0..n_conns).filter(|&i| matches!(conns[i].kind, Pin | Axle | Stud)).collect();
    let fits: Vec<(usize, usize)> = shafts
        .par_iter()
        .flat_map_iter(|&i| {
            let conns = &conns;
            let holes = holes.iter().copied();
            holes.filter(move |&j| shaft_in_hole(&conns[i], &conns[j])).map(move |j| (i, j))
        })
        .collect();
    for (i, j) in fits {
        conns[i].mated = true;
        conns[j].mated = true;
        joints.push((conns[i].part_index, conns[j].part_index));
    }
    // Tiles, slopes and small plates have no tubes to infer anti-studs from: look at the solid
    // around each stud that is still open
    let mut open_studs: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    for (i, c) in conns.iter().enumerate() {
        if c.kind == Stud && !c.mated {
            open_studs.entry(c.part_index).or_default().push(i);
        }
    }
    for &(i, j) in &near {
        for (a, b) in [(i, j), (j, i)] {
            let (a, b) = (&placed_boxes[a], &placed_boxes[b]);
            for &s in open_studs.get(&a.index).into_iter().flatten() {
                if stud_under_part(&conns[s], b) {
                    conns[s].mated = true;
                    joints.push((a.index, b.index));
                }
            }
        }
    }
    for (a, b) in &mut joints {
        (*a, *b) = ((*a).min(*b), (*a).max(*b));
    }
    joints.sort_unstable();
    joints.dedup();

    let mated_connectors = conns.iter().filter(|c| c.mated).count();
    let open_sockets: Vec<WorldConnector> = conns
        .into_iter()
        .filter(|c| !c.mated)
        .map(|c| WorldConnector {
            part_index: c.part_index,
            part_id: model[c.part_index].part_id.clone(),
            kind: c.kind,
            pos: c.pos.to_array(),
            axis: c.axis.to_array(),
            half_len: c.half_len,
            mated: false,
        })
        .collect();
    let open_connectors = open_sockets.len();

    let missing_from_atlas = missing.len();
    missing.sort_unstable();
    missing.dedup();

    ModelCheckReport {
        parts_checked: model.len() - missing_from_atlas,
        missing_from_atlas,
        missing_parts: missing,
        collision_count: collisions.len(),
        mated_connectors,
        open_connectors,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        collisions,
        open_sockets,
        joints,
    }
}

/// A stud (-Y) sits in an anti-stud (+Y).
#[inline]
fn connectors_mate_physically(a: ConnectorKind, ax_a: Vec3, b: ConnectorKind, ax_b: Vec3) -> bool {
    use ConnectorKind::*;
    let d = ax_a.dot(ax_b);
    match (a, b) {
        (Stud, AntiStud) | (AntiStud, Stud) => d < -0.96,
        _ => false,
    }
}

/// A pin in a pin hole, or an axle in an axle or pin hole, on one line and at least 4 LDU deep.
/// A stud fills the last 4 LDU of a pin hole.
#[inline]
fn shaft_in_hole(shaft: &InternalConnector, hole: &InternalConnector) -> bool {
    use ConnectorKind::*;
    // The middle of a stud is 2 LDU above its clutch plane
    let (pos, half_len, deep) = match (shaft.kind, hole.kind) {
        (Pin, PinHole) | (Axle, AxleHole) | (Axle, PinHole) => (shaft.pos, shaft.half_len, 4.0),
        (Stud, PinHole) => (shaft.pos + 2.0 * shaft.axis, 2.0, 3.0),
        _ => return false,
    };
    if shaft.part_index == hole.part_index || shaft.axis.dot(hole.axis).abs() < 0.99 {
        return false;
    }
    let d = hole.pos - pos;
    let along = d.dot(shaft.axis);
    let shared = (half_len + hole.half_len - along.abs())
        .min(2.0 * half_len)
        .min(2.0 * hole.half_len);
    shared >= deep && (d - along * shaft.axis).length_squared() <= 1.5 * 1.5
}

/// The stud points into the part from below, at the height of its bottom face, and something solid
/// is close enough to grip it.
fn stud_under_part(stud: &InternalConnector, part: &PlacedBoxes) -> bool {
    let to_part = part.rot.transpose();
    if (to_part * stud.axis).y > -0.96 {
        return false;
    }
    let p = to_part * (stud.pos - part.pos);
    let bottom = part.boxes.iter().map(|b| b.max().y).fold(f32::NEG_INFINITY, f32::max);
    (p.y - bottom).abs() < 0.6
        && part.boxes.iter().any(|b| {
            let (lo, hi) = (b.min(), b.max());
            let (dx, dz) = (p.x.clamp(lo.x, hi.x) - p.x, p.z.clamp(lo.z, hi.z) - p.z);
            hi.y > p.y - 3.0 && dx * dx + dz * dz < 7.0 * 7.0
        })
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
