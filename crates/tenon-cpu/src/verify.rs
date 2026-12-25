//! Clean-room static collision and directional 1:1 connector verification .
//!
//! Uses boxes cut from each part's solid volume (`tenon_atlas::solid`), so pins in holes, studs in
//! tubes and curved shells do not count as overlaps, relative-frame SAT caching per part pair, and
//! directional one-to-one connector mating (e.g. `Stud` -Y mates with `AntiStud` +Y on the stud grid).

use tenon_atlas::{Atlas, SolidBox};
use tenon_core::overlap::PlacedSolid;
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

/// An axle in an axle hole whose crosses do not line up.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnedAxle {
    /// Index of the part with the axle, then of the one with the hole.
    pub axle: usize,
    pub hole: usize,
    /// How far one has to turn to fit the other, up to 45.
    pub degrees: f32,
    /// Largest angle between two axle holes on this axle, up to 45. Near 0 it is enough to turn the axle;
    /// otherwise no way of turning it fits, and a part with a hole has to turn.
    pub holes_apart: f32,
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
    /// Parts not checked for overlaps: not in the atlas, or without a solid (see [`Atlas::has_solid`]).
    pub missing_from_atlas: usize,
    /// Their names, each once.
    #[serde(default)]
    pub missing_parts: Vec<String>,
    pub collision_count: usize,
    pub mated_connectors: usize,
    pub open_connectors: usize,
    pub elapsed_ms: f64,
    pub collisions: Vec<CollisionPair>,
    pub open_sockets: Vec<WorldConnector>,
    /// Pairs of parts held together by at least one stud, pin, axle, bar in a clip or hole, tow ball or
    /// click hinge. Not recognized: brick and plate hinges, big ball joints, chain links, tyres on
    /// their rims and gears that only mesh.
    #[serde(default)]
    pub joints: Vec<(usize, usize)>,
    /// Axles that cannot be in their axle hole the way they are turned. They count as `joints`, and the
    /// overlap is only about 1 LDU, so this is where to look for them.
    #[serde(default)]
    pub turned_axles: Vec<TurnedAxle>,
    /// The parts that are in the atlas, in groups connected by `joints`, largest first. One group
    /// means that everything holds together.
    #[serde(default)]
    pub groups: Vec<Vec<usize>>,
}

/// A placed part with its solid boxes, in world space for overlaps and in part coordinates for studs.
struct PlacedBoxes<'a> {
    index: usize,
    solid: PlacedSolid,
    rot: Mat3,
    pos: Vec3,
    boxes: &'a [SolidBox],
}

/// How deep each candidate is inside other parts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverlapReport {
    /// Per candidate: its deepest overlap in LDU, 0 if it is clear.
    pub depths: Vec<f32>,
    /// Names of the parts that could not be checked, each once.
    pub missing_parts: Vec<String>,
}

/// For many candidate placements of a few parts next to the same `fixed` ones: the deepest overlap
/// within each candidate or between it and the fixed parts. Same test as [`check_model`].
pub fn overlap_depths(
    atlas: &Atlas,
    candidates: &[Vec<PlacedPart>],
    fixed: &[PlacedPart],
    tolerance_ldu: f32,
) -> OverlapReport {
    let solids = |parts: &[PlacedPart]| -> Vec<PlacedSolid> {
        parts
            .par_iter()
            .filter_map(|p| {
                let boxes = atlas.part_boxes(atlas.part_index(&p.part_id)?);
                PlacedSolid::new(boxes, row_major_to_mat3(p.rot), Vec3::from_array(p.pos), tolerance_ldu)
            })
            .collect()
    };
    let others = solids(fixed);
    let depths = candidates
        .par_iter()
        .map(|c| {
            let own = solids(c);
            let pairs = own.iter().enumerate().flat_map(|(i, a)| {
                own[i + 1..].iter().chain(&others).map(move |b| (a, b))
            });
            pairs
                .filter(|(a, b)| a.may_touch(b, 0.0))
                .map(|(a, b)| a.overlap(Vec3::ZERO, b, f32::INFINITY))
                .fold(0.0, f32::max)
        })
        .collect();
    let mut missing_parts: Vec<String> = candidates
        .iter()
        .flatten()
        .chain(fixed)
        .filter(|p| !atlas.has_solid(&p.part_id))
        .map(|p| p.part_id.clone())
        .collect();
    missing_parts.sort_unstable();
    missing_parts.dedup();
    OverlapReport { depths, missing_parts }
}

/// An axle can turn a few degrees in its hole, and models are not drawn to the last degree.
const MAX_AXLE_TURN: f32 = 10.0;

struct InternalConnector {
    part_index: usize,
    kind: ConnectorKind,
    pos: Vec3,
    axis: Vec3,
    half_len: f32,
    arm: Vec3,
    mated: bool,
}

/// Check a placed LEGO model for static overlaps (with `tolerance_ldu` shrink for LEGO clutch)
/// and classify directional 1:1 mated vs open clean-room connectors.
pub fn check_model(atlas: &Atlas, model: &[PlacedPart], tolerance_ldu: f32) -> ModelCheckReport {
    let t0 = Instant::now();

    let mut placed_boxes: Vec<PlacedBoxes> = Vec::with_capacity(model.len());
    let mut conns: Vec<InternalConnector> = Vec::new();
    let mut missing: Vec<String> = Vec::new();

    // Large curved parts have tens of thousands of boxes
    let solids: Vec<Option<PlacedSolid>> = model
        .par_iter()
        .map(|p| {
            let boxes = atlas.part_boxes(atlas.part_index(&p.part_id)?);
            PlacedSolid::new(boxes, row_major_to_mat3(p.rot), Vec3::from_array(p.pos), tolerance_ldu)
        })
        .collect();
    for ((pi, placed), solid) in model.iter().enumerate().zip(solids) {
        let rot = row_major_to_mat3(placed.rot);
        let pos = Vec3::from_array(placed.pos);
        let Some(aidx) = atlas.part_index(&placed.part_id) else {
            missing.push(placed.part_id.clone());
            continue;
        };

        let boxes = atlas.part_boxes(aidx);
        if let Some(solid) = solid {
            placed_boxes.push(PlacedBoxes {
                index: pi,
                solid,
                rot,
                pos,
                boxes,
            });
        } else {
            missing.push(placed.part_id.clone());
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
                arm: rot * Vec3::from_array(c.arm),
                mated: false,
            });
        }
    }

    // Sweep-and-prune along X, then look closely only where two parts' bounding boxes meet
    placed_boxes.sort_unstable_by(|a, b| a.solid.min.x.total_cmp(&b.solid.min.x));
    let mut near: Vec<(usize, usize)> = Vec::new();
    for (i, a) in placed_boxes.iter().enumerate() {
        for (j, b) in placed_boxes.iter().enumerate().skip(i + 1) {
            if b.solid.min.x > a.solid.max.x {
                break;
            }
            if a.solid.may_touch(&b.solid, 0.0) {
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
            let depth = a.solid.overlap(Vec3::ZERO, &b.solid, f32::INFINITY);
            (depth > 0.0).then(|| CollisionPair {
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

    // Pins, axles and bars go through any number of holes. Every shaft against every hole:
    // ponytail: quadratic, fine for 5,000 parts; use a grid if models get much bigger
    use ConnectorKind::{Axle, AxleHole, Ball, BallSocket, Bar, BarHole, Hinge, Pin, PinHole, Stud};
    let of = |wanted: &dyn Fn(ConnectorKind) -> bool| -> Vec<usize> {
        (0..n_conns).filter(|&i| wanted(conns[i].kind)).collect()
    };
    let holes = of(&|k| matches!(k, AxleHole | PinHole));
    let bar_holes = of(&|k| matches!(k, BarHole | Stud | AxleHole));
    let sockets = of(&|k| k == BallSocket);
    let hinges = of(&|k| k == Hinge);
    let fits: Vec<(usize, usize)> = of(&|k| matches!(k, Pin | Axle | Stud | Bar | Ball | Hinge))
        .par_iter()
        .flat_map_iter(|&i| {
            let conns = &conns;
            let (partners, fit): (&[usize], fn(&InternalConnector, &InternalConnector) -> bool) =
                match conns[i].kind {
                    Bar => (&bar_holes, shaft_in_hole),
                    Ball => (&sockets, ball_in_socket),
                    Hinge => (&hinges, hinge_halves_meet),
                    _ => (&holes, shaft_in_hole),
                };
            partners.iter().copied().filter(move |&j| fit(&conns[i], &conns[j])).map(move |j| (i, j))
        })
        .collect();
    // The axle holes on each axle. By part, because a stop or a pin can split its cross in two
    let mut on_axle: FxHashMap<usize, Vec<(usize, usize)>> = FxHashMap::default();
    for &(i, j) in &fits {
        if (conns[i].kind, conns[j].kind) == (Axle, AxleHole) {
            on_axle.entry(conns[i].part_index).or_default().push((i, j));
        }
    }
    let mut turned_axles = Vec::new();
    for (i, j) in fits {
        if (conns[i].kind, conns[j].kind) == (Axle, AxleHole) {
            let degrees = cross_angle(conns[i].arm, conns[j].arm);
            let (axle, hole) = (conns[i].part_index, conns[j].part_index);
            let holes: Vec<Vec3> = on_axle[&axle]
                .iter()
                .filter(|(k, _)| conns[*k].axis.dot(conns[i].axis).abs() > 0.95)
                .map(|&(_, h)| conns[h].arm)
                .collect();
            let holes_apart = holes
                .iter()
                .flat_map(|a| holes.iter().map(|b| cross_angle(*a, *b)))
                .fold(0.0, f32::max);
            // An axle drawn halfway between two holes that disagree is only half as far off
            if degrees > if holes_apart > MAX_AXLE_TURN { 0.5 * MAX_AXLE_TURN } else { MAX_AXLE_TURN } {
                turned_axles.push(TurnedAxle { axle, hole, degrees, holes_apart });
            }
        }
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
    let groups = connected_groups(
        (0..model.len()).filter(|&i| atlas.part_index(&model[i].part_id).is_some()),
        &joints,
    );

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
        turned_axles,
        groups,
    }
}

/// The parts in groups connected by `joints` (sorted pairs, smaller index first), largest first.
fn connected_groups(parts: impl Iterator<Item = usize>, joints: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let mut parent: FxHashMap<usize, usize> = parts.map(|i| (i, i)).collect();
    fn root(parent: &mut FxHashMap<usize, usize>, mut i: usize) -> usize {
        while parent[&i] != i {
            let up = parent[&parent[&i]];
            parent.insert(i, up);
            i = up;
        }
        i
    }
    for &(a, b) in joints {
        let (a, b) = (root(&mut parent, a), root(&mut parent, b));
        parent.insert(a.max(b), a.min(b));
    }
    let mut members: Vec<usize> = parent.keys().copied().collect();
    members.sort_unstable();
    let mut groups: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    for i in members {
        groups.entry(root(&mut parent, i)).or_default().push(i);
    }
    let mut groups: Vec<Vec<usize>> = groups.into_values().collect();
    groups.sort_unstable_by_key(|g| (std::cmp::Reverse(g.len()), g[0]));
    groups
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
/// A stud fills the last 4 LDU of a pin hole. A bar goes into a clip, a hole of its size, an axle
/// hole or a hollow stud; in a solid stud it is a collision.
#[inline]
fn shaft_in_hole(shaft: &InternalConnector, hole: &InternalConnector) -> bool {
    use ConnectorKind::*;
    let deep = match (shaft.kind, hole.kind) {
        (Pin, PinHole) | (Axle, AxleHole) | (Axle, PinHole) | (Bar, AxleHole) => 4.0,
        (Stud, PinHole) | (Bar, BarHole) | (Bar, Stud) => 3.0,
        _ => return false,
    };
    // The middle of a stud is 2 LDU above its clutch plane
    let span = |c: &InternalConnector| match c.kind {
        Stud => (c.pos + 2.0 * c.axis, 2.0),
        _ => (c.pos, c.half_len),
    };
    let ((pos, half_len), (hole_pos, hole_half_len)) = (span(shaft), span(hole));
    if shaft.part_index == hole.part_index || shaft.axis.dot(hole.axis).abs() < 0.99 {
        return false;
    }
    let d = hole_pos - pos;
    let along = d.dot(shaft.axis);
    let shared =
        (half_len + hole_half_len - along.abs()).min(2.0 * half_len).min(2.0 * hole_half_len);
    shared >= deep && (d - along * shaft.axis).length_squared() <= 1.5 * 1.5
}

/// Angle between two crosses on the same axis, in degrees, 0 to 45.
fn cross_angle(a: Vec3, b: Vec3) -> f32 {
    let angle = a.dot(b).abs().min(1.0).acos().to_degrees();
    angle.min(90.0 - angle)
}

/// The center of the ball is on the axis of the socket, turned any way.
fn ball_in_socket(ball: &InternalConnector, socket: &InternalConnector) -> bool {
    let d = ball.pos - socket.pos;
    let along = d.dot(socket.axis);
    ball.part_index != socket.part_index
        && along.abs() <= socket.half_len + 0.5
        && (d - along * socket.axis).length_squared() <= 1.5 * 1.5
}

/// The two halves of a click hinge share their center and their axis.
fn hinge_halves_meet(a: &InternalConnector, b: &InternalConnector) -> bool {
    a.part_index != b.part_index
        && a.pos.distance_squared(b.pos) <= 1.5 * 1.5
        && a.axis.dot(b.axis).abs() > 0.99
}

/// The stud points into the part from below, and what is solid close enough to grip it starts at the
/// height of the stud's plate. The lowest point of the whole part does not count: many curved slopes
/// have a step underneath.
fn stud_under_part(stud: &InternalConnector, part: &PlacedBoxes) -> bool {
    let to_part = part.rot.transpose();
    if (to_part * stud.axis).y > -0.96 {
        return false;
    }
    let p = to_part * (stud.pos - part.pos);
    let around = part.boxes.iter().filter(|b| {
        let (lo, hi) = (b.min(), b.max());
        let (dx, dz) = (p.x.clamp(lo.x, hi.x) - p.x, p.z.clamp(lo.z, hi.z) - p.z);
        dx * dx + dz * dz < 7.0 * 7.0
    });
    let bottom = around.map(|b| b.max().y).fold(f32::NEG_INFINITY, f32::max);
    (p.y - bottom).abs() < 0.6
}
