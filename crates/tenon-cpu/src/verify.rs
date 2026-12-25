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
    /// Pairs of parts held together by at least one physical connector joint:
    /// studs/anti-studs, pins, axles, bars/clips, tow balls (8 LDU), large ball joints (12.8 / 22.9 LDU),
    /// click & finger/tilt hinges, meshing gears, chain links & sprockets, and tyres on rims.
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

/// A placed part with its solid boxes, borrowing `PlacedSolid` (zero box-vector cloning!).
struct PlacedBoxes<'a> {
    index: usize,
    solid: &'a PlacedSolid,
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

pub(crate) struct InternalConnector {
    pub(crate) part_index: usize,
    pub(crate) kind: ConnectorKind,
    pub(crate) pos: Vec3,
    pub(crate) axis: Vec3,
    pub(crate) half_len: f32,
    pub(crate) arm: Vec3,
    pub(crate) mated: bool,
}

/// Detailed kinematic joint contact produced during connector mating (shared with `kinematics`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct KinematicJoint {
    pub(crate) part_a: usize,
    pub(crate) part_b: usize,
    pub(crate) kind_a: ConnectorKind,
    pub(crate) kind_b: ConnectorKind,
    pub(crate) pos: Vec3,
    pub(crate) axis: Vec3,
}

pub(crate) struct ModelAnalysis {
    pub(crate) solids: Vec<Option<PlacedSolid>>,
    pub(crate) conns: Vec<InternalConnector>,
    pub(crate) kin_joints: Vec<KinematicJoint>,
    pub(crate) collisions: Vec<CollisionPair>,
    pub(crate) turned_axles: Vec<TurnedAxle>,
    pub(crate) missing: Vec<String>,
}

/// Shared analysis pass used by `check_model`, `free_connectors`, and `check_mobility`.
pub(crate) fn analyze_model(
    atlas: &Atlas,
    model: &[PlacedPart],
    tolerance_ldu: f32,
    compute_collisions: bool,
) -> ModelAnalysis {
    let mut placed_boxes: Vec<PlacedBoxes> = Vec::with_capacity(model.len());
    let mut conns: Vec<InternalConnector> = Vec::new();
    let mut missing: Vec<String> = Vec::new();

    // Large curved parts have tens of thousands of boxes
    let solids_opt: Vec<Option<PlacedSolid>> = model
        .par_iter()
        .map(|p| {
            let boxes = atlas.part_boxes(atlas.part_index(&p.part_id)?);
            PlacedSolid::new(boxes, row_major_to_mat3(p.rot), Vec3::from_array(p.pos), tolerance_ldu)
        })
        .collect();
    for ((pi, placed), solid) in model.iter().enumerate().zip(solids_opt.iter()) {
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
            if a.solid.may_touch(b.solid, 0.0) {
                near.push((i, j));
            }
        }
    }
    let mut collisions: Vec<CollisionPair> = if compute_collisions {
        let mut cols: Vec<CollisionPair> = near
            .par_iter()
            .filter_map(|&(i, j)| {
                let (mut a, mut b) = (&placed_boxes[i], &placed_boxes[j]);
                if a.index > b.index {
                    std::mem::swap(&mut a, &mut b);
                }
                let depth = a.solid.overlap(Vec3::ZERO, b.solid, f32::INFINITY);
                (depth > 0.0).then(|| CollisionPair {
                    idx_a: a.index,
                    part_a: model[a.index].part_id.clone(),
                    idx_b: b.index,
                    part_b: model[b.index].part_id.clone(),
                    min_overlap_ldu: depth,
                })
            })
            .collect();
        cols.sort_unstable_by_key(|c| (c.idx_a, c.idx_b));
        cols
    } else {
        Vec::new()
    };

    // Spatial-hash 1:1 directional connector mating (8-LDU buckets)
    let ccell = 8.0f32;
    let inv_ccell = 1.0 / ccell;
    let mut cgrid: FxHashMap<(i32, i32, i32), Vec<usize>> = FxHashMap::default();
    for (i, c) in conns.iter().enumerate() {
        if matches!(c.kind, ConnectorKind::Stud | ConnectorKind::AntiStud) {
            let key = (
                (c.pos.x * inv_ccell).floor() as i32,
                (c.pos.y * inv_ccell).floor() as i32,
                (c.pos.z * inv_ccell).floor() as i32,
            );
            cgrid.entry(key).or_default().push(i);
        }
    }

    let mut kin_joints: Vec<KinematicJoint> = Vec::new();
    let n_conns = conns.len();
    for i in 0..n_conns {
        if conns[i].mated || !matches!(conns[i].kind, ConnectorKind::Stud | ConnectorKind::AntiStud) {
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
            let mid = 0.5 * (conns[i].pos + conns[j].pos);
            kin_joints.push(KinematicJoint {
                part_a: conns[i].part_index,
                part_b: conns[j].part_index,
                kind_a: conns[i].kind,
                kind_b: conns[j].kind,
                pos: mid,
                axis: conns[i].axis,
            });
        }
    }

    // Spatial-hash multi-way segment & rotational connector matching (pins, axles, bars, balls,
    // big balls, hinges, chains, gears, and tyres on rims).
    use ConnectorKind::{
        Axle, AxleHole, Ball, BallLarge, BallLargeSocket, BallSocket, Bar, BarHole, ChainPin,
        ChainSocket, Gear, Hinge, Pin, PinHole, Stud, Tyre, WheelRim,
    };
    const SCELL: f32 = 24.0;
    let inv_scell = 1.0 / SCELL;
    let conn_bounds = |c: &InternalConnector| -> ([i32; 3], [i32; 3]) {
        let (center, ext) = match c.kind {
            Stud => (c.pos + 2.0 * c.axis, Vec3::splat(4.5)),
            Gear => {
                let r = c.arm.length().max(10.0) + 12.0;
                (c.pos, Vec3::splat(r))
            }
            WheelRim | Tyre => {
                let e = c.axis.abs() * (c.half_len + 4.0) + Vec3::splat(5.0);
                (c.pos, e)
            }
            _ => (c.pos, c.axis.abs() * c.half_len + Vec3::splat(3.5)),
        };
        let lo = ((center - ext) * inv_scell).floor().to_array().map(|v| v as i32);
        let hi = ((center + ext) * inv_scell).floor().to_array().map(|v| v as i32);
        (lo, hi)
    };
    let mut part_has_chain_socket = vec![false; model.len()];
    for c in &conns {
        if c.kind == ChainSocket {
            part_has_chain_socket[c.part_index] = true;
        }
    }
    let mut seg_grid: FxHashMap<(i32, i32, i32), Vec<usize>> = FxHashMap::default();
    for (j, c) in conns.iter().enumerate() {
        if matches!(
            c.kind,
            AxleHole
                | PinHole
                | BarHole
                | Stud
                | BallSocket
                | BallLargeSocket
                | Hinge
                | ChainSocket
                | Gear
                | Tyre
        ) {
            let (lo, hi) = conn_bounds(c);
            for x in lo[0]..=hi[0] {
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        seg_grid.entry((x, y, z)).or_default().push(j);
                    }
                }
            }
        }
    }
    let queries: Vec<usize> = (0..n_conns)
        .filter(|&i| {
            matches!(
                conns[i].kind,
                Pin | Axle | Stud | Bar | Ball | BallLarge | Hinge | ChainPin | Gear | WheelRim
            )
        })
        .collect();
    let fits: Vec<(usize, usize)> = queries
        .par_iter()
        .flat_map_iter(|&i| {
            let c = &conns[i];
            let (lo, hi) = conn_bounds(c);
            let mut seen: Vec<usize> = Vec::new();
            let mut matched: Vec<(usize, usize)> = Vec::new();
            for x in lo[0]..=hi[0] {
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        let Some(bucket) = seg_grid.get(&(x, y, z)) else { continue };
                        for &j in bucket {
                            if j == i || conns[j].part_index == c.part_index {
                                continue;
                            }
                            let ok = match (c.kind, conns[j].kind) {
                                (Bar, BarHole | Stud | AxleHole) => shaft_in_hole(c, &conns[j]),
                                (Pin | Axle | Stud, AxleHole | PinHole) => shaft_in_hole(c, &conns[j]),
                                (Ball, BallSocket) => ball_in_socket(c, &conns[j]),
                                (BallLarge, BallLargeSocket) => ball_large_in_socket(c, &conns[j]),
                                (Hinge, Hinge) => j > i && hinge_halves_meet(c, &conns[j]),
                                (ChainPin, ChainSocket) => chain_pin_in_socket(c, &conns[j]),
                                (ChainPin, Gear) => {
                                    part_has_chain_socket[c.part_index]
                                        && chain_on_gear(c, &conns[j])
                                }
                                (Gear, Gear) => j > i && gears_mesh(c, &conns[j]),
                                (WheelRim, Tyre) => tyre_on_rim(c, &conns[j]),
                                _ => false,
                            };
                            if ok && !seen.contains(&j) {
                                seen.push(j);
                                matched.push((i, j));
                            }
                        }
                    }
                }
            }
            matched
        })
        .collect();
    let mut tooth_mesh_pairs: rustc_hash::FxHashSet<(usize, usize)> = Default::default();
    let mut chain_snap_pairs: rustc_hash::FxHashSet<(usize, usize)> = Default::default();
    for &(i, j) in &fits {
        let a = conns[i].part_index.min(conns[j].part_index);
        let b = conns[i].part_index.max(conns[j].part_index);
        match (conns[i].kind, conns[j].kind) {
            (ChainPin, Gear) | (Gear, Gear) => {
                tooth_mesh_pairs.insert((a, b));
            }
            (ChainPin, ChainSocket) => {
                chain_snap_pairs.insert((a, b));
            }
            _ => {}
        }
    }
    if compute_collisions && (!tooth_mesh_pairs.is_empty() || !chain_snap_pairs.is_empty()) {
        collisions.retain(|c| {
            let pair = (c.idx_a, c.idx_b);
            !(tooth_mesh_pairs.contains(&pair) && c.min_overlap_ldu <= 2.5)
                && !(chain_snap_pairs.contains(&pair) && c.min_overlap_ldu <= 1.0)
        });
    }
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
                .filter(|(k, _)| {
                    if conns[*k].axis.dot(conns[i].axis).abs() <= 0.95 {
                        return false;
                    }
                    let d = conns[*k].pos - conns[i].pos;
                    let along = d.dot(conns[i].axis);
                    (d - along * conns[i].axis).length_squared() <= 2.25
                })
                .map(|&(_, h)| conns[h].arm)
                .collect();
            let holes_apart = holes
                .iter()
                .flat_map(|a| holes.iter().map(|b| cross_angle(*a, *b)))
                .fold(0.0, f32::max);
            if degrees > if holes_apart > MAX_AXLE_TURN { 0.5 * MAX_AXLE_TURN } else { MAX_AXLE_TURN } {
                turned_axles.push(TurnedAxle { axle, hole, degrees, holes_apart });
            }
        }
        conns[i].mated = true;
        conns[j].mated = true;
        // Contact anchor for kinematics: midpoint of shared overlap segment for shafts/holes,
        // pitch contact point for meshing gears, else center of the connector.
        let contact_pos = match (conns[i].kind, conns[j].kind) {
            (Gear, Gear) => {
                let ra = conns[i].arm.length();
                let rb = conns[j].arm.length();
                let sum = (ra + rb).max(1.0);
                conns[i].pos.lerp(conns[j].pos, ra / sum)
            }
            (Pin | Axle | Bar, PinHole | AxleHole | BarHole) => {
                let axis = conns[i].axis;
                let d = (conns[j].pos - conns[i].pos).dot(axis);
                let lo = (-conns[i].half_len).max(d - conns[j].half_len);
                let hi = conns[i].half_len.min(d + conns[j].half_len);
                conns[i].pos + axis * (0.5 * (lo + hi))
            }
            (Ball | BallLarge, _) => conns[i].pos,
            _ => 0.5 * (conns[i].pos + conns[j].pos),
        };
        let contact_axis = match (conns[i].kind, conns[j].kind) {
            (Gear, Gear) => {
                // Tangent direction at gear pitch mesh
                let d = conns[j].pos - conns[i].pos;
                let rad = (d - d.dot(conns[i].axis) * conns[i].axis).normalize_or_zero();
                conns[i].axis.cross(rad).normalize_or_zero()
            }
            (ChainPin, Gear) => {
                let d = conns[i].pos - conns[j].pos;
                let rad = (d - d.dot(conns[j].axis) * conns[j].axis).normalize_or_zero();
                conns[j].axis.cross(rad).normalize_or_zero()
            }
            _ => conns[i].axis,
        };
        kin_joints.push(KinematicJoint {
            part_a: conns[i].part_index,
            part_b: conns[j].part_index,
            kind_a: conns[i].kind,
            kind_b: conns[j].kind,
            pos: contact_pos,
            axis: contact_axis,
        });
    }

    // Tiles, slopes and small plates have no tubes to infer anti-studs from: look at the solid
    // around each stud that is still open (with fast AABB prefilter and 1:1 mated guard).
    let mut open_studs: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    for (i, c) in conns.iter().enumerate() {
        if c.kind == Stud && !c.mated {
            open_studs.entry(c.part_index).or_default().push(i);
        }
    }
    let mut stud_hits: Vec<(usize, f32, usize, usize)> = near
        .par_iter()
        .flat_map_iter(|&(i, j)| {
            let mut found = Vec::new();
            for (ia, ib) in [(i, j), (j, i)] {
                let (a, b) = (&placed_boxes[ia], &placed_boxes[ib]);
                let Some(studs) = open_studs.get(&a.index) else {
                    continue;
                };
                let bmin = b.solid.min - Vec3::splat(7.5);
                let bmax = b.solid.max + Vec3::splat(7.5);
                for &s in studs {
                    let sp = conns[s].pos;
                    if sp.cmpge(bmin).all()
                        && sp.cmple(bmax).all()
                        && let Some(off) = stud_under_part(&conns[s], b)
                    {
                        found.push((s, off, a.index, b.index));
                    }
                }
            }
            found
        })
        .collect();
    // A stud beside a part touches its wall, but it holds the part that covers it
    stud_hits.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.3.cmp(&b.3)));
    for (s, _, part_a, part_b) in stud_hits {
        if conns[s].mated {
            continue;
        }
        conns[s].mated = true;
        kin_joints.push(KinematicJoint {
            part_a,
            part_b,
            kind_a: Stud,
            kind_b: ConnectorKind::AntiStud,
            pos: conns[s].pos,
            axis: conns[s].axis,
        });
    }
    drop(placed_boxes);

    ModelAnalysis {
        solids: solids_opt,
        conns,
        kin_joints,
        collisions,
        turned_axles,
        missing,
    }
}

/// Check a placed LEGO model for static overlaps (with `tolerance_ldu` shrink for LEGO clutch)
/// and classify directional 1:1 mated vs open clean-room connectors.
pub fn check_model(atlas: &Atlas, model: &[PlacedPart], tolerance_ldu: f32) -> ModelCheckReport {
    let t0 = Instant::now();
    let mut analysis = analyze_model(atlas, model, tolerance_ldu, true);

    let mut joints: Vec<(usize, usize)> = analysis
        .kin_joints
        .iter()
        .map(|kj| (kj.part_a.min(kj.part_b), kj.part_a.max(kj.part_b)))
        .collect();
    joints.sort_unstable();
    joints.dedup();
    let groups = connected_groups(
        (0..model.len()).filter(|&i| atlas.part_index(&model[i].part_id).is_some()),
        &joints,
    );

    let mated_connectors = analysis.conns.iter().filter(|c| c.mated).count();
    let open_sockets: Vec<WorldConnector> = analysis
        .conns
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

    let missing_from_atlas = analysis.missing.len();
    analysis.missing.sort_unstable();
    analysis.missing.dedup();

    ModelCheckReport {
        parts_checked: model.len() - missing_from_atlas,
        missing_from_atlas,
        missing_parts: analysis.missing,
        collision_count: analysis.collisions.len(),
        mated_connectors,
        open_connectors,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        collisions: analysis.collisions,
        open_sockets,
        joints,
        turned_axles: analysis.turned_axles,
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

/// The two halves of a click or finger hinge share their center and their axis.
fn hinge_halves_meet(a: &InternalConnector, b: &InternalConnector) -> bool {
    a.part_index != b.part_index
        && a.pos.distance_squared(b.pos) <= 1.5 * 1.5
        && a.axis.dot(b.axis).abs() > 0.99
}

/// Large Technic / Constraction / Unimog ball in a matching-radius socket.
fn ball_large_in_socket(ball: &InternalConnector, socket: &InternalConnector) -> bool {
    if ball.part_index == socket.part_index {
        return false;
    }
    let rb = ball.arm.length();
    let rs = socket.arm.length();
    let rad_ok = rb < 0.1 || rs < 0.1 || (rb - rs).abs() <= 2.0;
    rad_ok && ball.pos.distance_squared(socket.pos) <= 2.25 * 2.25
}

/// Technic chain link rear pin snapped into the front clip of the next link.
fn chain_pin_in_socket(pin: &InternalConnector, sock: &InternalConnector) -> bool {
    if pin.part_index == sock.part_index || pin.axis.dot(sock.axis).abs() < 0.97 {
        return false;
    }
    let d = sock.pos - pin.pos;
    let along = d.dot(pin.axis);
    let shared = (pin.half_len + sock.half_len - along.abs())
        .min(2.0 * pin.half_len)
        .min(2.0 * sock.half_len);
    shared >= 1.5 && (d - along * pin.axis).length_squared() <= 1.5 * 1.5
}

/// A chain link seated on a gear/sprocket pitch circle.
fn chain_on_gear(pin: &InternalConnector, gear: &InternalConnector) -> bool {
    if pin.part_index == gear.part_index || pin.axis.dot(gear.axis).abs() < 0.95 {
        return false;
    }
    let pitch_r = gear.arm.length();
    if pitch_r < 5.0 {
        return false;
    }
    let d = pin.pos - gear.pos;
    let along = d.dot(gear.axis).abs();
    let radial = (d - d.dot(gear.axis) * gear.axis).length();
    along <= gear.half_len + 4.5 && (radial - pitch_r).abs() <= 4.0
}

/// Two gears meshing either in parallel (spur) or orthogonally (bevel).
fn gears_mesh(a: &InternalConnector, b: &InternalConnector) -> bool {
    if a.part_index == b.part_index {
        return false;
    }
    let ra = a.arm.length();
    let rb = b.arm.length();
    if ra < 5.0 || rb < 5.0 {
        return false;
    }
    let cos = a.axis.dot(b.axis).abs();
    let d = b.pos - a.pos;
    if cos > 0.97 {
        let along = d.dot(a.axis).abs();
        let radial = (d - d.dot(a.axis) * a.axis).length();
        along <= a.half_len + b.half_len + 3.0 && (radial - (ra + rb)).abs() <= 1.8
    } else if cos < 0.15 {
        // 90-degree bevel gear mesh: axes intersect near (ra, rb) offset from centers
        let ta = d.dot(a.axis);
        let tb = -d.dot(b.axis);
        let pa = a.pos + a.axis * ta;
        let pb = b.pos + b.axis * tb;
        pa.distance_squared(pb) <= 2.5 * 2.5
            && (ta.abs() - rb).abs() <= 4.0
            && (tb.abs() - ra).abs() <= 4.0
    } else {
        false
    }
}

/// Coaxial tyre seated on a compatible wheel rim.
fn tyre_on_rim(rim: &InternalConnector, tyre: &InternalConnector) -> bool {
    if rim.part_index == tyre.part_index || rim.axis.dot(tyre.axis).abs() < 0.98 {
        return false;
    }
    let r_rim = rim.arm.length();
    let r_tyre = tyre.arm.length();
    let d = tyre.pos - rim.pos;
    let along = d.dot(rim.axis).abs();
    let radial2 = (d - d.dot(rim.axis) * rim.axis).length_squared();
    radial2 <= 2.5 * 2.5
        && along <= rim.half_len + tyre.half_len + 2.0
        && r_tyre <= r_rim + 4.0
        && r_tyre >= 0.40 * r_rim
}

/// The stud points into the part from below, and solid plastic around it starts at the height of
/// the stud's plate (restricted to the stud's vertical clutch window so adjacent lower lips on
/// stepped slopes/overhangs do not mask the stepped underside). Returns how far (squared) the middle
/// of the stud is from being covered by the part.
fn stud_under_part(stud: &InternalConnector, part: &PlacedBoxes) -> Option<f32> {
    let to_part = part.rot.transpose();
    if (to_part * stud.axis).y > -0.96 {
        return None;
    }
    let p = to_part * (stud.pos - part.pos);
    let mut has_grip = false;
    let mut off = f32::INFINITY;
    for b in part.boxes {
        let (lo, hi) = (b.min(), b.max());
        let (dx, dz) = (p.x.clamp(lo.x, hi.x) - p.x, p.z.clamp(lo.z, hi.z) - p.z);
        let r2 = dx * dx + dz * dz;
        // If solid plastic passes straight down through the stud's core below the clutch plane,
        // the stud is embedded rather than seated under a stepped underside.
        if r2 < 4.5 * 4.5 && lo.y < p.y + 0.6 && hi.y > p.y + 0.6 {
            return None;
        }
        if lo.y < p.y - 0.5 {
            off = off.min(r2);
        }
        if r2 < 7.0 * 7.0 && lo.y < p.y - 0.5 && (p.y - hi.y).abs() < 0.6 {
            has_grip = true;
        }
    }
    has_grip.then_some(off)
}
