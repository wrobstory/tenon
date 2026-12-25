//! Do two placed parts overlap? Compares the boxes cut from each part's solid volume, so pins in holes
//! and studs in tubes do not count. Shared by `check_model` and by searches with obstacles.

use glam::{Mat3, Vec3};
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::BTreeMap;
use tenon_atlas::SolidBox;

/// Every box is shrunk by this much (LDU) before comparing: LEGO parts that fit tightly touch.
pub const DEFAULT_TOLERANCE_LDU: f32 = 0.35;

#[derive(Clone, Copy)]
struct WorldBox {
    center: Vec3,
    half: Vec3,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

impl WorldBox {
    fn new(min: Vec3, max: Vec3, rot: Mat3, pos: Vec3, shrink: f32) -> Option<Self> {
        let orig_half = 0.5 * (max - min);
        if !orig_half.is_finite() || orig_half.max_element() <= 0.05 {
            return None;
        }
        // Preserve thin parts by clamping shrunk half-extent to at least 0.05 LDU
        let half = (orig_half - Vec3::splat(shrink)).max(Vec3::splat(0.05).min(orig_half));
        let center = rot * (0.5 * (min + max)) + pos;
        let ext = rot.x_axis.abs() * half.x + rot.y_axis.abs() * half.y + rot.z_axis.abs() * half.z;
        Some(Self { center, half, aabb_min: center - ext, aabb_max: center + ext })
    }
}

/// A place where two parts are close, see [`PlacedSolid::contacts`].
#[derive(Clone, Copy, Debug)]
pub struct Contact {
    pub point: Vec3,
    /// Unit vector from the other part to this one.
    pub normal: Vec3,
    /// Gap along `normal`, negative if they overlap.
    pub dist: f32,
}

/// The solid boxes of one placed part, in world space.
#[derive(Clone)]
pub struct PlacedSolid {
    pub min: Vec3,
    pub max: Vec3,
    rot: Mat3,
    boxes: Vec<WorldBox>,
}

impl PlacedSolid {
    /// `None` if the part has no solid volume.
    pub fn new(boxes: &[SolidBox], rot: Mat3, pos: Vec3, shrink: f32) -> Option<Self> {
        let boxes: Vec<WorldBox> = boxes
            .iter()
            .filter_map(|b| WorldBox::new(b.min(), b.max(), rot, pos, shrink))
            .collect();
        if boxes.is_empty() {
            return None;
        }
        // Compute outer AABB as the exact union of constructed `WorldBox`es so thin edge flanges
        // clamped to `half >= 0.05` are never clipped by an over-shrunk part-level AABB.
        let (mut min, mut max) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for b in &boxes {
            min = min.min(b.aabb_min);
            max = max.max(b.aabb_max);
        }
        Some(Self { min, max, rot, boxes })
    }

    /// Rotate this solid around `pivot` by `delta_rot` without rebuilding from `SolidBox`es.
    pub fn rotated_around(&self, delta_rot: Mat3, pivot: Vec3) -> Self {
        let new_rot = delta_rot * self.rot;
        let rx = new_rot.x_axis.abs();
        let ry = new_rot.y_axis.abs();
        let rz = new_rot.z_axis.abs();
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        let mut out = Vec::with_capacity(self.boxes.len());
        for b in &self.boxes {
            let center = pivot + delta_rot * (b.center - pivot);
            let ext = rx * b.half.x + ry * b.half.y + rz * b.half.z;
            let aabb_min = center - ext;
            let aabb_max = center + ext;
            min = min.min(aabb_min);
            max = max.max(aabb_max);
            out.push(WorldBox { center, half: b.half, aabb_min, aabb_max });
        }
        Self { min, max, rot: new_rot, boxes: out }
    }

    /// True if a capsule/cylinder of `radius` around segment `p0..p1` intersects any solid box.
    pub fn segment_hits(&self, p0: Vec3, p1: Vec3, radius: f32) -> bool {
        let r_vec = Vec3::splat(radius);
        let seg_min = p0.min(p1) - r_vec;
        let seg_max = p0.max(p1) + r_vec;
        if !aabb_overlap(self.min, self.max, seg_min, seg_max) {
            return false;
        }
        let to_local = self.rot.transpose();
        for b in &self.boxes {
            if !aabb_overlap(b.aabb_min, b.aabb_max, seg_min, seg_max) {
                continue;
            }
            let a = to_local * (p0 - b.center);
            let c = to_local * (p1 - b.center);
            let half = b.half + r_vec;
            if segment_hits_aabb(a, c, -half, half) {
                return true;
            }
        }
        false
    }

    /// Do the bounding boxes come within `margin` of each other?
    pub fn may_touch(&self, other: &Self, margin: f32) -> bool {
        let m = Vec3::splat(margin);
        aabb_overlap(self.min - m, self.max + m, other.min, other.max)
    }

    /// Depth of the deepest overlap with `other` once this part has moved by `by`, 0 if they are apart.
    /// Returns early with the first depth above `enough`.
    pub fn overlap(&self, by: Vec3, other: &Self, enough: f32) -> f32 {
        // Relative rotation R = A^T * B, once per part pair
        let rel_r = self.rot.transpose() * other.rot;
        let abs_r = Mat3::from_cols(
            rel_r.x_axis.abs() + Vec3::splat(1e-5),
            rel_r.y_axis.abs() + Vec3::splat(1e-5),
            rel_r.z_axis.abs() + Vec3::splat(1e-5),
        );
        self.deepest_pair(by, other, enough, &|a, b| {
            let d = b.center - (a.center + by);
            let t = Vec3::new(d.dot(self.rot.x_axis), d.dot(self.rot.y_axis), d.dot(self.rot.z_axis));
            obb_sat_fast(t, a.half, b.half, rel_r, abs_r).unwrap_or(0.0)
        })
    }

    /// The cheapest straight way (a shift of this part) out of `other`, where `cost` is the price of
    /// one LDU in a direction; zero if they do not overlap.
    ///
    /// For the part as a whole: a solid is many small boxes, and the shortest way out of each box
    /// alone points anywhere.
    pub fn way_out(&self, other: &Self, cost: impl Fn(Vec3) -> f32 + Sync) -> Vec3 {
        if self.overlap(Vec3::ZERO, other, 0.0) <= 0.0 {
            return Vec3::ZERO;
        }
        let axes = BoxAxes::new(self.rot, other.rot);
        // How far on along `n` to get out of all boxes this part is in after `way`
        let more = |n: Vec3, way: f32| {
            self.deepest_pair(n * way, other, f32::INFINITY, &|a, b| axes.exit(a, b, n * way, n))
        };
        // Along the faces of both parts: direction, price per LDU and the way so far
        let mut ways: Vec<(Vec3, f32, f32)> = axes.dirs[..6]
            .par_iter()
            .flat_map_iter(|&n| [n, -n])
            .map(|n| (n, cost(n).max(1e-3), more(n, 0.0)))
            .collect();
        // Go on along the way that has cost least so far, until one leads into the open
        loop {
            let price = |w: &(Vec3, f32, f32)| w.1 * w.2;
            let w = ways.iter_mut().min_by(|a, b| price(a).total_cmp(&price(b))).unwrap();
            let step = more(w.0, w.2);
            if step <= 0.0 {
                return w.0 * w.2;
            }
            w.2 += step + 1e-3;
        }
    }

    /// Where this part comes within `reach` LDU of `other`: the gap between their closest boxes, at
    /// most one per 10 LDU cell.
    pub fn contacts(&self, other: &Self, reach: f32) -> Vec<Contact> {
        let axes = BoxAxes::new(self.rot, other.rot);
        let mut grown = self.clone();
        let reach3 = Vec3::splat(reach);
        (grown.min, grown.max) = (self.min - reach3, self.max + reach3);
        for b in &mut grown.boxes {
            (b.aabb_min, b.aabb_max) = (b.aabb_min - reach3, b.aabb_max + reach3);
        }
        let near = RefCell::new(BTreeMap::<[i32; 3], Contact>::new());
        grown.deepest_pair(Vec3::ZERO, other, f32::INFINITY, &|a, b| {
            let (dist, normal) = axes.gap(a, b);
            if dist < reach {
                // The middle of where their bounds meet, or of the space between them
                let point = 0.5 * ((a.aabb_min + reach3).max(b.aabb_min) + (a.aabb_max - reach3).min(b.aabb_max));
                let new = Contact { point, normal, dist };
                let mut near = near.borrow_mut();
                let old = near.entry((0.1 * point).floor().as_ivec3().to_array()).or_insert(new);
                if dist < old.dist {
                    *old = new;
                }
            }
            0.0
        });
        near.into_inner().into_values().collect()
    }

    /// Largest `pair` value over the boxes of both parts whose bounds meet once this part has moved
    /// by `by`, 0 if there are none. Returns early with the first value above `enough`.
    fn deepest_pair(
        &self,
        by: Vec3,
        other: &Self,
        enough: f32,
        pair: &impl Fn(&WorldBox, &WorldBox) -> f32,
    ) -> f32 {
        if !aabb_overlap(self.min + by, self.max + by, other.min, other.max) {
            return 0.0;
        }
        // From here on `other` is moved by -by instead
        let (lo, hi) = ((other.min - by).max(self.min), (other.max - by).min(self.max));
        let mut scratch_a: Vec<u32> = Vec::with_capacity(self.boxes.len().min(64));
        for (i, a) in self.boxes.iter().enumerate() {
            if aabb_overlap(a.aabb_min, a.aabb_max, lo, hi) {
                scratch_a.push(i as u32);
            }
        }
        if scratch_a.is_empty() {
            return 0.0;
        }
        let mut scratch_b: Vec<u32> = Vec::with_capacity(other.boxes.len().min(64));
        for (i, b) in other.boxes.iter().enumerate() {
            if aabb_overlap(b.aabb_min - by, b.aabb_max - by, lo, hi) {
                scratch_b.push(i as u32);
            }
        }
        if scratch_b.is_empty() {
            return 0.0;
        }
        let pair = |ai: u32, bi: u32| {
            let a = &self.boxes[ai as usize];
            let b = &other.boxes[bi as usize];
            if !aabb_overlap(a.aabb_min, a.aabb_max, b.aabb_min - by, b.aabb_max - by) {
                return 0.0;
            }
            pair(a, b)
        };
        let a_end = scratch_a.len();
        let b_end = scratch_b.len();
        deepest(
            &self.boxes,
            &other.boxes,
            &mut scratch_a,
            0..a_end,
            &mut scratch_b,
            0..b_end,
            by,
            lo,
            hi,
            enough,
            &pair,
        )
    }
}

/// The 15 axes that can separate a box of one part from a box of another.
struct BoxAxes {
    dirs: [Vec3; 15],
    /// Share of each half extent of the first and of the second part's boxes along each axis.
    halves: [(Vec3, Vec3); 15],
}

impl BoxAxes {
    fn new(a: Mat3, b: Mat3) -> Self {
        // Edges that are parallel give no axis of their own: repeat a face axis
        let edges = |i: usize, j: usize| {
            let c = a.col(i).cross(b.col(j));
            if c.length_squared() > 1e-4 { c.normalize() } else { a.col(i) }
        };
        let dirs: [Vec3; 15] = std::array::from_fn(|k| match k {
            0..3 => a.col(k),
            3..6 => b.col(k - 3),
            _ => edges((k - 6) / 3, (k - 6) % 3),
        });
        let halves = dirs.map(|l| ((a.transpose() * l).abs(), (b.transpose() * l).abs()));
        Self { dirs, halves }
    }

    /// Widest gap between two boxes, negative if they overlap, and the way from `b` to `a` across it.
    fn gap(&self, a: &WorldBox, b: &WorldBox) -> (f32, Vec3) {
        let mut best = (f32::NEG_INFINITY, Vec3::ZERO);
        for (&l, (ha, hb)) in self.dirs.iter().zip(&self.halves) {
            let d = (a.center - b.center).dot(l);
            let gap = d.abs() - a.half.dot(*ha) - b.half.dot(*hb);
            if gap > best.0 {
                best = (gap, l * d.signum());
            }
        }
        best
    }

    /// How far `a`, moved by `by` before, has to go on along `n` to leave `b`, 0 if it is not in it.
    fn exit(&self, a: &WorldBox, b: &WorldBox, by: Vec3, n: Vec3) -> f32 {
        let mut way = f32::INFINITY;
        for (&l, (ha, hb)) in self.dirs.iter().zip(&self.halves) {
            let (d, r, v) = ((a.center + by - b.center).dot(l), a.half.dot(*ha) + b.half.dot(*hb), n.dot(l));
            if d.abs() >= r {
                return 0.0;
            }
            if v.abs() > 1e-5 {
                way = way.min((r - d * v.signum()) / v.abs());
            }
        }
        way
    }
}

/// Largest `pair` depth between the boxes in `scratch_a[a_range]` and `scratch_b[b_range]`
/// (moved by `-by`) that meet in `[lo, hi]`. Uses stack-like reusable index arenas so recursive
/// subdivision performs zero per-node heap allocations.
#[allow(clippy::too_many_arguments)]
fn deepest(
    boxes_a: &[WorldBox],
    boxes_b: &[WorldBox],
    scratch_a: &mut Vec<u32>,
    a_range: std::ops::Range<usize>,
    scratch_b: &mut Vec<u32>,
    b_range: std::ops::Range<usize>,
    by: Vec3,
    lo: Vec3,
    hi: Vec3,
    enough: f32,
    pair: &impl Fn(u32, u32) -> f32,
) -> f32 {
    let a_len = a_range.len();
    let b_len = b_range.len();
    if a_len == 0 || b_len == 0 {
        return 0.0;
    }
    let mut depth = 0.0f32;
    if a_len.min(b_len) > 4 {
        let size = hi - lo;
        let k = (0..3).max_by(|&i, &j| size[i].total_cmp(&size[j])).unwrap();
        let mid = 0.5 * (lo[k] + hi[k]);

        let mut lo_a = 0usize;
        let mut hi_a = 0usize;
        for idx in a_range.clone() {
            let b = &boxes_a[scratch_a[idx] as usize];
            if b.aabb_min[k] <= mid {
                lo_a += 1;
            }
            if b.aabb_max[k] >= mid {
                hi_a += 1;
            }
        }
        let mut lo_b = 0usize;
        let mut hi_b = 0usize;
        for idx in b_range.clone() {
            let b = &boxes_b[scratch_b[idx] as usize];
            if b.aabb_min[k] - by[k] <= mid {
                lo_b += 1;
            }
            if b.aabb_max[k] - by[k] >= mid {
                hi_b += 1;
            }
        }

        if lo_a * lo_b + hi_a * hi_b < a_len * b_len * 19 / 20 {
            let saved_a = scratch_a.len();
            let saved_b = scratch_b.len();

            // Lower half
            if lo_a > 0 && lo_b > 0 {
                let a0 = scratch_a.len();
                for idx in a_range.clone() {
                    let id = scratch_a[idx];
                    if boxes_a[id as usize].aabb_min[k] <= mid {
                        scratch_a.push(id);
                    }
                }
                let a1 = scratch_a.len();
                let b0 = scratch_b.len();
                for idx in b_range.clone() {
                    let id = scratch_b[idx];
                    if boxes_b[id as usize].aabb_min[k] - by[k] <= mid {
                        scratch_b.push(id);
                    }
                }
                let b1 = scratch_b.len();
                let mut child_hi = hi;
                child_hi[k] = mid;
                depth = depth.max(deepest(
                    boxes_a, boxes_b, scratch_a, a0..a1, scratch_b, b0..b1, by, lo, child_hi,
                    enough, pair,
                ));
                scratch_a.truncate(saved_a);
                scratch_b.truncate(saved_b);
            }

            // Upper half
            if depth <= enough && hi_a > 0 && hi_b > 0 {
                let a0 = scratch_a.len();
                for idx in a_range.clone() {
                    let id = scratch_a[idx];
                    if boxes_a[id as usize].aabb_max[k] >= mid {
                        scratch_a.push(id);
                    }
                }
                let a1 = scratch_a.len();
                let b0 = scratch_b.len();
                for idx in b_range.clone() {
                    let id = scratch_b[idx];
                    if boxes_b[id as usize].aabb_max[k] - by[k] >= mid {
                        scratch_b.push(id);
                    }
                }
                let b1 = scratch_b.len();
                let mut child_lo = lo;
                child_lo[k] = mid;
                depth = depth.max(deepest(
                    boxes_a, boxes_b, scratch_a, a0..a1, scratch_b, b0..b1, by, child_lo, hi,
                    enough, pair,
                ));
                scratch_a.truncate(saved_a);
                scratch_b.truncate(saved_b);
            }
            return depth;
        }
    }
    for ai in a_range {
        let a_id = scratch_a[ai];
        for bi in b_range.clone() {
            depth = depth.max(pair(a_id, scratch_b[bi]));
            if depth > enough {
                return depth;
            }
        }
    }
    depth
}

/// Slab test: does line segment `p0..p1` intersect axis-aligned box `[bmin, bmax]`?
#[inline]
fn segment_hits_aabb(p0: Vec3, p1: Vec3, bmin: Vec3, bmax: Vec3) -> bool {
    let d = p1 - p0;
    let mut tmin = 0.0f32;
    let mut tmax = 1.0f32;
    for k in 0..3 {
        if d[k].abs() < 1e-7 {
            if p0[k] < bmin[k] || p0[k] > bmax[k] {
                return false;
            }
        } else {
            let inv = 1.0 / d[k];
            let mut t0 = (bmin[k] - p0[k]) * inv;
            let mut t1 = (bmax[k] - p0[k]) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmin > tmax {
                return false;
            }
        }
    }
    true
}

/// The inside of all obstacles as voxels: rejects most blocked poses after a few skin points, long
/// before their boxes have to be compared.
pub struct ObstacleGrid {
    origin: Vec3,
    inv_cell: f32,
    dims: [usize; 3],
    solid: Vec<bool>,
}

impl ObstacleGrid {
    const MAX_VOXELS: f32 = 16_000_000.0;

    /// Covers the part of `[min, max]` where there are obstacles. Leaves out a skin as thick as the
    /// overlap that is accepted, but at least one voxel, so that parts may touch.
    pub fn new(obstacles: &[PlacedSolid], min: Vec3, max: Vec3, max_overlap: f32) -> Self {
        let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for o in obstacles {
            lo = lo.min(o.min);
            hi = hi.max(o.max);
        }
        let (lo, hi) = (lo.max(min), hi.min(max));
        if !(hi - lo).cmpgt(Vec3::ZERO).all() {
            return Self { origin: Vec3::ZERO, inv_cell: 1.0, dims: [0; 3], solid: Vec::new() };
        }
        let cell = ((hi - lo).element_product() / Self::MAX_VOXELS).cbrt().max(1.0);
        let dims = (hi - lo).to_array().map(|v| (v / cell).ceil() as usize + 1);
        let mut g = Self {
            origin: lo,
            inv_cell: 1.0 / cell,
            dims,
            solid: vec![false; dims[0] * dims[1] * dims[2]],
        };
        for o in obstacles {
            let to_part = o.rot.transpose();
            // Half-width of one grid cell projected into `o`'s local box frame: only mark a voxel
            // solid when the ENTIRE cell lies inside an obstacle box so narrow slots/clips (< cell)
            // between separate boxes are never bridged and falsely rejected.
            let cell_half_local = Vec3::new(
                to_part.x_axis.x.abs() + to_part.y_axis.x.abs() + to_part.z_axis.x.abs(),
                to_part.x_axis.y.abs() + to_part.y_axis.y.abs() + to_part.z_axis.y.abs(),
                to_part.x_axis.z.abs() + to_part.y_axis.z.abs() + to_part.z_axis.z.abs(),
            ) * (0.5 * cell);
            for b in &o.boxes {
                // Whole again, minus cell half-extent so narrow gaps remain open
                let half = b.half + Vec3::splat(DEFAULT_TOLERANCE_LDU + 0.05) - cell_half_local;
                if half.cmple(Vec3::ZERO).any() {
                    continue;
                }
                let index = |v: Vec3| ((v - lo) * g.inv_cell).to_array();
                let from = index(b.aabb_min).map(|v| v.max(0.0) as usize);
                let to = index(b.aabb_max).map(|v| v.ceil().max(-1.0) as i64);
                let to: [usize; 3] = std::array::from_fn(|k| (to[k] + 1).min(dims[k] as i64) as usize);
                for x in from[0]..to[0] {
                    for y in from[1]..to[1] {
                        for z in from[2]..to[2] {
                            let p = lo + Vec3::new(x as f32, y as f32, z as f32) * cell;
                            if (to_part * (p - b.center)).abs().cmple(half).all() {
                                g.solid[(x * dims[1] + y) * dims[2] + z] = true;
                            }
                        }
                    }
                }
            }
        }
        // Conservative separable 3-pass 1D erosion by cube radius `layers`: mathematically identical
        // to `layers` iterations of 26-connected 3D peeling, in O(1) per voxel (~30x faster!).
        let layers = ((max_overlap + 0.5 * cell) / cell).ceil() as usize + 1;
        g.erode_separable(layers);
        g
    }

    /// Exact separable 1D box erosion along Z, Y, X of radius `r` (equivalent to `r` passes of
    /// 26-connected cube peeling, clearing any voxel within `r` steps of an empty voxel or border).
    fn erode_separable(&mut self, r: usize) {
        if r == 0 || self.solid.is_empty() {
            return;
        }
        let [nx, ny, nz] = self.dims;
        let span = 2 * r + 1;
        if nx < span || ny < span || nz < span {
            self.solid.fill(false);
            return;
        }
        let mut tmp = vec![false; self.solid.len()];
        // Pass 1: erode along Z (innermost contiguous dimension)
        tmp.par_chunks_mut(nz)
            .enumerate()
            .for_each(|(xy, dst)| {
                let src = &self.solid[xy * nz..(xy + 1) * nz];
                let mut run = 0usize;
                for z in 0..nz {
                    if src[z] {
                        run += 1;
                        if run >= span {
                            dst[z - r] = true;
                        }
                    } else {
                        run = 0;
                    }
                }
            });
        // Pass 2: erode along Y
        self.solid.fill(false);
        self.solid
            .par_chunks_mut(ny * nz)
            .enumerate()
            .for_each(|(x, dst_plane)| {
                let src_plane = &tmp[x * ny * nz..(x + 1) * ny * nz];
                let mut run = vec![0usize; nz];
                for y in 0..ny {
                    let srow = &src_plane[y * nz..(y + 1) * nz];
                    if y + 1 >= span {
                        let drow = &mut dst_plane[(y - r) * nz..(y - r + 1) * nz];
                        for z in 0..nz {
                            if srow[z] {
                                run[z] += 1;
                                if run[z] >= span {
                                    drow[z] = true;
                                }
                            } else {
                                run[z] = 0;
                            }
                        }
                    } else {
                        for z in 0..nz {
                            run[z] = if srow[z] { run[z] + 1 } else { 0 };
                        }
                    }
                }
            });
        // Pass 3: erode along X
        tmp.fill(false);
        let plane = ny * nz;
        let mut run = vec![0usize; plane];
        for x in 0..nx {
            let sp = &self.solid[x * plane..(x + 1) * plane];
            if x + 1 >= span {
                let dp = &mut tmp[(x - r) * plane..(x - r + 1) * plane];
                for k in 0..plane {
                    if sp[k] {
                        run[k] += 1;
                        if run[k] >= span {
                            dp[k] = true;
                        }
                    } else {
                        run[k] = 0;
                    }
                }
            } else {
                for k in 0..plane {
                    run[k] = if sp[k] { run[k] + 1 } else { 0 };
                }
            }
        }
        self.solid = tmp;
    }

    #[inline]
    pub fn contains(&self, p: Vec3) -> bool {
        let q = (p - self.origin) * self.inv_cell + Vec3::splat(0.5);
        if q.cmplt(Vec3::ZERO).any() {
            return false;
        }
        let (x, y, z) = (q.x as usize, q.y as usize, q.z as usize);
        x < self.dims[0]
            && y < self.dims[1]
            && z < self.dims[2]
            && self.solid[(x * self.dims[1] + y) * self.dims[2] + z]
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
/// `t` is the way from A's center to B's in A's frame, `ea` and `eb` the half extents.
fn obb_sat_fast(t: Vec3, ea: Vec3, eb: Vec3, r: Mat3, ar: Mat3) -> Option<f32> {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A plate of 80 x 4 x 80 LDU made of 4 LDU tiles, as curved panels are.
    fn tiled_plate(rot: Mat3, pos: Vec3) -> PlacedSolid {
        let tile = |i: i32| {
            let at = Vec3::new((i % 20 - 10) as f32, 0.0, (i / 20 - 10) as f32) * 4.0;
            SolidBox::new(at, at + 4.0)
        };
        PlacedSolid::new(&(0..400).map(tile).collect::<Vec<_>>(), rot, pos, DEFAULT_TOLERANCE_LDU).unwrap()
    }

    #[test]
    fn test_way_out_and_contacts_of_tiled_plates() {
        let flat = tiled_plate(Mat3::IDENTITY, Vec3::ZERO);
        // 10 LDU over the +x edge and turned a little: out along x, not up and not out of one tile
        let beside = tiled_plate(Mat3::from_rotation_x(0.05), Vec3::new(70.0, 0.0, 0.0));
        let up_is_dear = |n: Vec3| 0.1 + n.y.abs();
        let out = beside.way_out(&flat, up_is_dear);
        assert!((out - Vec3::X * 9.3).length() < 0.1, "{out}");
        assert!(beside.overlap(out, &flat, 0.0) < 0.01);
        assert!((flat.way_out(&beside, up_is_dear) + out).length() < 0.1);
        // Up is the short way
        let out = beside.way_out(&flat, |_| 1.0);
        assert!(out.y.abs() > 3.0 && out.length() < 6.0, "{out}");
        assert!(beside.overlap(out, &flat, 0.0) < 0.01);

        // 2 LDU apart: a gap in every 10 LDU cell along the edge, all across it
        let apart = tiled_plate(Mat3::IDENTITY, Vec3::new(82.0, 0.0, 0.0));
        assert_eq!(apart.way_out(&flat, |_| 1.0), Vec3::ZERO);
        let gaps = apart.contacts(&flat, 5.0);
        assert!((8..=9).contains(&gaps.len()), "{gaps:?}");
        for c in &gaps {
            assert!((c.dist - 2.7).abs() < 0.01 && c.normal.abs_diff_eq(Vec3::X, 1e-5), "{c:?}");
            assert!((c.point.x - 41.0).abs() < 0.01 && c.point.z.abs() < 40.0, "{c:?}");
        }
        assert!(apart.contacts(&flat, 2.0).is_empty());
    }

    #[test]
    fn test_obstacle_grid_peel_is_strict_conservative_lower_bound() {
        // Fixed cube [0, 40]^3. A point 1.0 LDU inside the cube must NOT trigger ObstacleGrid
        // when max_overlap = 1.5 LDU (neither on faces nor near edges/corners!).
        let box_fixed = [SolidBox::new(Vec3::ZERO, Vec3::splat(40.0))];
        let fixed = PlacedSolid::new(&box_fixed, Mat3::IDENTITY, Vec3::ZERO, DEFAULT_TOLERANCE_LDU)
            .unwrap();
        let grid = ObstacleGrid::new(&[fixed], Vec3::splat(-10.0), Vec3::splat(50.0), 1.5);

        // Shallow points 1.0 LDU inside a face and 1.2 LDU inside a diagonal edge must be clear
        assert!(!grid.contains(Vec3::new(1.0, 20.0, 20.0)));
        assert!(!grid.contains(Vec3::new(39.0, 20.0, 20.0)));
        assert!(!grid.contains(Vec3::new(1.2, 1.2, 20.0)));
        // Deep interior point (20 LDU inside) must be marked solid
        assert!(grid.contains(Vec3::new(20.0, 20.0, 20.0)));
    }

    #[test]
    fn test_placed_solid_bounds_enclose_thin_boundary_flange() {
        // Thin flange [0, 0.2] x [0, 10] x [0, 10] shrunk by tol=0.35 clamps half.x to 0.05
        // centered at x = 0.10 -> extends to [0.05, 0.15]. PlacedSolid.min/max must strictly
        // enclose every WorldBox's aabb_min/aabb_max even under rotation.
        let thin = [SolidBox::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.2, 10.0, 10.0))];
        let rot = Mat3::from_rotation_y(0.7) * Mat3::from_rotation_z(-0.4);
        let solid = PlacedSolid::new(&thin, rot, Vec3::new(5.0, -3.0, 2.0), 0.35).unwrap();
        for b in &solid.boxes {
            assert!(
                solid.min.cmple(b.aabb_min + Vec3::splat(1e-5)).all(),
                "min {} failed to enclose {}",
                solid.min,
                b.aabb_min
            );
            assert!(
                solid.max.cmpge(b.aabb_max - Vec3::splat(1e-5)).all(),
                "max {} failed to enclose {}",
                solid.max,
                b.aabb_max
            );
        }
    }
}
