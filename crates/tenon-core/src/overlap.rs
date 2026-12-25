//! Do two placed parts overlap? Compares the boxes cut from each part's solid volume, so pins in holes
//! and studs in tubes do not count. Shared by `check_model` and by searches with obstacles.

use glam::{Mat3, Vec3};
use rayon::prelude::*;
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

/// One box-pair overlap (or near-contact within `margin`) between two `PlacedSolid`s.
#[derive(Clone, Copy, Debug)]
pub struct SolidContact {
    /// Contact point in world space (strictly on `self` inside the overlap or closest face).
    pub point: Vec3,
    /// Unit separating normal pointing from `other` toward `self`.
    /// Moving `self` along `+normal` separates this box pair.
    pub normal: Vec3,
    /// Penetration depth in LDU (`> 0` when overlapping, `<= 0` when separated within `margin`).
    pub depth: f32,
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

    /// Signed distance (negative inside) and outward unit normal from world point `p`
    /// to the union of un-shrunk solid boxes (used by Laminate fixed-obstacle SDF repulsion).
    /// Inflates box half-extents back by `DEFAULT_TOLERANCE_LDU` so internal box-tiling seams
    /// inside a single solid part do not read as exterior crevices.
    pub fn signed_distance(&self, p: Vec3) -> (f32, Vec3) {
        let to_local = self.rot.transpose();
        let mut best_sd = f32::INFINITY;
        let mut best_n = Vec3::Y;
        let pad = Vec3::splat(DEFAULT_TOLERANCE_LDU);
        for b in &self.boxes {
            // Skip box if its padded AABB cannot beat current positive best_sd
            if best_sd > 0.0 {
                let d_aabb2 = (p - p.clamp(b.aabb_min - pad, b.aabb_max + pad)).length_squared();
                if d_aabb2 >= best_sd * best_sd {
                    continue;
                }
            }
            let lp = to_local * (p - b.center);
            let q = lp.abs() - (b.half + pad);
            let outside = q.max(Vec3::ZERO);
            let out_len = outside.length();
            let (sd, ln) = if out_len > 1e-6 {
                let n = (outside / out_len) * lp.signum();
                (out_len, n)
            } else {
                // Inside (or on surface): pick axis with shallowest penetration (max q[k] <= 0)
                let (k, sd) = if q.x >= q.y && q.x >= q.z {
                    (0, q.x)
                } else if q.y >= q.z {
                    (1, q.y)
                } else {
                    (2, q.z)
                };
                let mut n = Vec3::ZERO;
                n[k] = if lp[k] >= 0.0 { 1.0 } else { -1.0 };
                (sd, n)
            };
            if sd < best_sd {
                best_sd = sd;
                best_n = (self.rot * ln).normalize_or_zero();
            }
        }
        (best_sd, best_n)
    }

    /// Do the bounding boxes come within `margin` of each other?
    pub fn may_touch(&self, other: &Self, margin: f32) -> bool {
        let m = Vec3::splat(margin);
        aabb_overlap(self.min - m, self.max + m, other.min, other.max)
    }

    /// Depth of the deepest overlap with `other` once this part has moved by `by`, 0 if they are apart.
    /// Returns early with the first depth above `enough`.
    pub fn overlap(&self, by: Vec3, other: &Self, enough: f32) -> f32 {
        if !aabb_overlap(self.min + by, self.max + by, other.min, other.max) {
            return 0.0;
        }
        // Relative rotation R = A^T * B, once per part pair
        let rel_r = self.rot.transpose() * other.rot;
        let abs_r = Mat3::from_cols(
            rel_r.x_axis.abs() + Vec3::splat(1e-5),
            rel_r.y_axis.abs() + Vec3::splat(1e-5),
            rel_r.z_axis.abs() + Vec3::splat(1e-5),
        );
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
            let d = b.center - (a.center + by);
            let t = Vec3::new(d.dot(self.rot.x_axis), d.dot(self.rot.y_axis), d.dot(self.rot.z_axis));
            obb_sat_fast(t, a.half, b.half, rel_r, abs_r).unwrap_or(0.0)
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

    /// Collect exact 15-axis OBB SAT box-pair contacts between `self` and `other` whose
    /// penetration depth exceeds `-margin` (positive = overlapping, negative = gap < `margin`).
    /// Uses the same midpoint-split spatial pruning as `overlap()`, visiting each box pair once.
    pub fn contacts(&self, other: &Self, margin: f32) -> Vec<SolidContact> {
        let m = margin.max(0.0);
        if !self.may_touch(other, m) {
            return Vec::new();
        }
        let m_vec = Vec3::splat(m);
        let rel_r = self.rot.transpose() * other.rot;
        let abs_r = Mat3::from_cols(
            rel_r.x_axis.abs() + Vec3::splat(1e-5),
            rel_r.y_axis.abs() + Vec3::splat(1e-5),
            rel_r.z_axis.abs() + Vec3::splat(1e-5),
        );
        let lo = (other.min - m_vec).max(self.min - m_vec);
        let hi = (other.max + m_vec).min(self.max + m_vec);

        let mut scratch_a: Vec<u32> = Vec::with_capacity(self.boxes.len().min(64));
        for (i, a) in self.boxes.iter().enumerate() {
            if aabb_overlap(a.aabb_min - m_vec, a.aabb_max + m_vec, lo, hi) {
                scratch_a.push(i as u32);
            }
        }
        if scratch_a.is_empty() {
            return Vec::new();
        }
        let mut scratch_b: Vec<u32> = Vec::with_capacity(other.boxes.len().min(64));
        for (i, b) in other.boxes.iter().enumerate() {
            if aabb_overlap(b.aabb_min - m_vec, b.aabb_max + m_vec, lo, hi) {
                scratch_b.push(i as u32);
            }
        }
        if scratch_b.is_empty() {
            return Vec::new();
        }

        let to_local_a = self.rot.transpose();
        let a_end = scratch_a.len();
        let b_end = scratch_b.len();
        let mut out = Vec::new();
        collect_contacts_rec(
            &self.boxes,
            &other.boxes,
            &mut scratch_a,
            0..a_end,
            &mut scratch_b,
            0..b_end,
            lo,
            hi,
            [true; 3],
            m,
            self.rot,
            to_local_a,
            other.rot,
            rel_r,
            abs_r,
            &mut out,
        );
        out
    }

    /// Find a globally consistent unit escape direction `u` and minimum translation `s_clear`
    /// such that translating `self` by `s_clear * u` clears `other` (`overlap <= 0.05 LDU`).
    ///
    /// Resolves thin-shell crossing where per-box SAT normals point out opposite sides of a
    /// crossed wall by verifying candidate escape directions against exact global `overlap()`.
    pub fn escape_vector(&self, other: &Self, contacts: &[SolidContact]) -> Option<(Vec3, f32)> {
        let mut max_depth = 0.0f32;
        let mut contact_center = Vec3::ZERO;
        let mut weight_sum = 0.0f32;
        let mut norm_sum = Vec3::ZERO;
        let mut overlapping: Vec<SolidContact> = Vec::new();
        for &c in contacts {
            if c.depth > 0.0 {
                max_depth = max_depth.max(c.depth);
                contact_center += c.point * c.depth;
                norm_sum += c.normal * c.depth;
                weight_sum += c.depth;
                overlapping.push(c);
            }
        }
        if max_depth <= 0.0 || weight_sum <= 0.0 {
            return None;
        }
        contact_center /= weight_sum;
        overlapping.sort_by(|a, b| b.depth.total_cmp(&a.depth));

        let mut cands: Vec<Vec3> = Vec::with_capacity(24);
        fn push_dir(cands: &mut Vec<Vec3>, v: Vec3) {
            let len = v.length();
            if len < 1e-5 {
                return;
            }
            let u = v / len;
            if cands.iter().all(|c| c.dot(u) < 0.96) {
                cands.push(u);
            }
        }

        let self_center = 0.5 * (self.min + self.max);
        let other_center = 0.5 * (other.min + other.max);

        // Priority order: weighted SAT normal, centroid separation, local part axes, top SAT normals
        push_dir(&mut cands, norm_sum);
        push_dir(&mut cands, self_center - other_center);
        push_dir(&mut cands, self_center - contact_center);
        for c in overlapping.iter().take(16) {
            push_dir(&mut cands, c.normal);
            if cands.len() >= 10 {
                break;
            }
        }
        for axis in [
            self.rot.x_axis,
            self.rot.y_axis,
            self.rot.z_axis,
            other.rot.x_axis,
            other.rot.y_axis,
            other.rot.z_axis,
        ] {
            push_dir(&mut cands, axis);
            push_dir(&mut cands, -axis);
        }
        push_dir(&mut cands, -(self_center - other_center));
        push_dir(&mut cands, -norm_sum);

        let clear_tol = 0.05f32;
        let s_cap = (max_depth * 5.0 + 18.0).min(80.0);
        let mut best_u = cands[0];
        let mut best_s = s_cap;
        let mut found_clear = false;

        for &u in &cands {
            // Early reject if `u` cannot clear `other` within current `best_s`
            if self.overlap(u * best_s, other, clear_tol) > clear_tol {
                continue;
            }
            // Binary search minimum clearing shift in [0, best_s] (~0.1 LDU precision in 8 steps)
            let mut lo_s = 0.0f32;
            let mut hi_s = best_s;
            for _ in 0..8 {
                let mid = 0.5 * (lo_s + hi_s);
                if self.overlap(u * mid, other, clear_tol) <= clear_tol {
                    hi_s = mid;
                } else {
                    lo_s = mid;
                }
            }
            best_s = hi_s;
            best_u = u;
            found_clear = true;
            if best_s <= max_depth * 1.02 {
                // Essentially achieved the theoretical SAT lower bound
                break;
            }
        }

        if found_clear {
            Some((best_u, best_s.max(max_depth)))
        } else {
            // Fallback for giant >80 LDU overlaps: pick direction reducing overlap most at `max_depth`
            let mut best_rem = f32::INFINITY;
            for &u in &cands {
                let rem = self.overlap(u * max_depth, other, best_rem);
                if rem < best_rem {
                    best_rem = rem;
                    best_u = u;
                }
            }
            Some((best_u, max_depth))
        }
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

#[allow(clippy::too_many_arguments)]
fn collect_contacts_rec(
    boxes_a: &[WorldBox],
    boxes_b: &[WorldBox],
    scratch_a: &mut Vec<u32>,
    a_range: std::ops::Range<usize>,
    scratch_b: &mut Vec<u32>,
    b_range: std::ops::Range<usize>,
    lo: Vec3,
    hi: Vec3,
    include_lo: [bool; 3],
    margin: f32,
    rot_a: Mat3,
    to_local_a: Mat3,
    rot_b: Mat3,
    rel_r: Mat3,
    abs_r: Mat3,
    out: &mut Vec<SolidContact>,
) {
    let a_len = a_range.len();
    let b_len = b_range.len();
    if a_len == 0 || b_len == 0 {
        return;
    }
    if a_len.min(b_len) > 4 {
        let size = hi - lo;
        let k = (0..3).max_by(|&i, &j| size[i].total_cmp(&size[j])).unwrap();
        let mid = 0.5 * (lo[k] + hi[k]);
        let mut lo_a = 0usize;
        let mut hi_a = 0usize;
        for idx in a_range.clone() {
            let b = &boxes_a[scratch_a[idx] as usize];
            if b.aabb_min[k] - margin <= mid {
                lo_a += 1;
            }
            if b.aabb_max[k] + margin >= mid {
                hi_a += 1;
            }
        }
        let mut lo_b = 0usize;
        let mut hi_b = 0usize;
        for idx in b_range.clone() {
            let b = &boxes_b[scratch_b[idx] as usize];
            if b.aabb_min[k] - margin <= mid {
                lo_b += 1;
            }
            if b.aabb_max[k] + margin >= mid {
                hi_b += 1;
            }
        }
        if lo_a * lo_b + hi_a * hi_b < a_len * b_len * 19 / 20 {
            let saved_a = scratch_a.len();
            let saved_b = scratch_b.len();
            if lo_a > 0 && lo_b > 0 {
                let a0 = scratch_a.len();
                for idx in a_range.clone() {
                    let id = scratch_a[idx];
                    if boxes_a[id as usize].aabb_min[k] - margin <= mid {
                        scratch_a.push(id);
                    }
                }
                let a1 = scratch_a.len();
                let b0 = scratch_b.len();
                for idx in b_range.clone() {
                    let id = scratch_b[idx];
                    if boxes_b[id as usize].aabb_min[k] - margin <= mid {
                        scratch_b.push(id);
                    }
                }
                let b1 = scratch_b.len();
                let mut child_hi = hi;
                child_hi[k] = mid;
                collect_contacts_rec(
                    boxes_a, boxes_b, scratch_a, a0..a1, scratch_b, b0..b1, lo, child_hi,
                    include_lo, margin, rot_a, to_local_a, rot_b, rel_r, abs_r, out,
                );
                scratch_a.truncate(saved_a);
                scratch_b.truncate(saved_b);
            }
            if hi_a > 0 && hi_b > 0 {
                let a0 = scratch_a.len();
                for idx in a_range.clone() {
                    let id = scratch_a[idx];
                    if boxes_a[id as usize].aabb_max[k] + margin >= mid {
                        scratch_a.push(id);
                    }
                }
                let a1 = scratch_a.len();
                let b0 = scratch_b.len();
                for idx in b_range.clone() {
                    let id = scratch_b[idx];
                    if boxes_b[id as usize].aabb_max[k] + margin >= mid {
                        scratch_b.push(id);
                    }
                }
                let b1 = scratch_b.len();
                let mut child_lo = lo;
                child_lo[k] = mid;
                let mut child_inc = include_lo;
                child_inc[k] = false;
                collect_contacts_rec(
                    boxes_a, boxes_b, scratch_a, a0..a1, scratch_b, b0..b1, child_lo, hi,
                    child_inc, margin, rot_a, to_local_a, rot_b, rel_r, abs_r, out,
                );
                scratch_a.truncate(saved_a);
                scratch_b.truncate(saved_b);
            }
            return;
        }
    }

    let m_vec = Vec3::splat(margin);
    for ai in a_range {
        let a = &boxes_a[scratch_a[ai] as usize];
        for bi in b_range.clone() {
            let b = &boxes_b[scratch_b[bi] as usize];
            if !aabb_overlap(a.aabb_min - m_vec, a.aabb_max + m_vec, b.aabb_min, b.aabb_max) {
                continue;
            }
            // Partition ownership by overlap-region midpoint so straddling pairs emit once
            let ov_lo = (a.aabb_min - m_vec).max(b.aabb_min - m_vec);
            let ov_hi = (a.aabb_max + m_vec).min(b.aabb_max + m_vec);
            let ov_mid = 0.5 * (ov_lo + ov_hi);
            let in_cell = (0..3).all(|k| {
                let lo_ok = if include_lo[k] { ov_mid[k] >= lo[k] } else { ov_mid[k] > lo[k] };
                lo_ok && ov_mid[k] <= hi[k]
            });
            if !in_cell {
                continue;
            }
            let d = b.center - a.center;
            let t = to_local_a * d;
            if let Some((depth, normal)) =
                obb_sat_contact(t, a.half, b.half, rot_a, rot_b, rel_r, abs_r, margin)
            {
                let target_pt = if depth > 0.0 {
                    0.5 * (a.aabb_min.max(b.aabb_min) + a.aabb_max.min(b.aabb_max))
                } else {
                    b.center
                };
                let local_pt = (to_local_a * (target_pt - a.center)).clamp(-a.half, a.half);
                let point = a.center + rot_a * local_pt;
                out.push(SolidContact { point, normal, depth });
            }
        }
    }
}

/// 15-axis Gottschalk OBB SAT returning `(penetration_depth, separating_normal_from_B_to_A)`
/// when `depth > -margin`. `t = R_A^T * (c_B - c_A)`.
#[allow(clippy::too_many_arguments)]
fn obb_sat_contact(
    t: Vec3,
    ea: Vec3,
    eb: Vec3,
    rot_a: Mat3,
    rot_b: Mat3,
    r: Mat3,
    ar: Mat3,
    margin: f32,
) -> Option<(f32, Vec3)> {
    let mut min_pen = f32::INFINITY;
    let mut best_normal = Vec3::Y;

    // 3 axes of A
    for i in 0..3 {
        let ra = ea[i];
        let rb = eb.x * ar.x_axis[i] + eb.y * ar.y_axis[i] + eb.z * ar.z_axis[i];
        let signed = t[i];
        let pen = ra + rb - signed.abs();
        if pen <= -margin {
            return None;
        }
        if pen < min_pen {
            min_pen = pen;
            let ax = rot_a.col(i);
            best_normal = if signed > 0.0 { -ax } else { ax };
        }
    }

    // 3 axes of B
    for j in 0..3 {
        let col = r.col(j);
        let acol = ar.col(j);
        let ra = ea.x * acol.x + ea.y * acol.y + ea.z * acol.z;
        let rb = eb[j];
        let signed = t.dot(col);
        let pen = ra + rb - signed.abs();
        if pen <= -margin {
            return None;
        }
        if pen < min_pen {
            min_pen = pen;
            let ax = rot_b.col(j);
            best_normal = if signed > 0.0 { -ax } else { ax };
        }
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
            let signed = t[i2] * r_rows[i1][j] - t[i1] * r_rows[i2][j];
            let raw_pen = ra + rb - signed.abs();
            let axis_len2 = r_rows[i1][j] * r_rows[i1][j] + r_rows[i2][j] * r_rows[i2][j];
            if axis_len2 > 1e-6 {
                let inv_len = axis_len2.sqrt().recip();
                let pen = raw_pen * inv_len;
                if pen <= -margin {
                    return None;
                }
                if pen < min_pen {
                    min_pen = pen;
                    let ax = rot_a.col(i).cross(rot_b.col(j)) * inv_len;
                    best_normal = if signed > 0.0 { -ax } else { ax };
                }
            } else if raw_pen <= 0.0 {
                return None;
            }
        }
    }

    let n = best_normal.normalize_or_zero();
    if n.length_squared() < 0.5 {
        None
    } else {
        Some((min_pen, n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn test_contacts_and_escape_vector_separate_crossed_thin_shells() {
        // Two thin curved-like multi-box shells (each tiled by 40 thin boxes, 3 LDU thick)
        // crossing each other at an angle so their edges poke past each other's midplanes.
        let mut boxes = Vec::new();
        for i in 0..40 {
            let z0 = -80.0 + (i as f32) * 4.0;
            let y0 = 0.004 * z0 * z0; // gentle curved arch
            boxes.push(SolidBox::new(
                Vec3::new(-40.0, y0, z0),
                Vec3::new(40.0, y0 + 3.0, z0 + 4.0),
            ));
        }
        let rot_a = Mat3::from_rotation_x(0.18);
        let rot_b = Mat3::from_rotation_x(-0.22) * Mat3::from_rotation_z(0.12);
        let solid_a = PlacedSolid::new(&boxes, rot_a, Vec3::new(0.0, 0.0, 0.0), DEFAULT_TOLERANCE_LDU).unwrap();
        let solid_b = PlacedSolid::new(&boxes, rot_b, Vec3::new(4.0, 1.0, 18.0), DEFAULT_TOLERANCE_LDU).unwrap();

        let exact_ov = solid_a.overlap(Vec3::ZERO, &solid_b, f32::INFINITY);
        assert!(exact_ov > 1.5, "expected crossed thin shells to overlap > 1.5 LDU, got {exact_ov}");

        let contacts = solid_a.contacts(&solid_b, 2.0);
        let max_c_depth = contacts.iter().map(|c| c.depth).fold(0.0f32, f32::max);
        assert!(
            (max_c_depth - exact_ov).abs() < 0.05,
            "contacts max depth {max_c_depth} should match exact overlap {exact_ov}"
        );

        let (u_esc, s_clear) = solid_a
            .escape_vector(&solid_b, &contacts)
            .expect("overlapping shells must produce an escape vector");
        assert!((u_esc.length() - 1.0).abs() < 1e-4);
        let after_ov = solid_a.overlap(u_esc * (s_clear + 0.1), &solid_b, f32::INFINITY);
        assert!(
            after_ov <= 0.1,
            "translating along escape_vector ({u_esc}, {s_clear}) must clear overlap, got {after_ov}"
        );
    }
}
