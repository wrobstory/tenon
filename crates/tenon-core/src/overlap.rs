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

/// The solid boxes of one placed part, in world space.
pub struct PlacedSolid {
    pub min: Vec3,
    pub max: Vec3,
    rot: Mat3,
    boxes: Vec<WorldBox>,
}

impl PlacedSolid {
    /// `None` if the part has no solid volume.
    pub fn new(boxes: &[SolidBox], rot: Mat3, pos: Vec3, shrink: f32) -> Option<Self> {
        let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for b in boxes {
            lo = lo.min(b.min());
            hi = hi.max(b.max());
        }
        let outer = WorldBox::new(lo, hi, rot, pos, shrink)?;
        let boxes =
            boxes.iter().filter_map(|b| WorldBox::new(b.min(), b.max(), rot, pos, shrink)).collect();
        Some(Self { min: outer.aabb_min, max: outer.aabb_max, rot, boxes })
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
        let a = self.boxes.iter().filter(|a| aabb_overlap(a.aabb_min, a.aabb_max, lo, hi)).collect();
        let b = other
            .boxes
            .iter()
            .filter(|b| aabb_overlap(b.aabb_min - by, b.aabb_max - by, lo, hi))
            .collect();
        let pair = |a: &WorldBox, b: &WorldBox| {
            if !aabb_overlap(a.aabb_min, a.aabb_max, b.aabb_min - by, b.aabb_max - by) {
                return 0.0;
            }
            let d = b.center - (a.center + by);
            let t = Vec3::new(d.dot(self.rot.x_axis), d.dot(self.rot.y_axis), d.dot(self.rot.z_axis));
            obb_sat_fast(t, a.half, b.half, rel_r, abs_r).unwrap_or(0.0)
        };
        deepest(a, b, by, lo, hi, enough, &pair)
    }
}

/// Largest `pair` depth between the boxes `a` and `b` (moved by `-by`) that meet in `[lo, hi]`. Halves the
/// space until few are left on one side: large curved parts have tens of thousands of boxes.
fn deepest(
    a: Vec<&WorldBox>,
    b: Vec<&WorldBox>,
    by: Vec3,
    lo: Vec3,
    hi: Vec3,
    enough: f32,
    pair: &impl Fn(&WorldBox, &WorldBox) -> f32,
) -> f32 {
    let mut depth = 0.0f32;
    if a.len().min(b.len()) > 4 {
        let size = hi - lo;
        let k = (0..3).max_by(|&i, &j| size[i].total_cmp(&size[j])).unwrap();
        let mid = 0.5 * (lo[k] + hi[k]);
        let half = |up: bool| {
            let on_side = |min: f32, max: f32| if up { max >= mid } else { min <= mid };
            let of_a = |a: &&&WorldBox| on_side(a.aabb_min[k], a.aabb_max[k]);
            let of_b = |b: &&&WorldBox| on_side(b.aabb_min[k] - by[k], b.aabb_max[k] - by[k]);
            let (mut lo, mut hi) = (lo, hi);
            if up { lo[k] = mid } else { hi[k] = mid }
            let a: Vec<&WorldBox> = a.iter().filter(of_a).copied().collect();
            let b: Vec<&WorldBox> = b.iter().filter(of_b).copied().collect();
            (a, b, lo, hi)
        };
        let halves = [half(false), half(true)];
        // Pointless once most boxes reach across the middle
        if halves.iter().map(|h| h.0.len() * h.1.len()).sum::<usize>() < a.len() * b.len() * 19 / 20 {
            for (a, b, lo, hi) in halves {
                depth = depth.max(deepest(a, b, by, lo, hi, enough, pair));
                if depth > enough {
                    break;
                }
            }
            return depth;
        }
    }
    for a in &a {
        for b in &b {
            depth = depth.max(pair(a, b));
            if depth > enough {
                return depth;
            }
        }
    }
    depth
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
            for b in &o.boxes {
                // Whole again, so that neighbouring boxes leave no gap
                let half = b.half + Vec3::splat(DEFAULT_TOLERANCE_LDU + 0.05);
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
        for _ in 0..((max_overlap / cell) as usize).max(1) {
            g.peel();
        }
        g
    }

    /// Remove the outermost layer of voxels.
    fn peel(&mut self) {
        let [nx, ny, nz] = self.dims;
        let old = std::mem::take(&mut self.solid);
        let at = |x: usize, y: usize, z: usize| x < nx && y < ny && z < nz && old[(x * ny + y) * nz + z];
        self.solid = (0..old.len())
            .into_par_iter()
            .map(|i| {
                let (x, y, z) = (i / (ny * nz), i / nz % ny, i % nz);
                // Below 0 wraps around and is outside as well
                old[i]
                    && at(x.wrapping_sub(1), y, z)
                    && at(x + 1, y, z)
                    && at(x, y.wrapping_sub(1), z)
                    && at(x, y + 1, z)
                    && at(x, y, z.wrapping_sub(1))
                    && at(x, y, z + 1)
            })
            .collect();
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
