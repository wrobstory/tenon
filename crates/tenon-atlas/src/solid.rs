//! Splits a part's solid volume into axis-aligned boxes that lie INSIDE the plastic.
//!
//! Holes, hollow undersides and curved shells stay empty, so a pin in its hole or a stud in its
//! tube is not an overlap. On curves a box corner can reach out of the part by up to 0.3 LDU, less than
//! the 0.35 LDU `check_model` shrinks every box by: an overlap it finds is real, and its depth is a
//! lower bound of the real depth.
//!
//! Method: mark the voxels the surface passes through, flood the outside from a corner, and what is
//! neither surface nor outside is plastic. Needs no winding order, only a closed skin.

use crate::SolidBox;
use glam::Vec3;

const OPEN: u32 = 0;
const OUTSIDE: u32 = u32::MAX;
const TAKEN: u32 = u32::MAX - 1;

/// Voxel edge in LDU. Voxels are centred on whole numbers, where LDraw puts most faces, so even a
/// 2 LDU wall (the thinnest LEGO makes) has a layer of voxels inside.
const VOXEL: f32 = 1.0;
/// Pins, axles and connectors get half of that: their walls are round and thin.
const SMALL_PART_VOXELS: f32 = 600_000.0;
/// Larger parts get larger voxels.
const MAX_VOXELS: f32 = 8_000_000.0;

/// The surface inside one voxel.
struct Patch {
    min: Vec3,
    max: Vec3,
    /// Per axis: every triangle in here is square to it.
    flat: [bool; 3],
}

struct Grid {
    h: f32,
    o: [i32; 3],
    n: [usize; 3],
    /// OPEN (after flooding: plastic), OUTSIDE, TAKEN (plastic, already in a box), or 1 + index into `ext`.
    cell: Vec<u32>,
    ext: Vec<Patch>,
}

impl Grid {
    fn at(&self, c: [usize; 3]) -> usize {
        (c[0] * self.n[1] + c[1]) * self.n[2] + c[2]
    }

    fn mark(&mut self, p: Vec3, flat: [bool; 3]) {
        let c = std::array::from_fn(|k| ((p[k] / self.h).round() as i32 - self.o[k]) as usize);
        let i = self.at(c);
        if self.cell[i] == OPEN {
            self.ext.push(Patch { min: p, max: p, flat });
            self.cell[i] = self.ext.len() as u32;
        } else {
            let e = &mut self.ext[self.cell[i] as usize - 1];
            e.min = e.min.min(p);
            e.max = e.max.max(p);
            e.flat = std::array::from_fn(|k| e.flat[k] && flat[k]);
        }
    }

    fn mark_triangle(&mut self, t: [Vec3; 3]) {
        let n = (t[1] - t[0]).cross(t[2] - t[0]).normalize_or_zero();
        let flat = n.to_array().map(|v| v.abs() > 0.9999);
        // Lines from the shortest edge towards the far corner, so slivers stay cheap
        let len = |i: usize| t[i].distance(t[(i + 1) % 3]);
        let s = (0..3).min_by(|&a, &b| len(a).total_cmp(&len(b))).unwrap();
        let (a, c, b) = (t[s], t[(s + 1) % 3], t[(s + 2) % 3]);
        let step = 0.45 * self.h;
        let nu = (a.distance(b).max(c.distance(b)) / step).ceil().max(1.0) as usize;
        for i in 0..=nu {
            let u = i as f32 / nu as f32;
            let (p, q) = (a.lerp(b, u), c.lerp(b, u));
            let nv = (p.distance(q) / step).ceil().max(1.0) as usize;
            for j in 0..=nv {
                self.mark(p.lerp(q, j as f32 / nv as f32), flat);
            }
        }
    }

    /// Fills runs along Z, so each voxel is looked at about four times and few are ever queued.
    fn flood_outside(&mut self) {
        let mut stack = vec![[0usize; 3]];
        while let Some([x, y, z]) = stack.pop() {
            let row = self.at([x, y, 0]);
            if self.cell[row + z] != OPEN {
                continue;
            }
            let (mut a, mut b) = (z, z);
            while a > 0 && self.cell[row + a - 1] == OPEN {
                a -= 1;
            }
            while b + 1 < self.n[2] && self.cell[row + b + 1] == OPEN {
                b += 1;
            }
            self.cell[row + a..=row + b].fill(OUTSIDE);
            let sides = [
                (x > 0).then(|| [x - 1, y]),
                (x + 1 < self.n[0]).then(|| [x + 1, y]),
                (y > 0).then(|| [x, y - 1]),
                (y + 1 < self.n[1]).then(|| [x, y + 1]),
            ];
            for [x, y] in sides.into_iter().flatten() {
                let row = self.at([x, y, 0]);
                let mut before = OUTSIDE;
                for z in a..=b {
                    let c = self.cell[row + z];
                    if c == OPEN && before != OPEN {
                        stack.push([x, y, z]);
                    }
                    before = c;
                }
            }
        }
    }

    /// Visits one layer of voxels, `k = at`, across the other two axes' range; false if `f` refuses one.
    fn layer(&self, lo: [usize; 3], hi: [usize; 3], k: usize, at: usize, mut f: impl FnMut(u32) -> bool) -> bool {
        let (a, b) = ((k + 1) % 3, (k + 2) % 3);
        let mut c = lo;
        c[k] = at;
        for i in lo[a]..=hi[a] {
            for j in lo[b]..=hi[b] {
                c[a] = i;
                c[b] = j;
                if !f(self.cell[self.at(c)]) {
                    return false;
                }
            }
        }
        true
    }

    /// Largest box around `seed` found by growing along the axes in the given order.
    fn grow(&self, seed: [usize; 3], order: [usize; 3]) -> ([usize; 3], [usize; 3]) {
        let (mut lo, mut hi) = (seed, seed);
        let plastic = |c: u32| c == OPEN || c == TAKEN;
        // The grid has an outside margin on every side, so the indices below stay in range
        for k in order {
            while self.layer(lo, hi, k, hi[k] + 1, plastic) {
                hi[k] += 1;
            }
            while self.layer(lo, hi, k, lo[k] - 1, plastic) {
                lo[k] -= 1;
            }
        }
        (lo, hi)
    }

    /// Box in LDU. A side facing a flat face moves out to it; on slopes it stays at the last voxel
    /// inside, or corners would poke through curved walls.
    fn to_ldu(&self, lo: [usize; 3], hi: [usize; 3]) -> SolidBox {
        let side = |k: usize, i: usize, up: bool| {
            let dir = if up { 0.5 } else { -0.5 };
            let own = ((i as i32 + self.o[k]) as f32 + dir) * self.h;
            let next = if up { i + 1 } else { i - 1 };
            let mut out = own + 2.0 * dir * self.h;
            let flat = self.layer(lo, hi, k, next, |c| {
                if c == OPEN || c >= TAKEN {
                    return true;
                }
                let e = &self.ext[c as usize - 1];
                out = if up { out.min(e.min[k]) } else { out.max(e.max[k]) };
                e.flat[k]
            });
            if flat { out } else { own }
        };
        SolidBox::new(
            Vec3::from_array(std::array::from_fn(|k| side(k, lo[k], false))),
            Vec3::from_array(std::array::from_fn(|k| side(k, hi[k], true))),
        )
    }
}

/// Boxes inside the plastic, largest first; empty if the skin is not closed.
pub fn solid_boxes(tris: &[[Vec3; 3]]) -> Vec<SolidBox> {
    let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for v in tris.iter().flatten() {
        lo = lo.min(*v);
        hi = hi.max(*v);
    }
    if !(lo.is_finite() && hi.is_finite()) {
        return Vec::new();
    }
    let ext = (hi - lo).max(Vec3::ONE);
    let volume = ext.x * ext.y * ext.z;
    let h = if 8.0 * volume <= SMALL_PART_VOXELS {
        0.5 * VOXEL
    } else {
        VOXEL.max((volume / MAX_VOXELS).cbrt())
    };
    let found = boxes_at(tris, lo, hi, h);
    // Nothing inside: thinner than usual, or too small for these voxels
    if found.is_empty() { boxes_at(tris, lo, hi, 0.4 * h) } else { found }
}

fn boxes_at(tris: &[[Vec3; 3]], lo: Vec3, hi: Vec3, h: f32) -> Vec<SolidBox> {
    let o: [i32; 3] = std::array::from_fn(|k| (lo[k] / h).round() as i32 - 1);
    let n: [usize; 3] = std::array::from_fn(|k| ((hi[k] / h).round() as i32 - o[k] + 2) as usize);
    let mut g = Grid {
        h,
        o,
        n,
        cell: vec![OPEN; n[0] * n[1] * n[2]],
        ext: Vec::new(),
    };
    for &t in tris {
        g.mark_triangle(t);
    }
    g.flood_outside();

    let mut found: Vec<(usize, [usize; 3], [usize; 3])> = Vec::new();
    for x in 1..n[0] - 1 {
        for y in 1..n[1] - 1 {
            for z in 1..n[2] - 1 {
                if g.cell[g.at([x, y, z])] != OPEN {
                    continue;
                }
                let size = |b: &([usize; 3], [usize; 3])| -> usize {
                    (0..3).map(|k| b.1[k] - b.0[k] + 1).product()
                };
                let (a, b) = [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
                    .into_iter()
                    .map(|order| g.grow([x, y, z], order))
                    .max_by_key(size)
                    .unwrap();
                for i in a[0]..=b[0] {
                    for j in a[1]..=b[1] {
                        for k in a[2]..=b[2] {
                            let c = g.at([i, j, k]);
                            g.cell[c] = TAKEN;
                        }
                    }
                }
                found.push((size(&(a, b)), a, b));
            }
        }
    }
    found.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    found.iter().map(|&(_, a, b)| g.to_ldu(a, b)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> [[Vec3; 3]; 2] {
        [[a, b, c], [a, c, d]]
    }

    /// Round tube along Y: outer radius `ro`, inner `ri`, height `h`.
    fn tube(ro: f32, ri: f32, h: f32) -> Vec<[Vec3; 3]> {
        let p = |r: f32, i: usize, y: f32| {
            let a = i as f32 * std::f32::consts::TAU / 48.0;
            Vec3::new(r * a.cos(), y, r * a.sin())
        };
        (0..48)
            .flat_map(|i| {
                let ring = |r0: f32, y0: f32, r1: f32, y1: f32| {
                    quad(p(r0, i, y0), p(r0, i + 1, y0), p(r1, i + 1, y1), p(r1, i, y1))
                };
                [ring(ro, 0.0, ro, h), ring(ri, 0.0, ri, h), ring(ro, 0.0, ri, 0.0), ring(ro, h, ri, h)]
            })
            .flatten()
            .collect()
    }

    #[test]
    fn test_boxes_fill_the_wall_and_leave_the_hole_empty() {
        for (ro, ri) in [(10.0, 6.0), (30.0, 25.0), (60.0, 58.0)] {
            let boxes = solid_boxes(&tube(ro, ri, 30.0));
            let (mut volume, mut out, mut hole) = (0.0f32, 0.0f32, 0.0f32);
            for b in &boxes {
                let (lo, hi) = (b.min(), b.max());
                let far = Vec3::new(lo.x.abs().max(hi.x.abs()), 0.0, lo.z.abs().max(hi.z.abs()));
                let near = Vec3::new(0f32.clamp(lo.x, hi.x), 0.0, 0f32.clamp(lo.z, hi.z));
                out = out.max(far.length() - ro);
                hole = hole.max(ri - near.length());
                assert!(lo.y >= -0.01 && hi.y <= 30.01);
                volume += (hi - lo).element_product();
            }
            assert!(out < 0.3 && hole < 0.3, "box corners outside the plastic: {out} {hole}");
            assert!(volume > 0.4 * 30.0 * std::f32::consts::PI * (ro * ro - ri * ri), "{volume}");
        }
    }

    #[test]
    fn test_curved_shell_has_no_gaps() {
        // Half a hollow ball, as thick as a windscreen: thousands of small boxes
        const N: usize = 24;
        let on = |r: f32, i: usize, j: usize| {
            let (a, b) = (i as f32 * 2.0 * std::f32::consts::PI / N as f32, j as f32 * 0.5 * std::f32::consts::PI / N as f32);
            r * Vec3::new(b.cos() * a.cos(), -b.sin(), b.cos() * a.sin())
        };
        let (ro, ri) = (70.0, 66.0);
        let mut tris = Vec::new();
        for i in 0..N {
            for j in 0..N {
                for r in [ro, ri] {
                    tris.extend(quad(on(r, i, j), on(r, i + 1, j), on(r, i + 1, j + 1), on(r, i, j + 1)));
                }
            }
            tris.extend(quad(on(ro, i, 0), on(ro, i + 1, 0), on(ri, i + 1, 0), on(ri, i, 0)));
        }
        let boxes = solid_boxes(&tris);
        for (i, j) in (0..N * N).map(|k| (k / N, k % N)) {
            let p = 0.25 * (on(68.0, i, j) + on(68.0, i + 1, j) + on(68.0, i + 1, j + 1) + on(68.0, i, j + 1));
            let near = boxes.iter().any(|b| (p.clamp(b.min(), b.max()) - p).length() < 1.5);
            assert!(near, "no solid at {p}, {} boxes", boxes.len());
        }
    }
}
