//! Search with every part square to a stud grid, so that ordinary studs can hold the hits.

use crate::*;

/// Where the parts of a search may sit, and which way they may point.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct StudGrid {
    /// Rotation of the grid, row-major like that of a part. Hits have one of the 24 right-angle turns to it.
    pub rot: [[f32; 3]; 3],
    /// Any place that the origin of a part can have, such as the position of a brick on the grid.
    pub origin: [f32; 3],
    /// Distance between the places along the grid's own x, y and z, in LDU.
    #[serde(default = "half_stud_and_plate")]
    pub step: [f32; 3],
}

fn half_stud_and_plate() -> [f32; 3] {
    [10.0, 8.0, 10.0]
}

impl StudGrid {
    pub fn validate(&self) -> Result<()> {
        let r = row_major_to_mat3(self.rot);
        let off = r * r.transpose() - Mat3::IDENTITY;
        if !(off.to_cols_array().iter().all(|v| v.abs() < 0.01) && r.determinant() > 0.0) {
            bail!("grid rot must be a rotation matrix");
        }
        if !self.origin.iter().all(|v| v.is_finite()) {
            bail!("grid origin must be finite");
        }
        if !self.step.iter().all(|s| (1.0..=100.0).contains(s)) {
            bail!("grid step must be between 1 and 100 LDU");
        }
        Ok(())
    }
}

fn bounds(points: impl Iterator<Item = Vec3>) -> (Vec3, Vec3) {
    points.fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| (a.min(p), b.max(p)))
}

fn rotation(t: &CoarsePoseTask) -> Mat3 {
    row_major_to_mat3([t.r0, t.r1, t.r2].map(|r| [r[0], r[1], r[2]]))
}

/// Good places of each candidate with their exact scores, and how many places were scored roughly to
/// find them. More of them, and slower, with a higher `query.refine_top_k`.
///
/// Goes from cells of about a stud, with a tolerance that covers a whole cell, to every place in the best
/// cells, to exact scores for the best of those. Unlike `refine_batch`, nothing moves a part off the grid.
pub(crate) fn search<B: ComputeBackend + ?Sized>(
    backend: &B,
    atlas: &Atlas,
    surface: &dyn PreparedSurface,
    candidates: &[u32],
    query: &SurfaceQuery,
    on: &StudGrid,
) -> Result<(usize, Vec<RefineResult>)> {
    const CELL: f32 = 20.0;
    // Kept of each part per `refine_top_k`: 300 cells, 3000 places and 100 exact scores by default.
    // Found 33 and 39 of the 40 best parts of a much longer search on a patchy and on a dense target.
    const CELLS: usize = 25;
    const PLACES: usize = 250;
    const EXACT: usize = 8;
    /// Every how many-th skin point is used to choose the places for exact scores
    const SOME: usize = 4;
    const BATCH: f32 = 4e6;
    const MAX_CELLS_PER_PART: f32 = 1e8;

    let keep = |n: usize| query.refine_top_k.saturating_mul(n);
    let grid = surface.grid();
    let frame = row_major_to_mat3(on.rot);
    let origin = Vec3::from_array(on.origin);
    let step = Vec3::from_array(on.step);
    let places = on.step.map(|s| (CELL / s).round().max(1.0));
    let cell = step * Vec3::from_array(places);
    // From the middle of a cell to its outermost places
    let reach = (cell - step) * 0.5;
    let (surf_min, surf_max) =
        bounds(grid.sites.iter().map(|s| frame.transpose() * (Vec3::from_array(s.pos) - origin)));
    let vox_min = Vec3::from_array(grid.origin);
    let vox_max = vox_min + Vec3::from_array(grid.dims.map(|n| (n - 1) as f32)) * grid.cell;

    let [lo, hi] = query.within;
    let lo = Vec3::from_array(lo.map(|v| v.unwrap_or(f32::NEG_INFINITY)));
    let hi = Vec3::from_array(hi.map(|v| v.unwrap_or(f32::INFINITY)));
    let bounded = query.within != [[None; 3]; 2];
    // Where the origin of a turned part may be so that its skin stays inside `within`
    let room = |part: u32, rot: Mat3| {
        if !bounded {
            return (lo, hi);
        }
        let skin = atlas.part_fine(part as usize);
        let (min, max) = bounds(skin.iter().map(|p| rot * Vec3::from_array(p.pos)));
        (lo - min, hi - max)
    };
    let task = |part: u32, rot: Mat3, t: Vec3, tol: f32, off: f32| {
        let p = &atlas.parts()[part as usize];
        let [a, b, c] = mat3_to_row_major(rot);
        CoarsePoseTask {
            r0: [a[0], a[1], a[2], tol],
            r1: [b[0], b[1], b[2], off * off],
            r2: [c[0], c[1], c[2], 0.5 * p.coarse_point_area()],
            t: [t.x, t.y, t.z, 0.0],
            meta: [p.coarse_off, p.coarse_len, part, 0],
        }
    };
    // The best `keep` tasks of every part that score more than `floor`
    let best = |tasks: &[CoarsePoseTask], keep: usize, floor: f32| -> Result<Vec<CoarsePoseTask>> {
        if tasks.is_empty() {
            return Ok(Vec::new());
        }
        let scores = backend.score_coarse(atlas, surface, tasks)?;
        let mut kept = Vec::new();
        let mut start = 0;
        for of_part in tasks.chunk_by(|a, b| a.meta[2] == b.meta[2]) {
            let mut order: Vec<usize> =
                (start..start + of_part.len()).filter(|&i| scores[i] > floor).collect();
            order.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            kept.extend(order.iter().take(keep).map(|&i| tasks[i]));
            start += of_part.len();
        }
        Ok(kept)
    };

    let rots = cube_rotations();
    let cells_of = |part: u32| -> Vec<CoarsePoseTask> {
        let p = &atlas.parts()[part as usize];
        let center = Vec3::from_array(p.bbox_center());
        let half = (Vec3::from_array(p.bbox_max) - Vec3::from_array(p.bbox_min)) * 0.5;
        let near = half.length() + reach.length() + query.tol + grid.cell;
        let mut turns: Vec<Mat3> = Vec::with_capacity(24);
        let mut tasks = Vec::new();
        for turn in rots {
            // Skip a turn that gives the same shape in the same places as an earlier one
            let repeats = turns.iter().any(|&q| {
                let d = q.transpose() * turn;
                let by = (turn * center - q * center) / step;
                (0..3).all(|k| d.col(k)[k] > 0.5 || (d.col(k)[k] < -0.5 && p.sym_mask() >> k & 1 == 1))
                    && (by - by.round()).abs().max_element() < 0.01
            });
            if repeats {
                continue;
            }
            turns.push(turn);
            let rot = frame * turn;
            let (room_min, room_max) = room(part, rot);
            let slack = frame.abs() * reach;
            let (mid, size) = (turn * center, (turn * half).abs() + reach + query.tol);
            let from = ((surf_min - size - mid - reach) / cell).ceil().as_ivec3();
            let to = ((surf_max + size - mid - reach) / cell).floor().as_ivec3();
            for x in from.x..=to.x {
                for y in from.y..=to.y {
                    for z in from.z..=to.z {
                        let local = Vec3::new(x as f32, y as f32, z as f32) * cell + reach;
                        let t = frame * local + origin;
                        // Too far away for any point of the part to be on the surface
                        let q = (frame * (local + mid) + origin).clamp(vox_min, vox_max);
                        let (h, m2, _) = grid.sd(q);
                        if h * h + m2 <= near * near
                            && (t + slack).cmpge(room_min).all()
                            && (t - slack).cmple(room_max).all()
                        {
                            let tol = query.tol + cell.max_element() * 0.5;
                            tasks.push(task(part, rot, t, tol, query.coarse_off));
                        }
                    }
                }
            }
        }
        tasks
    };
    let places_in = |c: &CoarsePoseTask| -> Vec<CoarsePoseTask> {
        let (part, rot, mid) = (c.meta[2], rotation(c), Vec3::new(c.t[0], c.t[1], c.t[2]));
        let (room_min, room_max) = room(part, rot);
        let [nx, ny, nz] = places.map(|n| n as usize);
        (0..nx * ny * nz)
            .map(|i| Vec3::new((i / (ny * nz)) as f32, (i / nz % ny) as f32, (i % nz) as f32))
            .map(|i| mid + frame * (i * step - reach))
            .filter(|t| t.cmpge(room_min).all() && t.cmple(room_max).all())
            .map(|t| task(part, rot, t, query.tol, query.off))
            .collect()
    };

    let largest = candidates.iter().map(|&i| atlas.parts()[i as usize].max_extent).fold(0.0, f32::max);
    let cells = 24.0 * ((surf_max - surf_min + largest) / cell + 1.0).element_product();
    if cells > MAX_CELLS_PER_PART {
        bail!("the surface is too large for this grid: search it in parts or use a larger step");
    }
    let mut scored = 0;
    let mut results = Vec::new();
    for batch in candidates.chunks((BATCH / cells).max(1.0) as usize) {
        let tasks: Vec<_> = batch.par_iter().flat_map_iter(|&p| cells_of(p)).collect();
        scored += tasks.len();
        let kept = best(&tasks, keep(CELLS), query.min_coarse_good)?;
        for kept in kept.chunk_by(|a, b| a.meta[2] == b.meta[2]).collect::<Vec<_>>().chunks(256) {
            let tasks: Vec<_> =
                kept.par_iter().flat_map_iter(|c| c.iter().flat_map(&places_in)).collect();
            scored += tasks.len();
            let kept = best(&tasks, keep(PLACES), 0.0)?;
            // The rough score does not see what sticks out, so choose by the full score on some of the points
            let full = |c: &CoarsePoseTask, skin: &[SkinPoint], area: f32| {
                let t = Vec3::new(c.t[0], c.t[1], c.t[2]);
                let (score, good, out) = score_points_full(
                    grid, skin, area, rotation(c), t, query.tol, query.off, query.out_penalty,
                );
                RefineResult {
                    scores: [score, good, out, 1.0],
                    r0: c.r0,
                    r1: c.r1,
                    r2: c.r2,
                    t_part: [c.t[0], c.t[1], c.t[2], f32::from_bits(c.meta[2])],
                }
            };
            let of_parts: Vec<_> = kept.chunk_by(|a, b| a.meta[2] == b.meta[2]).collect();
            results.par_extend(of_parts.par_iter().flat_map_iter(|of_part| {
                let part = of_part[0].meta[2] as usize;
                let p = &atlas.parts()[part];
                let some: Vec<SkinPoint> = atlas.part_fine(part).iter().step_by(SOME).copied().collect();
                let mut order: Vec<(f32, &CoarsePoseTask)> = of_part
                    .iter()
                    .map(|c| (full(c, &some, p.fine_point_area() * SOME as f32).scores[0], c))
                    .collect();
                order.sort_by(|a, b| b.0.total_cmp(&a.0));
                order.truncate(keep(EXACT));
                order
                    .into_iter()
                    .map(|(_, c)| full(c, atlas.part_fine(part), p.fine_point_area()))
                    .collect::<Vec<_>>()
            }));
        }
    }
    Ok((scored, results))
}
