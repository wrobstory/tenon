//! Fast, unbiased 2D silhouette search using rotation-invariant radial Fourier descriptors
//! + hierarchical coarse-to-fine bit-packed popcount IoU (with exact unclipped candidate union).

use tenon_atlas::builder::{mask_moments, radial_fourier_descriptor, raster_triangle_64};
use tenon_atlas::{Atlas, OUTLINE_FOURIER_BINS, OUTLINE_VIEWS_PER_PART, OutlineView};
use glam::Vec2;
use rayon::prelude::*;
use rustfft::FftPlanner;
use serde::{Deserialize, Serialize};
use std::time::Instant;

const VIEW_NAMES: [&str; 3] = ["top", "side", "end"];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OutlineQuery {
    /// 2D polygon vertices in LDU (u, v).
    pub polygon: Vec<[f32; 2]>,
    pub colors: Vec<u16>,
    /// Area ratio filter: candidate area must be within `[area / ratio, area * ratio]`.
    pub area_ratio: f32,
    /// Number of Fourier-shortlisted `(part, view)` pairs to verify with exact rotated IoU.
    pub shortlist: usize,
    /// Fine angle step in degrees (clamped to [1.0, 90.0]).
    pub angle_step_deg: f32,
    pub top: usize,
}

impl Default for OutlineQuery {
    fn default() -> Self {
        Self {
            polygon: Vec::new(),
            colors: Vec::new(),
            area_ratio: 2.2,
            shortlist: 120,
            angle_step_deg: 6.0,
            top: 20,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutlineMatch {
    pub part_id: String,
    pub desc: String,
    pub iou: f32,
    pub view: String,
    pub flip: bool,
    pub angle_deg: f32,
    /// Best translation offset in LDU `(du, dv)` in query space.
    pub offset_ldu: [f32; 2],
    pub part_area: f32,
    pub query_area: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutlineReport {
    pub candidate_views: usize,
    pub shortlisted: usize,
    pub stage1_ms: f64,
    pub stage2_ms: f64,
    pub total_ms: f64,
    pub matches: Vec<OutlineMatch>,
}

/// Search the atlas for parts whose 2D orthographic silhouette matches `query.polygon`.
pub fn search_outline(atlas: &Atlas, query: &OutlineQuery) -> OutlineReport {
    let t_total = Instant::now();
    if query.polygon.len() < 3 {
        return OutlineReport {
            candidate_views: 0,
            shortlisted: 0,
            stage1_ms: 0.0,
            stage2_ms: 0.0,
            total_ms: 0.0,
            matches: Vec::new(),
        };
    }

    let poly: Vec<Vec2> = query.polygon.iter().map(|&p| Vec2::from_array(p)).collect();
    let mut min2 = Vec2::splat(f32::INFINITY);
    let mut max2 = Vec2::splat(f32::NEG_INFINITY);
    for &p in &poly {
        min2 = min2.min(p);
        max2 = max2.max(p);
    }
    let center = 0.5 * (min2 + max2);
    let ext = (max2 - min2).max(Vec2::splat(1.0));
    let half_extent = 0.5 * ext.x.max(ext.y) * 1.04;
    let step = (2.0 * half_extent) / 64.0;
    let inv_step = 1.0 / step;

    // Consistent pixel-center scanline polygon rasterizer (matches builder.rs triangle center rules)
    let mut q_mask = [0u64; 64];
    raster_polygon_64_centers(&poly, center, inv_step, &mut q_mask);
    let (mut q_filled, mut qcx, mut qcy, mut q_aspect) = mask_moments(&q_mask);
    if q_filled == 0 {
        for i in 1..poly.len() - 1 {
            let a = (poly[0] - center) * inv_step + Vec2::splat(32.0);
            let b = (poly[i] - center) * inv_step + Vec2::splat(32.0);
            let c = (poly[i + 1] - center) * inv_step + Vec2::splat(32.0);
            raster_triangle_64(a, b, c, &mut q_mask);
        }
        (q_filled, qcx, qcy, q_aspect) = mask_moments(&q_mask);
    }

    let query_area = (q_filled as f32) * step * step;
    let mut planner = FftPlanner::<f32>::new();
    let fft64 = planner.plan_fft_forward(64);
    let q_fourier = radial_fourier_descriptor(&q_mask, qcx, qcy, &fft64);

    // Stage 1: Instant rotation-invariant Fourier + PCA aspect + area screen
    let t1 = Instant::now();
    let ratio = query.area_ratio.max(1.01);
    let area_lo = query_area / ratio;
    let area_hi = query_area * ratio;

    let parts = atlas.parts();
    let views = atlas.outline_views();
    let mut scored: Vec<(f32, usize, usize)> = Vec::with_capacity(1024);
    let mut candidate_views = 0usize;

    for (pidx, p) in parts.iter().enumerate() {
        if p.is_lookup_only() || !atlas.part_matches_colors(pidx, &query.colors) {
            continue;
        }
        let base = p.outline_idx as usize;
        for v in 0..OUTLINE_VIEWS_PER_PART {
            let ov = &views[base + v];
            if ov.area < area_lo || ov.area > area_hi {
                continue;
            }
            candidate_views += 1;
            let mut dot = 0.0f32;
            for k in 0..OUTLINE_FOURIER_BINS {
                dot += q_fourier[k] * ov.fourier[k];
            }
            let aspect_sim = 1.0 - (q_aspect - ov.aspect).abs();
            let area_sim = (ov.area.min(query_area) / ov.area.max(query_area)).sqrt();
            let proxy = dot * 0.55 + aspect_sim * 0.25 + area_sim * 0.20;
            scored.push((proxy, pidx, v));
        }
    }

    let shortlist = query.shortlist.min(scored.len());
    if shortlist < scored.len() && shortlist > 0 {
        scored.select_nth_unstable_by(shortlist - 1, |a, b| b.0.total_cmp(&a.0));
        scored.truncate(shortlist);
    }
    scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let stage1_ms = t1.elapsed().as_secs_f64() * 1000.0;

    // Stage 2: Hierarchical coarse-to-fine rotated IoU with exact unclipped candidate union!
    let t2 = Instant::now();
    let fine_step = query.angle_step_deg.clamp(1.0, 90.0);

    let mut matches: Vec<OutlineMatch> = scored
        .par_iter()
        .map(|&(_, pidx, v)| {
            let ov = &views[parts[pidx].outline_idx as usize + v];
            let (iou, flip, angle_deg, dx_px, dy_px) = best_exact_iou_hierarchical(
                &q_mask,
                q_filled,
                qcx,
                qcy,
                half_extent,
                step,
                ov,
                fine_step,
            );
            OutlineMatch {
                part_id: atlas.part_id(pidx).to_string(),
                desc: atlas.part_desc(pidx).to_string(),
                iou,
                view: VIEW_NAMES[v].to_string(),
                flip,
                angle_deg,
                offset_ldu: [(dx_px as f32) * step, (dy_px as f32) * step],
                part_area: ov.area,
                query_area,
            }
        })
        .collect();

    matches.sort_unstable_by(|a, b| {
        b.iou
            .total_cmp(&a.iou)
            .then_with(|| a.part_id.cmp(&b.part_id))
    });
    let mut seen = rustc_hash::FxHashSet::default();
    matches.retain(|m| seen.insert(m.part_id.clone()));
    matches.truncate(query.top);

    let stage2_ms = t2.elapsed().as_secs_f64() * 1000.0;
    OutlineReport {
        candidate_views,
        shortlisted: scored.len(),
        stage1_ms,
        stage2_ms,
        total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        matches,
    }
}

/// Pixel-center scanline polygon fill matching `raster_triangle_64` center rules (`x + 0.5`, `y + 0.5`).
fn raster_polygon_64_centers(poly: &[Vec2], center: Vec2, inv_step: f32, mask: &mut [u64; 64]) {
    let pts: Vec<Vec2> = poly
        .iter()
        .map(|&p| (p - center) * inv_step + Vec2::splat(32.0))
        .collect();
    let n = pts.len();
    let mut xs = Vec::with_capacity(16);

    for y in 0..64 {
        let py = y as f32 + 0.5;
        xs.clear();
        for i in 0..n {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            if (a.y <= py && b.y > py) || (b.y <= py && a.y > py) {
                let t = (py - a.y) / (b.y - a.y);
                xs.push(a.x + t * (b.x - a.x));
            }
        }
        xs.sort_by(|a, b| a.total_cmp(b));
        let mut row = 0u64;
        for pair in xs.chunks_exact(2) {
            // Pixel center `x + 0.5` is inside `[x_left, x_right]` iff `x >= ceil(x_left - 0.5)` and `x <= floor(x_right - 0.5)`
            let x0 = (pair[0] - 0.5).ceil().clamp(0.0, 64.0) as usize;
            let x1 = (pair[1] - 0.5).floor();
            if x1 >= 0.0 {
                let x1u = (x1 as usize).min(63);
                for x in x0..=x1u {
                    row |= 1u64 << x;
                }
            }
        }
        mask[y] = row;
    }
}

#[allow(clippy::too_many_arguments)]
fn best_exact_iou_hierarchical(
    q_mask: &[u64; 64],
    q_filled: u32,
    qcx: f32,
    qcy: f32,
    q_half_extent: f32,
    q_step: f32,
    ov: &OutlineView,
    fine_step: f32,
) -> (f32, bool, f32, i32, i32) {
    let scale = q_half_extent / ov.half_extent.max(1e-3);
    // Unclipped candidate area in query pixel units — prevents oversized parts from inflating IoU!
    let full_cand_px = (ov.area / (q_step * q_step)).round_ties_even().max(1.0) as u32;

    let eval_angle = |flip: bool, deg: f32, shifts: &[i32]| -> (f32, i32, i32) {
        let fx = if flip { -1.0f32 } else { 1.0f32 };
        let rad = deg.to_radians();
        let (sa, ca) = rad.sin_cos();

        // Incremental affine stepping across each scanline (zero per-pixel multiply!)
        let dxx = ca * scale * fx;
        let dxy = sa * scale * fx;
        let dyx = -sa * scale;
        let dyy = ca * scale;

        let mut warped = [0u64; 64];
        let mut w_filled = 0u32;
        let start_dx = 0.5 - qcx;

        for y in 0..64 {
            let dy = (y as f32 + 0.5) - qcy;
            let mut sx = dxx * start_dx + dxy * dy + ov.centroid_x;
            let mut sy = dyx * start_dx + dyy * dy + ov.centroid_y;
            let mut row = 0u64;
            for x in 0..64 {
                let ix = sx.floor() as i32;
                let iy = sy.floor() as i32;
                if (0..64).contains(&ix)
                    && (0..64).contains(&iy)
                    && ((ov.mask[iy as usize] >> (ix as usize)) & 1) != 0
                {
                    row |= 1u64 << x;
                }
                sx += dxx;
                sy += dyx;
            }
            w_filled += row.count_ones();
            warped[y] = row;
        }

        // True candidate pixel area is at least `full_cand_px` (unclipped!) and at least `w_filled`
        let cand_px = full_cand_px.max(w_filled);
        let mut best_inter = 0u32;
        let mut best_dx = 0i32;
        let mut best_dy = 0i32;
        for &dy in shifts {
            for &dx in shifts {
                let inter = shifted_intersection(q_mask, &warped, dx, dy);
                if inter > best_inter {
                    best_inter = inter;
                    best_dx = dx;
                    best_dy = dy;
                }
            }
        }
        let denom = (q_filled + cand_px).saturating_sub(best_inter);
        let iou = if denom > 0 {
            (best_inter as f32) / (denom as f32)
        } else {
            0.0
        };
        (iou, best_dx, best_dy)
    };

    // Pass 1: Coarse angle sweep (every 24 deg or fine_step if coarser) with coarse shifts
    let coarse_step = fine_step.max(24.0);
    let n_coarse = ((360.0 / coarse_step).round() as usize).max(1);
    let mut coarse_peaks: Vec<(f32, bool, f32, i32, i32)> = Vec::with_capacity(n_coarse * 2);

    for &flip in &[false, true] {
        for i in 0..n_coarse {
            let deg = ((i as f32) * coarse_step) % 360.0;
            let (iou, dx, dy) = eval_angle(flip, deg, &[-3, 0, 3]);
            coarse_peaks.push((iou, flip, deg, dx, dy));
        }
    }

    if fine_step >= coarse_step - 0.5 {
        let best = coarse_peaks
            .into_iter()
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap_or((0.0, false, 0.0, 0, 0));
        return best;
    }

    // Pass 2: Refine around top 4 coarse peaks at exact `fine_step` with full shift grid
    coarse_peaks.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut best = coarse_peaks[0];
    let half_span = (0.5 * coarse_step / fine_step).ceil() as i32;

    for &(_, flip, center_deg, _, _) in coarse_peaks.iter().take(4) {
        for k in -half_span..=half_span {
            let deg = (center_deg + (k as f32) * fine_step).rem_euclid(360.0);
            let (iou, dx, dy) = eval_angle(flip, deg, &[-4, -2, 0, 2, 4]);
            if iou > best.0 {
                best = (iou, flip, deg, dx, dy);
            }
        }
    }

    best
}

#[inline]
fn shifted_intersection(a: &[u64; 64], b: &[u64; 64], dx: i32, dy: i32) -> u32 {
    let mut sum = 0u32;
    let y0 = 0.max(-dy) as usize;
    let y1 = 64.min(64 - dy) as usize;
    if dx >= 0 {
        let s = dx as u32;
        for y in y0..y1 {
            sum += (a[y] & (b[(y as i32 + dy) as usize] << s)).count_ones();
        }
    } else {
        let s = (-dx) as u32;
        for y in y0..y1 {
            sum += (a[y] & (b[(y as i32 + dy) as usize] >> s)).count_ones();
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_oversized_candidate_not_inflated() {
        // 100x100 square query vs 160x160 oversized candidate: true IoU must be ~10000/25600 ~ 0.39, NOT ~0.95!
        let poly = vec![[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]];
        let q_half = 52.0f32;
        let q_step = (2.0 * q_half) / 64.0;
        let mut q_mask = [0u64; 64];
        raster_polygon_64_centers(
            &poly.iter().map(|&p| Vec2::from_array(p)).collect::<Vec<_>>(),
            Vec2::new(50.0, 50.0),
            1.0 / q_step,
            &mut q_mask,
        );
        let (qf, qcx, qcy, _) = mask_moments(&q_mask);

        // Oversized 160x160 filled square
        let ov = OutlineView {
            mask: [u64::MAX; 64],
            fourier: [0.0; OUTLINE_FOURIER_BINS],
            area: 160.0 * 160.0,
            half_extent: 80.0,
            aspect: 1.0,
            solidity: 1.0,
            centroid_x: 32.0,
            centroid_y: 32.0,
        };
        let (iou, _, _, _, _) =
            best_exact_iou_hierarchical(&q_mask, qf, qcx, qcy, q_half, q_step, &ov, 90.0);
        assert!(iou < 0.45, "oversized candidate IoU was inflated to {iou}");
    }
}
