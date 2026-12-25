//! Portable multi-core CPU compute backend (Rayon + f32), plus corrected hierarchical 2D
//! silhouette search and clean-room static collision / directional connector verification.

pub mod kinematics;
pub mod outline;
pub mod verify;

use anyhow::Result;
use tenon_atlas::{Atlas, SkinPoint};
pub use tenon_core::score_points_full;
use tenon_core::{
    CoarsePoseTask, ComputeBackend, PreparedSurface, RefineResult, RefineTask, SurfaceGrid,
    rodrigues, solve_spd,
};
use glam::{Mat3, Vec3};
use rayon::prelude::*;
use std::any::Any;

struct CpuPreparedSurface {
    grid: SurfaceGrid,
}

impl PreparedSurface for CpuPreparedSurface {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn grid(&self) -> &SurfaceGrid {
        &self.grid
    }
}

/// First-class portable CPU backend using Rayon.
#[derive(Debug, Default)]
pub struct CpuBackend;

impl CpuBackend {
    pub fn new() -> Self {
        Self
    }
}

impl ComputeBackend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu-rayon"
    }

    fn prepare_surface(
        &self,
        points: &[[f32; 3]],
        normals: &[[f32; 3]],
        cell: f32,
        pad: f32,
    ) -> Result<Box<dyn PreparedSurface>> {
        let grid = SurfaceGrid::try_build(points, normals, cell, pad)?;
        Ok(Box::new(CpuPreparedSurface { grid }))
    }

    fn score_coarse(
        &self,
        atlas: &Atlas,
        surface: &dyn PreparedSurface,
        tasks: &[CoarsePoseTask],
    ) -> Result<Vec<f32>> {
        let grid = surface.grid();
        let all_coarse = atlas.coarse_points();
        let scores: Vec<f32> = tasks
            .par_iter()
            .map(|task| {
                let off = task.meta[0] as usize;
                let len = task.meta[1] as usize;
                let pts = &all_coarse[off..off + len];
                let r = task_rot_mat(task.r0, task.r1, task.r2);
                let t = Vec3::new(task.t[0], task.t[1], task.t[2]);
                let tol = task.r0[3];
                let off2 = task.r1[3];
                let half_pt_area = task.r2[3];
                // Exact integer count multiplied once by uniform area weight!
                let count = count_coarse_good(grid, pts, r, t, tol, off2);
                (count as f32) * half_pt_area
            })
            .collect();
        Ok(scores)
    }

    fn refine_batch(
        &self,
        atlas: &Atlas,
        surface: &dyn PreparedSurface,
        tasks: &[RefineTask],
        symmetric: bool,
    ) -> Result<Vec<RefineResult>> {
        let grid = surface.grid();
        let all_fine = atlas.fine_points();
        let results: Vec<RefineResult> = tasks
            .par_iter()
            .map(|task| refine_one_task(grid, all_fine, task, symmetric))
            .collect();
        Ok(results)
    }
}

#[inline]
fn task_rot_mat(r0: [f32; 4], r1: [f32; 4], r2: [f32; 4]) -> Mat3 {
    Mat3::from_cols(
        Vec3::new(r0[0], r1[0], r2[0]),
        Vec3::new(r0[1], r1[1], r2[1]),
        Vec3::new(r0[2], r1[2], r2[2]),
    )
}

/// Fast coarse screening: returns exact integer count of qualifying samples.
#[inline]
pub fn count_coarse_good(
    grid: &SurfaceGrid,
    pts: &[SkinPoint],
    r: Mat3,
    t: Vec3,
    tol: f32,
    off2: f32,
) -> u32 {
    let mut count = 0u32;
    for sp in pts {
        let q = r * Vec3::from_array(sp.pos) + t;
        let (h, m2, n_s) = grid.sd(q);
        if m2 < off2 && h.abs() < tol {
            let n_p = r * sp.normal();
            if n_s.dot(n_p).abs() > 0.93 {
                count += 1;
            }
        }
    }
    count
}

fn refine_one_task(
    grid: &SurfaceGrid,
    all_fine: &[SkinPoint],
    task: &RefineTask,
    sym: bool,
) -> RefineResult {
    let fine_off = task.meta[0] as usize;
    let fine_len = task.meta[1] as usize;
    let part_idx = task.meta[2];
    let pts = &all_fine[fine_off..fine_off + fine_len];
    let pt_area = task.t_area[3];
    let r0 = task_rot_mat(task.r0, task.r1, task.r2);
    let t0 = Vec3::new(task.t_area[0], task.t_area[1], task.t_area[2]);
    let center_local = Vec3::new(
        task.center_sym[0],
        task.center_sym[1],
        task.center_sym[2],
    );

    let crit = ScoreCriteria {
        tol: task.r0[3],
        off: task.r1[3],
        out_penalty: task.r2[3],
    };
    let Some((r_ref, t_ref, score, good, out)) =
        refine_analytic_icp(grid, center_local, pts, pt_area, r0, t0, sym, crit)
    else {
        return RefineResult {
            scores: [0.0; 4],
            r0: [0.0; 4],
            r1: [0.0; 4],
            r2: [0.0; 4],
            t_part: [0.0, 0.0, 0.0, f32::from_bits(part_idx)],
        };
    };

    RefineResult {
        scores: [score, good, out, 1.0],
        r0: [r_ref.x_axis.x, r_ref.y_axis.x, r_ref.z_axis.x, 0.0],
        r1: [r_ref.x_axis.y, r_ref.y_axis.y, r_ref.z_axis.y, 0.0],
        r2: [r_ref.x_axis.z, r_ref.y_axis.z, r_ref.z_axis.z, 0.0],
        t_part: [t_ref.x, t_ref.y, t_ref.z, f32::from_bits(part_idx)],
    }
}

/// Final scoring tolerances, needed during refinement to remember the best pose on the way.
#[derive(Debug, Clone, Copy)]
pub struct ScoreCriteria {
    pub tol: f32,
    pub off: f32,
    pub out_penalty: f32,
}

#[derive(Clone, Copy)]
struct BestFull {
    s: f32,
    good: u32,
    out: u32,
    r: Mat3,
    t: Vec3,
}

/// Analytic 2-stage Point-to-Plane IRLS (damped Gauss-Newton with Huber/soft-L1 weights).
///
/// Stage layout (exact parity with `kernels.metal`):
/// - `iter == 0`: full `pts` (establishes exact baseline `best` so result never regresses below start)
/// - `iter == 1..=9`: stride-4 (256 points when `pts.len() >= 512`) for fast convergence through gates
/// - `iter == 10..=11`: full `pts` at the final 9-LDU gate for sub-LDU accuracy
///
/// Returns `(rot, pos, score, good, out)` directly so callers never need a redundant scoring pass.
pub fn refine_analytic_icp(
    grid: &SurfaceGrid,
    center_local: Vec3,
    pts: &[SkinPoint],
    pt_area: f32,
    mut r: Mat3,
    mut t: Vec3,
    sym: bool,
    crit: ScoreCriteria,
) -> Option<(Mat3, Vec3, f32, f32, f32)> {
    let off2 = crit.off * crit.off;
    let mut best: Option<BestFull> = None;
    let mut best_s4: Option<(f32, Mat3, Vec3)> = None;
    const GATES: [f32; 12] = [28.0, 28.0, 28.0, 20.0, 20.0, 16.0, 16.0, 12.0, 12.0, 9.0, 9.0, 9.0];
    const INV_ROT_SCALE: f32 = 1.0 / 50.0;
    const INV_HUBER_DELTA: f32 = 1.0 / 3.0;
    const M2_MAX: f32 = 81.0;

    let half_w = 0.5 * pt_area;
    let to_out = |b: BestFull| -> (Mat3, Vec3, f32, f32, f32) {
        let good = (b.good as f32) * half_w;
        let out = (b.out as f32) * half_w;
        (b.r, b.t, good - crit.out_penalty * out, good, out)
    };
    let count_full = |rc: Mat3, tc: Vec3| -> (u32, u32) {
        let mut ng = 0u32;
        let mut no = 0u32;
        for sp in pts {
            let q = rc * Vec3::from_array(sp.pos) + tc;
            let (h, m2, n_s) = grid.sd(q);
            let c = n_s.dot(rc * sp.normal()).abs();
            let on = m2 < off2;
            if on && h.abs() < crit.tol && c > 0.93 {
                ng += 1;
            }
            if (on || m2 < 1600.0) && h > crit.tol && c > 0.5 {
                no += 1;
            }
        }
        (ng, no)
    };

    let mut early_exit = false;
    for (iter, &h_gate) in GATES.iter().enumerate() {
        let step = if pts.len() >= 512 && (1..=9).contains(&iter) { 4usize } else { 1usize };
        let eff_area = (pt_area * (step as f32)).max(1e-6);
        let min_active_count = (1500.0 / eff_area).ceil() as u32;
        let abs_lam = 1e-2 / eff_area;

        let c_world = r * center_local + t;
        let pivot = if sym {
            Vec3::new(0.0, c_world.y, c_world.z)
        } else {
            c_world
        };

        let mut active_count = 0u32;
        let mut n_good = 0u32;
        let mut n_out = 0u32;

        if sym {
            let mut a = [[0.0f32; 3]; 3];
            let mut b = [0.0f32; 3];

            for sp in pts.iter().step_by(step) {
                let q = r * Vec3::from_array(sp.pos) + t;
                let (h, m2, n_s) = grid.sd(q);
                let c = n_s.dot(r * sp.normal()).abs();
                n_good += (m2 < off2 && h.abs() < crit.tol && c > 0.93) as u32;
                n_out += ((m2 < off2 || m2 < 1600.0) && h > crit.tol && c > 0.5) as u32;
                if m2 >= M2_MAX || h.abs() >= h_gate || c <= 0.75 {
                    continue;
                }
                active_count += 1;
                let hd = h * INV_HUBER_DELTA;
                let w = 1.0 / (1.0 + hd * hd).sqrt();
                let rel = q - pivot;
                let j0 = rel.cross(n_s).x * INV_ROT_SCALE;
                let j = [j0, n_s.y, n_s.z];
                for row in 0..3 {
                    let wj = w * j[row];
                    b[row] -= wj * h;
                    for col in row..3 {
                        a[row][col] += wj * j[col];
                    }
                }
            }

            if step == 1 {
                keep_best_full(&mut best, n_good, n_out, crit.out_penalty, r, t);
            } else {
                keep_best_s4(&mut best_s4, n_good, n_out, crit.out_penalty, r, t);
            }
            if active_count < min_active_count {
                early_exit = true;
                break;
            }
            for row in 0..3 {
                for col in 0..row {
                    a[row][col] = a[col][row];
                }
            }
            let trace = a[0][0] + a[1][1] + a[2][2];
            let lam = 1e-3 * (trace / 3.0) + abs_lam;
            for i in 0..3 {
                a[i][i] += lam;
            }
            let Some(v) = solve_spd(&a, &b) else {
                early_exit = true;
                break;
            };
            let wx = (v[0] * INV_ROT_SCALE).clamp(-0.35, 0.35);
            let mut dt = Vec3::new(0.0, v[1], v[2]);
            let dlen = dt.length();
            if dlen > 25.0 {
                dt *= 25.0 / dlen;
            }
            let dr = rodrigues(Vec3::new(wx, 0.0, 0.0));
            r = dr * r;
            t = pivot + dr * (t - pivot) + dt;
            // Only allow convergence break once inside the final full-res 9-LDU gate!
            if iter >= 10 && wx.abs() < 1e-4 && dlen < 0.03 {
                break;
            }
        } else {
            let mut a = [[0.0f32; 6]; 6];
            let mut b = [0.0f32; 6];

            for sp in pts.iter().step_by(step) {
                let q = r * Vec3::from_array(sp.pos) + t;
                let (h, m2, n_s) = grid.sd(q);
                let c = n_s.dot(r * sp.normal()).abs();
                n_good += (m2 < off2 && h.abs() < crit.tol && c > 0.93) as u32;
                n_out += ((m2 < off2 || m2 < 1600.0) && h > crit.tol && c > 0.5) as u32;
                if m2 >= M2_MAX || h.abs() >= h_gate || c <= 0.75 {
                    continue;
                }
                active_count += 1;
                let hd = h * INV_HUBER_DELTA;
                let w = 1.0 / (1.0 + hd * hd).sqrt();
                let rel = q - pivot;
                let rxn = rel.cross(n_s) * INV_ROT_SCALE;
                let j = [rxn.x, rxn.y, rxn.z, n_s.x, n_s.y, n_s.z];
                for row in 0..6 {
                    let wj = w * j[row];
                    b[row] -= wj * h;
                    for col in row..6 {
                        a[row][col] += wj * j[col];
                    }
                }
            }

            if step == 1 {
                keep_best_full(&mut best, n_good, n_out, crit.out_penalty, r, t);
            } else {
                keep_best_s4(&mut best_s4, n_good, n_out, crit.out_penalty, r, t);
            }
            if active_count < min_active_count {
                early_exit = true;
                break;
            }
            for row in 0..6 {
                for col in 0..row {
                    a[row][col] = a[col][row];
                }
            }
            let trace: f32 = (0..6).map(|i| a[i][i]).sum();
            let lam = 1e-3 * (trace / 6.0) + abs_lam;
            for i in 0..6 {
                a[i][i] += lam;
            }
            let Some(v) = solve_spd(&a, &b) else {
                early_exit = true;
                break;
            };
            let mut omega = Vec3::new(v[0], v[1], v[2]) * INV_ROT_SCALE;
            let olen = omega.length();
            if olen > 0.35 {
                omega *= 0.35 / olen;
            }
            let mut dt = Vec3::new(v[3], v[4], v[5]);
            let dlen = dt.length();
            if dlen > 25.0 {
                dt *= 25.0 / dlen;
            }
            let dr = rodrigues(omega);
            r = dr * r;
            t = pivot + dr * (t - pivot) + dt;
            if iter >= 10 && olen < 1e-4 && dlen < 0.03 {
                break;
            }
        }
    }

    if early_exit {
        // Rescue best intermediate stride-4 pose if we exited early before full-res polish
        if let Some((s4, r4, t4)) = best_s4 {
            if s4 > 0.0 {
                let (ng, no) = count_full(r4, t4);
                keep_best_full(&mut best, ng, no, crit.out_penalty, r4, t4);
            }
        }
        return best.map(to_out);
    }

    // Score final pose on full `pts`; ties go to final pose
    let (fin_g, fin_o) = count_full(r, t);
    let fin_s = (fin_g as f32) - crit.out_penalty * (fin_o as f32);
    let mut chosen = match best {
        Some(b) if b.s > fin_s => b,
        _ => BestFull { s: fin_s, good: fin_g, out: fin_o, r, t },
    };
    // If an intermediate stride-4 step peaked higher than our full-res poses, verify it on full `pts`
    if let Some((s4, r4, t4)) = best_s4 {
        if s4 * 4.0 > chosen.s {
            let (ng, no) = count_full(r4, t4);
            let s_full = (ng as f32) - crit.out_penalty * (no as f32);
            if s_full > chosen.s {
                chosen = BestFull { s: s_full, good: ng, out: no, r: r4, t: t4 };
            }
        }
    }
    Some(to_out(chosen))
}

#[inline]
fn keep_best_full(
    best: &mut Option<BestFull>,
    n_good: u32,
    n_out: u32,
    out_penalty: f32,
    r: Mat3,
    t: Vec3,
) {
    let s = (n_good as f32) - out_penalty * (n_out as f32);
    if s > 0.0 && best.is_none_or(|b| s > b.s) {
        *best = Some(BestFull { s, good: n_good, out: n_out, r, t });
    }
}

#[inline]
fn keep_best_s4(
    best: &mut Option<(f32, Mat3, Vec3)>,
    n_good: u32,
    n_out: u32,
    out_penalty: f32,
    r: Mat3,
    t: Vec3,
) {
    let s = (n_good as f32) - out_penalty * (n_out as f32);
    if s > 0.0 && best.is_none_or(|(b, _, _)| s > b) {
        *best = Some((s, r, t));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const CRIT: ScoreCriteria = ScoreCriteria { tol: 5.0, off: 7.0, out_penalty: 0.8 };
    use tenon_atlas::encode_oct_normal;

    #[test]
    fn test_icp_recovers_known_rigid_perturbation() {
        // Build a curved saddle surface so all 6 DOFs are observable
        let mut pts = Vec::new();
        let mut nrms = Vec::new();
        for ix in -15..=15 {
            let x = (ix as f32) * 3.0;
            for iz in -15..=15 {
                let z = (iz as f32) * 3.0;
                let y = 0.012 * x * x - 0.010 * z * z;
                let n = Vec3::new(-0.024 * x, 1.0, 0.020 * z).normalize();
                pts.push([x, y, z]);
                nrms.push(n.to_array());
            }
        }
        let grid = SurfaceGrid::build(&pts, &nrms, 2.0, 30.0);

        // Create a synthetic 256-point curved patch lying exactly on the surface
        let mut skin = Vec::new();
        for ix in 0..16 {
            let x = -22.5 + (ix as f32) * 3.0;
            for iz in 0..16 {
                let z = -22.5 + (iz as f32) * 3.0;
                let y = 0.012 * x * x - 0.010 * z * z;
                let n = Vec3::new(-0.024 * x, 1.0, 0.020 * z).normalize();
                skin.push(SkinPoint {
                    pos: [x, y, z],
                    normal_oct: encode_oct_normal(n),
                });
            }
        }
        // Perturb pose by ~6 deg and ~4 LDU
        let r_pert = rodrigues(Vec3::new(0.08, -0.06, 0.05));
        let t_pert = Vec3::new(2.5, 4.0, -2.0);
        let (r_fit, t_fit, score, good, out) =
            refine_analytic_icp(&grid, Vec3::ZERO, &skin, 16.0, r_pert, t_pert, false, CRIT)
                .expect("ICP should converge");

        let (score2, good2, out2) = score_points_full(&grid, &skin, 16.0, r_fit, t_fit, 5.0, 7.0, 0.8);
        assert!((score - score2).abs() < 1e-4 && (good - good2).abs() < 1e-4 && (out - out2).abs() < 1e-4);
        assert!(good > 1800.0 && out < 50.0, "score={score} good={good} out={out}");
    }

    #[test]
    fn test_refinement_keeps_the_best_pose_it_passed() {
        // A flat 60 x 60 target and a 40 x 40 patch lying on it, hanging over its edge as it tilts away:
        // wherever the descent ends, it may not come back with less than it started with.
        let (mut pts, mut nrms) = (Vec::new(), Vec::new());
        for ix in -15..=15 {
            for iz in -15..=15 {
                let (x, z) = (ix as f32 * 2.0, iz as f32 * 2.0);
                pts.push([x, 0.004 * x * x, z]);
                nrms.push(Vec3::new(-0.008 * x, 1.0, 0.0).normalize().to_array());
            }
        }
        let grid = SurfaceGrid::build(&pts, &nrms, 2.0, 40.0);
        let skin: Vec<SkinPoint> = (0..1024)
            .map(|i| SkinPoint {
                pos: [(i % 32) as f32 * 2.0 - 31.0, 0.0, (i / 32) as f32 * 2.0 - 31.0],
                normal_oct: encode_oct_normal(Vec3::Y),
            })
            .collect();
        for k in 0..40 {
            let r = rodrigues(Vec3::new(0.0, 0.0, -0.3 + 0.015 * k as f32));
            let t = Vec3::new(-12.0 + 0.6 * k as f32, 3.0, 4.0);
            let start = score_points_full(&grid, &skin, 4.0, r, t, 5.0, 7.0, 0.8).0;
            if let Some((r1, t1, end_ret, _, _)) =
                refine_analytic_icp(&grid, Vec3::ZERO, &skin, 4.0, r, t, false, CRIT)
            {
                let end = score_points_full(&grid, &skin, 4.0, r1, t1, 5.0, 7.0, 0.8).0;
                assert!((end - end_ret).abs() < 1e-4, "returned score mismatch: {end} vs {end_ret}");
                assert!(end >= start, "start {k}: {start} -> {end}");
            }
        }
    }
}
