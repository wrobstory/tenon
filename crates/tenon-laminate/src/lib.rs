//! Laminate-powered `ComputeBackend` (`tenon-laminate`) and `@grad` differentiable multi-part
//! LEGO pose optimizer.
//!
//! - `LaminateBackend`: executes single-source Laminate `.lam`/`.lay` kernels (`coarseScreen` and
//!   `fineScore`, compiled to multi-threaded C99 and verified across VM / C99 / c-emu / Apple Metal)
//!   behind Tenon's `ComputeBackend` trait.
//! - `optimizer`: multi-part joint 6-DOF LEGO pose optimizer driven by Laminate's compiler-synthesized
//!   reverse-mode AD kernel `lam_tenon__assemblyEnergy__vjp`.

pub mod ffi;
pub mod optimizer;

use anyhow::Result;
use tenon_atlas::{Atlas, SkinPoint, decode_oct_normal};
use tenon_core::{
    CoarsePoseTask, ComputeBackend, PreparedSurface, RefineResult, RefineTask, SurfaceGrid,
};
use tenon_cpu::{ScoreCriteria, refine_analytic_icp};
use ffi::{
    LamCoarseTask, LamFineScoreTask, LamGridMeta, LamSurfSite, LamVec3, call_coarse_screen,
    call_fine_score,
};
use glam::{Mat3, Vec3};
use rayon::prelude::*;
use std::any::Any;
use std::sync::{Arc, Mutex};

/// Fixed sample count of the compiled Laminate `fineScore` kernel (see `laminate/tenon.lay`).
const FINE_KERNEL_POINTS: usize = 256;

pub use optimizer::{
    AssemblyOptConfig, AssemblyOptProblem, AssemblyOptReport, AssemblyPartSpec,
    ClearanceConstraintSpec, CreaseConstraintSpec, OptimizedPartResult, SocketConstraintSpec,
    SocketGapSummary, TargetSurfaceSpec, axis_angle_to_mat3, mat3_to_axis_angle, optimize_assembly,
    optimize_assembly_with_grids, optimize_assembly_with_grids_and_obstacles,
};

struct LaminatePreparedSurface {
    grid: SurfaceGrid,
    grid_idx: Vec<i32>,
    sites: Vec<LamSurfSite>,
    meta: LamGridMeta,
}

impl PreparedSurface for LaminatePreparedSurface {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn grid(&self) -> &SurfaceGrid {
        &self.grid
    }
}

struct CachedAtlasPoints {
    atlas_uid: u64,
    coarse: Vec<LamSurfSite>,
    fine: Vec<LamSurfSite>,
}

/// Optional `ComputeBackend` powered by Laminate-compiled C99 kernels (auto-threaded on macOS P-cores
/// and Linux pthreads). Uses `lam_tenon__coarseScreen` for coarse screening and
/// `lam_tenon__fineScore` for fine evaluation after analytic ICP refinement.
pub struct LaminateBackend {
    atlas_cache: Mutex<Option<Arc<CachedAtlasPoints>>>,
}

impl Default for LaminateBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl LaminateBackend {
    pub fn new() -> Self {
        Self {
            atlas_cache: Mutex::new(None),
        }
    }

    fn unpack_points(pts: &[SkinPoint]) -> Vec<LamSurfSite> {
        pts.par_iter()
            .map(|p| {
                let n = p.normal();
                LamSurfSite {
                    px: p.pos[0] as f64,
                    py: p.pos[1] as f64,
                    pz: p.pos[2] as f64,
                    nx: n.x as f64,
                    ny: n.y as f64,
                    nz: n.z as f64,
                }
            })
            .collect()
    }

    fn atlas_points(&self, atlas: &Atlas) -> Arc<CachedAtlasPoints> {
        let mut guard = self.atlas_cache.lock().unwrap();
        if let Some(ref cached) = *guard {
            if cached.atlas_uid == atlas.uid() {
                return Arc::clone(cached);
            }
        }
        let cached = Arc::new(CachedAtlasPoints {
            atlas_uid: atlas.uid(),
            coarse: Self::unpack_points(atlas.coarse_points()),
            fine: Self::unpack_points(atlas.fine_points()),
        });
        *guard = Some(Arc::clone(&cached));
        cached
    }
}

impl ComputeBackend for LaminateBackend {
    fn name(&self) -> &'static str {
        "laminate-c99"
    }

    fn prepare_surface(
        &self,
        points: &[[f32; 3]],
        normals: &[[f32; 3]],
        cell: f32,
        pad: f32,
    ) -> Result<Box<dyn PreparedSurface>> {
        let grid = SurfaceGrid::try_build(points, normals, cell, pad)?;
        if grid.dims[0] > 512 || grid.dims[1] > 512 || grid.dims[2] > 512 {
            anyhow::bail!(
                "Laminate grid indexing supports dims up to 512 per axis (got {:?})",
                grid.dims
            );
        }
        let grid_idx: Vec<i32> = grid.indices.iter().map(|&v| v as i32).collect();
        let sites: Vec<LamSurfSite> = grid
            .sites
            .iter()
            .map(|s| {
                let n = decode_oct_normal(s.normal_oct);
                LamSurfSite {
                    px: s.pos[0] as f64,
                    py: s.pos[1] as f64,
                    pz: s.pos[2] as f64,
                    nx: n.x as f64,
                    ny: n.y as f64,
                    nz: n.z as f64,
                }
            })
            .collect();
        let meta = LamGridMeta {
            ox: grid.origin[0] as f64,
            oy: grid.origin[1] as f64,
            oz: grid.origin[2] as f64,
            inv_cell: grid.inv_cell as f64,
            nx: grid.dims[0] as i32,
            ny: grid.dims[1] as i32,
            nz: grid.dims[2] as i32,
        };
        Ok(Box::new(LaminatePreparedSurface {
            grid,
            grid_idx,
            sites,
            meta,
        }))
    }

    fn score_coarse(
        &self,
        atlas: &Atlas,
        surface: &dyn PreparedSurface,
        tasks: &[CoarsePoseTask],
    ) -> Result<Vec<f32>> {
        let surf = surface
            .as_any()
            .downcast_ref::<LaminatePreparedSurface>()
            .ok_or_else(|| anyhow::anyhow!("PreparedSurface was not created by LaminateBackend"))?;
        let cached = self.atlas_points(atlas);

        let lam_tasks: Vec<LamCoarseTask> = tasks
            .par_iter()
            .map(|t| LamCoarseTask {
                r0: LamVec3 {
                    x: t.r0[0] as f64,
                    y: t.r0[1] as f64,
                    z: t.r0[2] as f64,
                },
                r1: LamVec3 {
                    x: t.r1[0] as f64,
                    y: t.r1[1] as f64,
                    z: t.r1[2] as f64,
                },
                r2: LamVec3 {
                    x: t.r2[0] as f64,
                    y: t.r2[1] as f64,
                    z: t.r2[2] as f64,
                },
                t: LamVec3 {
                    x: t.t[0] as f64,
                    y: t.t[1] as f64,
                    z: t.t[2] as f64,
                },
                pt_off: t.meta[0] as i32,
                pt_len: t.meta[1] as i32,
                tol: t.r0[3] as f64,
                off2: t.r1[3] as f64,
                half_pt_area: t.r2[3] as f64,
            })
            .collect();

        call_coarse_screen(&lam_tasks, &cached.coarse, &surf.grid_idx, &surf.sites, surf.meta)
    }

    fn refine_batch(
        &self,
        atlas: &Atlas,
        surface: &dyn PreparedSurface,
        tasks: &[RefineTask],
        symmetric: bool,
    ) -> Result<Vec<RefineResult>> {
        let surf = surface
            .as_any()
            .downcast_ref::<LaminatePreparedSurface>()
            .ok_or_else(|| anyhow::anyhow!("PreparedSurface was not created by LaminateBackend"))?;
        let cached = self.atlas_points(atlas);
        let all_fine = atlas.fine_points();

        // Step 1: Run analytic ICP refinement per task
        let refined: Vec<Option<(Mat3, Vec3)>> = tasks
            .par_iter()
            .map(|task| {
                let fine_off = task.meta[0] as usize;
                let fine_len = task.meta[1] as usize;
                let pts = &all_fine[fine_off..fine_off + fine_len];
                let r0 = Mat3::from_cols(
                    Vec3::new(task.r0[0], task.r1[0], task.r2[0]),
                    Vec3::new(task.r0[1], task.r1[1], task.r2[1]),
                    Vec3::new(task.r0[2], task.r1[2], task.r2[2]),
                );
                let t0 = Vec3::new(task.t_area[0], task.t_area[1], task.t_area[2]);
                let center_local =
                    Vec3::new(task.center_sym[0], task.center_sym[1], task.center_sym[2]);
                refine_analytic_icp(
                    &surf.grid,
                    center_local,
                    pts,
                    task.t_area[3],
                    r0,
                    t0,
                    symmetric,
                    ScoreCriteria {
                        tol: task.r0[3],
                        off: task.r1[3],
                        out_penalty: task.r2[3],
                    },
                )
                .map(|(r, t, _, _, _)| (r, t))
            })
            .collect();

        // Step 2: Score all surviving refined poses in one batch via Laminate `fineScore`!
        let mut score_tasks = Vec::with_capacity(tasks.len());
        let mut surviving_indices = Vec::with_capacity(tasks.len());
        for (idx, (task, pose)) in tasks.iter().zip(refined.iter()).enumerate() {
            if let Some((r_ref, t_ref)) = pose {
                let off = task.r1[3] as f64;
                let base = LamFineScoreTask {
                    r0: LamVec3 {
                        x: r_ref.x_axis.x as f64,
                        y: r_ref.y_axis.x as f64,
                        z: r_ref.z_axis.x as f64,
                    },
                    r1: LamVec3 {
                        x: r_ref.x_axis.y as f64,
                        y: r_ref.y_axis.y as f64,
                        z: r_ref.z_axis.y as f64,
                    },
                    r2: LamVec3 {
                        x: r_ref.x_axis.z as f64,
                        y: r_ref.y_axis.z as f64,
                        z: r_ref.z_axis.z as f64,
                    },
                    t: LamVec3 {
                        x: t_ref.x as f64,
                        y: t_ref.y as f64,
                        z: t_ref.z as f64,
                    },
                    pt_off: task.meta[0] as i32,
                    pt_len: task.meta[1] as i32,
                    tol: task.r0[3] as f64,
                    off2: off * off,
                    out_pen: task.r2[3] as f64,
                    half_pt_area: 0.5 * (task.t_area[3] as f64),
                };
                // The compiled `fineScore` kernel reads at most 256 points per task: hand it the
                // skin in blocks and add the areas up below.
                for start in (0..base.pt_len).step_by(FINE_KERNEL_POINTS) {
                    score_tasks.push(LamFineScoreTask {
                        pt_off: base.pt_off + start,
                        pt_len: (base.pt_len - start).min(FINE_KERNEL_POINTS as i32),
                        ..base
                    });
                    surviving_indices.push(idx);
                }
            }
        }

        let fine_outs = call_fine_score(
            &score_tasks,
            &cached.fine,
            &surf.grid_idx,
            &surf.sites,
            surf.meta,
        )?;

        let mut results: Vec<RefineResult> = tasks
            .iter()
            .map(|task| RefineResult {
                scores: [0.0; 4],
                r0: [0.0; 4],
                r1: [0.0; 4],
                r2: [0.0; 4],
                t_part: [0.0, 0.0, 0.0, f32::from_bits(task.meta[2])],
            })
            .collect();

        for (&orig_idx, fo) in surviving_indices.iter().zip(fine_outs.iter()) {
            let (r_ref, t_ref) = refined[orig_idx].unwrap();
            let part_idx = tasks[orig_idx].meta[2];
            let prev = results[orig_idx].scores;
            results[orig_idx] = RefineResult {
                scores: [
                    prev[0] + fo.score as f32,
                    prev[1] + fo.good as f32,
                    prev[2] + fo.out as f32,
                    1.0,
                ],
                r0: [r_ref.x_axis.x, r_ref.y_axis.x, r_ref.z_axis.x, 0.0],
                r1: [r_ref.x_axis.y, r_ref.y_axis.y, r_ref.z_axis.y, 0.0],
                r2: [r_ref.x_axis.z, r_ref.y_axis.z, r_ref.z_axis.z, 0.0],
                t_part: [t_ref.x, t_ref.y, t_ref.z, f32::from_bits(part_idx)],
            };
        }

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::{
        AssemblyVjpScratch, LamClearancePair, LamCoverObs, LamCreasePull, LamObstaclePush,
        LamOptWeights, LamPose6, LamSampleObs, LamSocketPair, call_assembly_energy,
        call_assembly_energy_vjp,
    };
    use glam::DVec3;

    #[test]
    fn test_axis_angle_roundtrip() {
        for w in [
            DVec3::ZERO,
            DVec3::new(1e-5, -2e-5, 3e-5),
            DVec3::new(0.3, -0.7, 0.5),
            DVec3::new(0.0, std::f64::consts::FRAC_PI_2, 0.0),
            DVec3::new(std::f64::consts::PI, 0.0, 0.0),
        ] {
            let r = axis_angle_to_mat3(w);
            let w2 = mat3_to_axis_angle(r);
            let r2 = axis_angle_to_mat3(w2);
            let err = (r.x_axis - r2.x_axis).length()
                + (r.y_axis - r2.y_axis).length()
                + (r.z_axis - r2.z_axis).length();
            assert!(err < 1e-10, "roundtrip failed for {w:?}: err={err}");
        }
    }

    #[test]
    fn test_laminate_vjp_matches_finite_differences_and_closes_socket() {
        // Two parts connected by a stud/antistud socket on a curved surface; verify
        // both VJP accuracy and that Adam using Laminate AD reduces energy & closes socket gap.
        let init_poses = vec![
            LamPose6 { rx: 0.0, ry: 0.0, rz: 0.0, tx: 0.0, ty: 0.0, tz: 0.0 },
            LamPose6 { rx: 0.12, ry: -0.08, rz: 0.06, tx: 22.5, ty: 3.0, tz: -1.5 },
        ];
        let mut poses = init_poses.clone();
        let samples = vec![
            LamSampleObs {
                part_idx: 0, lx: -5.0, ly: 0.0, lz: 0.0, lnx: 0.0, lny: 1.0, lnz: 0.0,
                sx: -5.0, sy: 0.0, sz: 0.0, snx: 0.0, sny: 1.0, snz: 0.0, weight: 1.0,
            },
            LamSampleObs {
                part_idx: 0, lx: 5.0, ly: 0.0, lz: 0.0, lnx: 0.0, lny: 1.0, lnz: 0.0,
                sx: 5.0, sy: 0.0, sz: 0.0, snx: 0.0, sny: 1.0, snz: 0.0, weight: 1.0,
            },
            LamSampleObs {
                part_idx: 1, lx: -5.0, ly: 0.0, lz: 0.0, lnx: 0.0, lny: 1.0, lnz: 0.0,
                sx: 15.0, sy: 0.0, sz: 0.0, snx: 0.0, sny: 1.0, snz: 0.0, weight: 1.0,
            },
            LamSampleObs {
                part_idx: 1, lx: 5.0, ly: 0.0, lz: 0.0, lnx: 0.0, lny: 1.0, lnz: 0.0,
                sx: 25.0, sy: 0.0, sz: 0.0, snx: 0.0, sny: 1.0, snz: 0.0, weight: 1.0,
            },
        ];
        let sockets = vec![LamSocketPair {
            part_a: 0, ax: 10.0, ay: 0.0, az: 0.0, anx: 1.0, any: 0.0, anz: 0.0,
            part_b: 1, bx: -10.0, by: 0.0, bz: 0.0, bnx: -1.0, bny: 0.0, bnz: 0.0,
            pos_weight: 4.0, axis_weight: 80.0,
        }];
        let creases: Vec<LamCreasePull> = Vec::new();
        let clearances: Vec<LamClearancePair> = Vec::new();
        let obstacles: Vec<LamObstaclePush> = Vec::new();
        let covers: Vec<LamCoverObs> = Vec::new();
        let weights = LamOptWeights {
            huber_delta: 3.0,
            out_margin: 1.5,
            out_weight: 2.0,
            norm_weight: 30.0,
            reg_weight: 0.0,
        };

        let e0 = call_assembly_energy(
            &poses, &init_poses, &samples, &sockets, &creases, &clearances, &obstacles, &covers, weights,
        ).unwrap();
        let mut scratch = AssemblyVjpScratch::default();
        let g = call_assembly_energy_vjp(
            &poses, &init_poses, &samples, &sockets, &creases, &clearances, &obstacles, &covers, weights, &mut scratch,
        ).unwrap();

        // Check central FD on part 1's rx and tx
        let h = 1e-6;
        let mut p_plus = poses.clone();
        let mut p_minus = poses.clone();
        p_plus[1].rx += h;
        p_minus[1].rx -= h;
        let fd_rx = (call_assembly_energy(&p_plus, &init_poses, &samples, &sockets, &creases, &clearances, &obstacles, &covers, weights).unwrap()
            - call_assembly_energy(&p_minus, &init_poses, &samples, &sockets, &creases, &clearances, &obstacles, &covers, weights).unwrap())
            / (2.0 * h);
        assert!((g[1].rx - fd_rx).abs() < 1e-6, "vjp rx={} fd={}", g[1].rx, fd_rx);

        // Run 120 Adam steps using ONLY Laminate VJP gradients -> energy should drop near 0!
        let mut m1 = [[0.0f64; 6]; 2];
        let mut m2 = [[0.0f64; 6]; 2];
        for step in 1..=120 {
            let grads = call_assembly_energy_vjp(
                &poses, &init_poses, &samples, &sockets, &creases, &clearances, &obstacles, &covers, weights, &mut scratch,
            ).unwrap();
            let bc1 = 1.0 - 0.85f64.powi(step);
            let bc2 = 1.0 - 0.99f64.powi(step);
            // Keep part 0 fixed, optimize part 1 to mate seamlessly
            let gv = [grads[1].rx, grads[1].ry, grads[1].rz, grads[1].tx, grads[1].ty, grads[1].tz];
            let mut upd = [0.0f64; 6];
            for d in 0..6 {
                m1[1][d] = 0.85 * m1[1][d] + 0.15 * gv[d];
                m2[1][d] = 0.99 * m2[1][d] + 0.01 * gv[d] * gv[d];
                let lr = if d < 3 { 0.02 } else { 0.4 };
                upd[d] = lr * (m1[1][d] / bc1) / ((m2[1][d] / bc2).sqrt() + 1e-8);
            }
            poses[1].rx -= upd[0];
            poses[1].ry -= upd[1];
            poses[1].rz -= upd[2];
            poses[1].tx -= upd[3];
            poses[1].ty -= upd[4];
            poses[1].tz -= upd[5];
        }
        let e_final = call_assembly_energy(
            &poses, &init_poses, &samples, &sockets, &creases, &clearances, &obstacles, &covers, weights,
        ).unwrap();
        assert!(
            e_final < e0 * 1e-3,
            "Laminate AD optimizer should converge near zero: e0={e0} e_final={e_final} pose1={:?}",
            poses[1]
        );
    }

    #[test]
    fn test_auto_clearance_frees_thin_plates_that_cross() {
        use std::fs;
        use tenon_atlas::builder::{BuildConfig, build_atlas};
        use tenon_core::overlap::{DEFAULT_TOLERANCE_LDU, PlacedSolid};
        use tenon_core::row_major_to_mat3;
        use tenon_ldraw::LDrawLibrary;

        // A plate of 160 x 4 x 120 LDU
        let dir = std::env::temp_dir().join(format!("tenon-lam-plates-{}", std::process::id()));
        fs::create_dir_all(dir.join("parts")).unwrap();
        let c = [(-80, -60), (80, -60), (80, 60), (-80, 60)];
        let mut dat = String::from("0 Test Plate\n");
        for i in 0..4 {
            let ((ax, az), (bx, bz)) = (c[i], c[(i + 1) % 4]);
            dat.push_str(&format!("4 16 {ax} 0 {az} {bx} 0 {bz} {bx} 4 {bz} {ax} 4 {az}\n"));
        }
        dat.push_str("4 16 -80 0 -60 80 0 -60 80 0 60 -80 0 60\n4 16 -80 4 60 80 4 60 80 4 -60 -80 4 -60\n");
        fs::write(dir.join("parts/9101.dat"), dat).unwrap();
        let path = dir.join("test.atlas");
        build_atlas(&LDrawLibrary::open(&[&dir]).unwrap(), None, &path, &BuildConfig::default()).unwrap();
        let atlas = Atlas::open(&path).unwrap();

        // Both lie on y = 0 and meet at x = 0, 8 LDU too far; the second is tilted, so that they cross
        // along a line through both faces
        let site = |i: i32| [(i % 81 - 40) as f32 * 4.0, 0.0, (i / 81 - 15) as f32 * 4.0];
        let points: Vec<[f32; 3]> = (0..81 * 31).map(site).collect();
        let normals = vec![[0.0, -1.0, 0.0]; points.len()];
        let part = |x: f32, tilt: f32| AssemblyPartSpec {
            part_id: "9101".into(),
            surface_index: 0,
            rotation: [[1.0, 0.0, 0.0], [0.0, tilt.cos(), -tilt.sin()], [0.0, tilt.sin(), tilt.cos()]],
            translation: [x, 0.0, 0.0],
            locked: false,
            surface_weight: 1.0,
        };
        let overlap = |p: [([[f32; 3]; 3], [f32; 3]); 2]| {
            let [a, b] = p.map(|(rot, pos)| {
                let boxes = atlas.part_boxes(atlas.part_index("9101").unwrap());
                PlacedSolid::new(boxes, row_major_to_mat3(rot), pos.into(), DEFAULT_TOLERANCE_LDU).unwrap()
            });
            a.overlap(glam::Vec3::ZERO, &b, f32::INFINITY)
        };
        for weight in [2.0, 40.0] {
            let parts = vec![part(-76.0, 0.0), part(76.0, 0.15)];
            assert!(overlap([0, 1].map(|i| (parts[i].rotation, parts[i].translation))) > 3.0);
            let problem = AssemblyOptProblem {
                surfaces: vec![TargetSurfaceSpec { points: points.clone(), normals: normals.clone(), cell: 4.0, pad: 32.0 }],
                parts,
                sockets: Vec::new(),
                creases: Vec::new(),
                clearances: Vec::new(),
                obstacles: Vec::new(),
                config: AssemblyOptConfig {
                    auto_clearance: true,
                    auto_clearance_weight: weight,
                    ..Default::default()
                },
            };
            let r = optimize_assembly(&atlas, &problem).unwrap().parts;
            let left = overlap([0, 1].map(|i| (r[i].rotation, r[i].translation)));
            assert!(left < 0.1, "weight {weight}: {left} LDU left, {r:?}");
            // Side by side on the surface, neither lifted off it nor far away
            for p in &r {
                assert!(p.translation[1].abs() < 3.0 && p.delta_translation_ldu < 20.0, "weight {weight}: {p:?}");
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_optimize_assembly_obstacle_sdf_repulsion_and_coverage() {
        use std::fs;
        use tenon_atlas::builder::{BuildConfig, build_atlas};
        use tenon_ldraw::{LDrawLibrary, PlacedPart};

        let dir = std::env::temp_dir().join(format!("tenon-lam-v02-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("parts")).unwrap();

        let r = 20.0f32;
        let h = 20.0f32;
        let c = [(-r, -r), (r, -r), (r, r), (-r, r)];
        let mut dat = String::from("0 Test Block\n");
        for i in 0..4 {
            let ((ax, az), (bx, bz)) = (c[i], c[(i + 1) % 4]);
            dat.push_str(&format!("4 16 {ax} 0 {az} {bx} 0 {bz} {bx} {h} {bz} {ax} {h} {az}\n"));
        }
        dat.push_str(&format!(
            "4 16 -{r} 0 -{r} {r} 0 -{r} {r} 0 {r} -{r} 0 {r}\n\
             4 16 -{r} {h} {r} {r} {h} {r} {r} {h} -{r} -{r} {h} -{r}\n"
        ));
        fs::write(dir.join("parts/9100.dat"), dat).unwrap();

        let atlas_path = dir.join("test.atlas");
        build_atlas(
            &LDrawLibrary::open(&[&dir]).unwrap(),
            None,
            &atlas_path,
            &BuildConfig::default(),
        )
        .unwrap();
        let atlas = Atlas::open(&atlas_path).unwrap();

        let mut pts = Vec::new();
        let mut nrms = Vec::new();
        for ix in -10..=10 {
            for iz in -10..=10 {
                pts.push([ix as f32 * 2.0, 0.0, iz as f32 * 2.0]);
                nrms.push([0.0, -1.0, 0.0]);
            }
        }
        let surface = TargetSurfaceSpec {
            points: pts,
            normals: nrms,
            cell: 4.0,
            pad: 32.0,
        };
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

        // (A) Fixed-obstacle SDF repulsion
        let prob_obs = AssemblyOptProblem {
            surfaces: vec![surface.clone()],
            parts: vec![AssemblyPartSpec {
                part_id: "9100".into(),
                surface_index: 0,
                rotation: eye,
                translation: [10.0, 0.0, 0.0],
                locked: false,
                surface_weight: 0.25,
            }],
            sockets: Vec::new(),
            creases: Vec::new(),
            clearances: Vec::new(),
            obstacles: vec![PlacedPart {
                part_id: "9100".into(),
                color: 4,
                rot: eye,
                pos: [-22.0, 0.0, 0.0],
            }],
            config: AssemblyOptConfig {
                outer_iters: 10,
                inner_steps: 35,
                lr_trans: 1.2,
                obstacle_margin: 1.0,
                obstacle_weight: 25.0,
                reg_weight: 0.0,
                ..Default::default()
            },
        };
        let rep_obs = optimize_assembly(&atlas, &prob_obs).unwrap();
        assert!(
            rep_obs.before_max_obstacle_overlap_ldu > 5.0,
            "expected initial overlap > 5 LDU, got {}",
            rep_obs.before_max_obstacle_overlap_ldu
        );
        assert!(
            rep_obs.after_max_obstacle_overlap_ldu < 0.25,
            "expected obstacle SDF repulsion to clear overlap (< 0.25 LDU), got {} (pos={:?})",
            rep_obs.after_max_obstacle_overlap_ldu,
            rep_obs.parts[0].translation
        );

        // (B) Smooth Gaussian surface coverage pull
        let prob_cov = AssemblyOptProblem {
            surfaces: vec![surface],
            parts: vec![AssemblyPartSpec {
                part_id: "9100".into(),
                surface_index: 0,
                rotation: eye,
                translation: [26.0, 0.0, 0.0],
                locked: false,
                surface_weight: 0.5,
            }],
            sockets: Vec::new(),
            creases: Vec::new(),
            clearances: Vec::new(),
            obstacles: Vec::new(),
            config: AssemblyOptConfig {
                outer_iters: 10,
                inner_steps: 35,
                lr_trans: 1.2,
                cover_weight: 400.0,
                cover_sigma: 16.0,
                reg_weight: 0.0,
                ..Default::default()
            },
        };
        let rep_cov = optimize_assembly(&atlas, &prob_cov).unwrap();
        assert!(
            rep_cov.after_covered > rep_cov.before_covered + 0.15,
            "expected smooth coverage to improve significantly: before={} after={} pos={:?}",
            rep_cov.before_covered,
            rep_cov.after_covered,
            rep_cov.parts[0].translation
        );

        // (C) H2 regression: `auto_clearance: true` pushes two overlapping moving parts apart
        let prob_ac = AssemblyOptProblem {
            surfaces: vec![prob_obs.surfaces[0].clone()],
            parts: vec![
                AssemblyPartSpec {
                    part_id: "9100".into(),
                    surface_index: 0,
                    rotation: eye,
                    translation: [-15.0, 0.0, 0.0],
                    locked: false,
                    surface_weight: 0.2,
                },
                AssemblyPartSpec {
                    part_id: "9100".into(),
                    surface_index: 0,
                    rotation: eye,
                    translation: [15.0, 0.0, 0.0],
                    locked: false,
                    surface_weight: 0.2,
                },
            ],
            sockets: Vec::new(),
            creases: Vec::new(),
            clearances: Vec::new(),
            obstacles: Vec::new(),
            config: AssemblyOptConfig {
                outer_iters: 10,
                inner_steps: 30,
                lr_trans: 1.2,
                auto_clearance: true,
                auto_clearance_weight: 20.0,
                obstacle_margin: 0.5,
                reg_weight: 0.0,
                ..Default::default()
            },
        };
        let rep_ac = optimize_assembly(&atlas, &prob_ac).unwrap();
        let dx_after = (rep_ac.parts[1].translation[0] - rep_ac.parts[0].translation[0]).abs();
        assert!(
            dx_after >= 39.0,
            "auto_clearance should separate overlapping 40-LDU blocks (initial dx=30 -> >=39), got {dx_after}"
        );

        // (D) M16 regression: invalid config & mirrored det<0 rotations must fail cleanly
        let mut bad_cfg = prob_obs.clone();
        bad_cfg.config.huber_delta = 0.0;
        assert!(optimize_assembly(&atlas, &bad_cfg).is_err());
        let mut bad_rot = prob_obs;
        bad_rot.parts[0].rotation = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(optimize_assembly(&atlas, &bad_rot).is_err());

        // (E) Thin curved multi-box shell crossing regression (`auto_clearance_repro`):
        // Two thin 3-LDU-walled curved panels crossing past each other's midplanes must
        // separate cleanly under `auto_clearance: true` without cancelling out.
        let mut shell_dat = String::from("0 Thin Curved Shell\n");
        let n_seg = 12usize;
        let thick = 3.0f32;
        let half_w = 35.0f32;
        let y_of = |z: f32| 0.0025 * z * z;
        for i in 0..n_seg {
            let z0 = -72.0 + (i as f32) * 12.0;
            let z1 = z0 + 12.0;
            let y0 = y_of(z0);
            let y1 = y_of(z1);
            // Top face, bottom face, left/right walls
            shell_dat.push_str(&format!(
                "4 16 -{half_w} {y0} {z0} {half_w} {y0} {z0} {half_w} {y1} {z1} -{half_w} {y1} {z1}\n"
            ));
            shell_dat.push_str(&format!(
                "4 16 -{half_w} {} {z1} {half_w} {} {z1} {half_w} {} {z0} -{half_w} {} {z0}\n",
                y1 + thick, y1 + thick, y0 + thick, y0 + thick
            ));
            shell_dat.push_str(&format!(
                "4 16 -{half_w} {y0} {z0} -{half_w} {y1} {z1} -{half_w} {} {z1} -{half_w} {} {z0}\n",
                y1 + thick, y0 + thick
            ));
            shell_dat.push_str(&format!(
                "4 16 {half_w} {y1} {z1} {half_w} {y0} {z0} {half_w} {} {z0} {half_w} {} {z1}\n",
                y0 + thick, y1 + thick
            ));
            if i == 0 {
                shell_dat.push_str(&format!(
                    "4 16 -{half_w} {y0} {z0} -{half_w} {} {z0} {half_w} {} {z0} {half_w} {y0} {z0}\n",
                    y0 + thick, y0 + thick
                ));
            }
            if i + 1 == n_seg {
                shell_dat.push_str(&format!(
                    "4 16 {half_w} {y1} {z1} {half_w} {} {z1} -{half_w} {} {z1} -{half_w} {y1} {z1}\n",
                    y1 + thick, y1 + thick
                ));
            }
        }
        fs::write(dir.join("parts/9101.dat"), shell_dat).unwrap();
        let atlas2_path = dir.join("test_shell.atlas");
        build_atlas(
            &LDrawLibrary::open(&[&dir]).unwrap(),
            None,
            &atlas2_path,
            &BuildConfig::default(),
        )
        .unwrap();
        let atlas2 = Atlas::open(&atlas2_path).unwrap();
        let p_shell = atlas2.part_index("9101").unwrap();
        assert!(
            atlas2.part_boxes(p_shell).len() > 24,
            "expected curved shell to have >24 solid boxes, got {}",
            atlas2.part_boxes(p_shell).len()
        );

        let mut s_pts = Vec::new();
        let mut s_nrms = Vec::new();
        for ix in -8..=8 {
            for iz in -14..=14 {
                let z = iz as f32 * 5.0;
                s_pts.push([ix as f32 * 5.0, y_of(z), z]);
                s_nrms.push([0.0, -1.0, 0.0]);
            }
        }
        let shell_surf = TargetSurfaceSpec {
            points: s_pts,
            normals: s_nrms,
            cell: 4.0,
            pad: 32.0,
        };
        let rx_pos = glam::Mat3::from_rotation_x(0.16);
        let rx_neg = glam::Mat3::from_rotation_x(-0.16);
        let to_rm = |m: glam::Mat3| {
            [
                [m.x_axis.x, m.y_axis.x, m.z_axis.x],
                [m.x_axis.y, m.y_axis.y, m.z_axis.y],
                [m.x_axis.z, m.y_axis.z, m.z_axis.z],
            ]
        };
        let prob_shell = AssemblyOptProblem {
            surfaces: vec![shell_surf],
            parts: vec![
                AssemblyPartSpec {
                    part_id: "9101".into(),
                    surface_index: 0,
                    rotation: to_rm(rx_pos),
                    translation: [0.0, 0.0, -10.0],
                    locked: false,
                    surface_weight: 0.4,
                },
                AssemblyPartSpec {
                    part_id: "9101".into(),
                    surface_index: 0,
                    rotation: to_rm(rx_neg),
                    translation: [0.0, 1.0, 10.0],
                    locked: false,
                    surface_weight: 0.4,
                },
            ],
            sockets: Vec::new(),
            creases: Vec::new(),
            clearances: Vec::new(),
            obstacles: Vec::new(),
            config: AssemblyOptConfig {
                outer_iters: 8,
                inner_steps: 35,
                auto_clearance: true,
                auto_clearance_weight: 40.0,
                obstacle_margin: 0.5,
                ..Default::default()
            },
        };
        let solid_before_0 = tenon_core::overlap::PlacedSolid::new(
            atlas2.part_boxes(p_shell),
            rx_pos,
            glam::Vec3::new(0.0, 0.0, -10.0),
            tenon_core::overlap::DEFAULT_TOLERANCE_LDU,
        )
        .unwrap();
        let solid_before_1 = tenon_core::overlap::PlacedSolid::new(
            atlas2.part_boxes(p_shell),
            rx_neg,
            glam::Vec3::new(0.0, 1.0, 10.0),
            tenon_core::overlap::DEFAULT_TOLERANCE_LDU,
        )
        .unwrap();
        let ov_before = solid_before_0.overlap(glam::Vec3::ZERO, &solid_before_1, f32::INFINITY);
        assert!(ov_before > 1.5, "expected crossed thin shells to overlap > 1.5 LDU, got {ov_before}");

        let rep_shell = optimize_assembly(&atlas2, &prob_shell).unwrap();
        let solid_after_0 = tenon_core::overlap::PlacedSolid::new(
            atlas2.part_boxes(p_shell),
            tenon_core::row_major_to_mat3(rep_shell.parts[0].rotation),
            glam::Vec3::from_array(rep_shell.parts[0].translation),
            tenon_core::overlap::DEFAULT_TOLERANCE_LDU,
        )
        .unwrap();
        let solid_after_1 = tenon_core::overlap::PlacedSolid::new(
            atlas2.part_boxes(p_shell),
            tenon_core::row_major_to_mat3(rep_shell.parts[1].rotation),
            glam::Vec3::from_array(rep_shell.parts[1].translation),
            tenon_core::overlap::DEFAULT_TOLERANCE_LDU,
        )
        .unwrap();
        let ov_after = solid_after_0.overlap(glam::Vec3::ZERO, &solid_after_1, f32::INFINITY);
        assert!(
            ov_after < 0.25,
            "auto_clearance should separate crossed thin curved shells (before={ov_before:.2} -> after={ov_after:.2} LDU)"
        );
        assert!(serde_json::from_str::<AssemblyOptConfig>(r#"{"cover_wieght": 1.0}"#).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
