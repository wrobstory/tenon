//! Direct C99 ABI bindings to the Laminate-compiled Tenon kernels (`generated/*/kernel.h`).
//! Every struct size is statically asserted against Laminate's `_Static_assert` ABI sizes.

use anyhow::{Result, bail};

pub const LAM_FAULT_NONE: u32 = 0;
pub const LAM_FAULT_DIV_ZERO: u32 = 1 << 0;
pub const LAM_FAULT_DOMAIN: u32 = 1 << 1;
pub const LAM_FAULT_NONFINITE: u32 = 1 << 2;
pub const LAM_FAULT_OOB: u32 = 1 << 3;
pub const LAM_FAULT_NOCONVERGE: u32 = 1 << 4;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamVec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}
const _: () = assert!(std::mem::size_of::<LamVec3>() == 24);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamCoarseTask {
    pub r0: LamVec3,
    pub r1: LamVec3,
    pub r2: LamVec3,
    pub t: LamVec3,
    pub pt_off: i32,
    pub pt_len: i32,
    pub tol: f64,
    pub off2: f64,
    pub half_pt_area: f64,
}
const _: () = assert!(std::mem::size_of::<LamCoarseTask>() == 128);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamFineScoreTask {
    pub r0: LamVec3,
    pub r1: LamVec3,
    pub r2: LamVec3,
    pub t: LamVec3,
    pub pt_off: i32,
    pub pt_len: i32,
    pub tol: f64,
    pub off2: f64,
    pub out_pen: f64,
    pub half_pt_area: f64,
}
const _: () = assert!(std::mem::size_of::<LamFineScoreTask>() == 136);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamSurfSite {
    pub px: f64,
    pub py: f64,
    pub pz: f64,
    pub nx: f64,
    pub ny: f64,
    pub nz: f64,
}
const _: () = assert!(std::mem::size_of::<LamSurfSite>() == 48);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamGridMeta {
    pub ox: f64,
    pub oy: f64,
    pub oz: f64,
    pub inv_cell: f64,
    pub nx: i32,
    pub ny: i32,
    pub nz: i32,
}
const _: () = assert!(std::mem::size_of::<LamGridMeta>() == 48);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamFineScoreOut {
    pub score: f64,
    pub good: f64,
    pub out: f64,
}
const _: () = assert!(std::mem::size_of::<LamFineScoreOut>() == 24);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamPose6 {
    pub rx: f64,
    pub ry: f64,
    pub rz: f64,
    pub tx: f64,
    pub ty: f64,
    pub tz: f64,
}
const _: () = assert!(std::mem::size_of::<LamPose6>() == 48);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamSampleObs {
    pub part_idx: i32,
    pub lx: f64,
    pub ly: f64,
    pub lz: f64,
    pub lnx: f64,
    pub lny: f64,
    pub lnz: f64,
    pub sx: f64,
    pub sy: f64,
    pub sz: f64,
    pub snx: f64,
    pub sny: f64,
    pub snz: f64,
    pub weight: f64,
}
const _: () = assert!(std::mem::size_of::<LamSampleObs>() == 112);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamSocketPair {
    pub part_a: i32,
    pub ax: f64,
    pub ay: f64,
    pub az: f64,
    pub anx: f64,
    pub any: f64,
    pub anz: f64,
    pub part_b: i32,
    pub bx: f64,
    pub by: f64,
    pub bz: f64,
    pub bnx: f64,
    pub bny: f64,
    pub bnz: f64,
    pub pos_weight: f64,
    pub axis_weight: f64,
}
const _: () = assert!(std::mem::size_of::<LamSocketPair>() == 128);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamCreasePull {
    pub part_idx: i32,
    pub lx: f64,
    pub ly: f64,
    pub lz: f64,
    pub tx: f64,
    pub ty: f64,
    pub tz: f64,
    pub weight: f64,
}
const _: () = assert!(std::mem::size_of::<LamCreasePull>() == 64);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamClearancePair {
    pub part_a: i32,
    pub ax: f64,
    pub ay: f64,
    pub az: f64,
    pub part_b: i32,
    pub bx: f64,
    pub by: f64,
    pub bz: f64,
    pub min_dist: f64,
    pub weight: f64,
}
const _: () = assert!(std::mem::size_of::<LamClearancePair>() == 80);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamObstaclePush {
    pub part_idx: i32,
    pub lx: f64,
    pub ly: f64,
    pub lz: f64,
    pub px: f64,
    pub py: f64,
    pub pz: f64,
    pub nx: f64,
    pub ny: f64,
    pub nz: f64,
    pub margin: f64,
    pub weight: f64,
}
const _: () = assert!(std::mem::size_of::<LamObstaclePush>() == 96);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamCoverObs {
    pub part_idx: i32,
    pub lx: f64,
    pub ly: f64,
    pub lz: f64,
    pub sx: f64,
    pub sy: f64,
    pub sz: f64,
    pub inv_sigma2: f64,
    pub weight: f64,
}
const _: () = assert!(std::mem::size_of::<LamCoverObs>() == 72);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamOptWeights {
    pub huber_delta: f64,
    pub out_margin: f64,
    pub out_weight: f64,
    pub norm_weight: f64,
    pub reg_weight: f64,
}
const _: () = assert!(std::mem::size_of::<LamOptWeights>() == 40);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamSampleObsCot {
    pub lx: f64,
    pub ly: f64,
    pub lz: f64,
    pub lnx: f64,
    pub lny: f64,
    pub lnz: f64,
    pub sx: f64,
    pub sy: f64,
    pub sz: f64,
    pub snx: f64,
    pub sny: f64,
    pub snz: f64,
    pub weight: f64,
}
const _: () = assert!(std::mem::size_of::<LamSampleObsCot>() == 104);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamSocketPairCot {
    pub ax: f64,
    pub ay: f64,
    pub az: f64,
    pub anx: f64,
    pub any: f64,
    pub anz: f64,
    pub bx: f64,
    pub by: f64,
    pub bz: f64,
    pub bnx: f64,
    pub bny: f64,
    pub bnz: f64,
    pub pos_weight: f64,
    pub axis_weight: f64,
}
const _: () = assert!(std::mem::size_of::<LamSocketPairCot>() == 112);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamCreasePullCot {
    pub lx: f64,
    pub ly: f64,
    pub lz: f64,
    pub tx: f64,
    pub ty: f64,
    pub tz: f64,
    pub weight: f64,
}
const _: () = assert!(std::mem::size_of::<LamCreasePullCot>() == 56);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamClearancePairCot {
    pub ax: f64,
    pub ay: f64,
    pub az: f64,
    pub bx: f64,
    pub by: f64,
    pub bz: f64,
    pub min_dist: f64,
    pub weight: f64,
}
const _: () = assert!(std::mem::size_of::<LamClearancePairCot>() == 64);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamObstaclePushCot {
    pub lx: f64,
    pub ly: f64,
    pub lz: f64,
    pub px: f64,
    pub py: f64,
    pub pz: f64,
    pub nx: f64,
    pub ny: f64,
    pub nz: f64,
    pub margin: f64,
    pub weight: f64,
}
const _: () = assert!(std::mem::size_of::<LamObstaclePushCot>() == 88);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LamCoverObsCot {
    pub lx: f64,
    pub ly: f64,
    pub lz: f64,
    pub sx: f64,
    pub sy: f64,
    pub sz: f64,
    pub inv_sigma2: f64,
    pub weight: f64,
}
const _: () = assert!(std::mem::size_of::<LamCoverObsCot>() == 64);

unsafe extern "C" {
    fn lam_tenon__coarseScreen(
        dim_t: i32,
        dim_p: i32,
        dim_g: i32,
        dim_s: i32,
        in_tasks: *const LamCoarseTask,
        in_coarse_pts: *const LamSurfSite,
        in_grid_idx: *const i32,
        in_sites: *const LamSurfSite,
        in_meta: LamGridMeta,
        out_0: *mut f64,
        fault_bits: *mut u32,
    );

    fn lam_tenon__fineScore(
        dim_t: i32,
        dim_p: i32,
        dim_g: i32,
        dim_s: i32,
        in_tasks: *const LamFineScoreTask,
        in_fine_pts: *const LamSurfSite,
        in_grid_idx: *const i32,
        in_sites: *const LamSurfSite,
        in_meta: LamGridMeta,
        out_0: *mut LamFineScoreOut,
        fault_bits: *mut u32,
    );

    fn lam_tenon__assemblyEnergy(
        dim_k: i32,
        dim_m: i32,
        dim_c: i32,
        dim_e: i32,
        dim_q: i32,
        dim_o: i32,
        dim_v: i32,
        in_poses: *const LamPose6,
        in_init_poses: *const LamPose6,
        in_samples: *const LamSampleObs,
        in_sockets: *const LamSocketPair,
        in_creases: *const LamCreasePull,
        in_clearances: *const LamClearancePair,
        in_obstacles: *const LamObstaclePush,
        in_covers: *const LamCoverObs,
        in_weights: LamOptWeights,
        out_0: *mut f64,
        fault_bits: *mut u32,
    );

    fn lam_tenon__assemblyEnergy__vjp(
        dim_k: i32,
        dim_m: i32,
        dim_c: i32,
        dim_e: i32,
        dim_q: i32,
        dim_o: i32,
        dim_v: i32,
        in_poses: *const LamPose6,
        in_init_poses: *const LamPose6,
        in_samples: *const LamSampleObs,
        in_sockets: *const LamSocketPair,
        in_creases: *const LamCreasePull,
        in_clearances: *const LamClearancePair,
        in_obstacles: *const LamObstaclePush,
        in_covers: *const LamCoverObs,
        in_weights: LamOptWeights,
        in_d_out: f64,
        out_poses: *mut LamPose6,
        out_init_poses: *mut LamPose6,
        out_samples: *mut LamSampleObsCot,
        out_sockets: *mut LamSocketPairCot,
        out_creases: *mut LamCreasePullCot,
        out_clearances: *mut LamClearancePairCot,
        out_obstacles: *mut LamObstaclePushCot,
        out_covers: *mut LamCoverObsCot,
        out_weights: *mut LamOptWeights,
        fault_bits: *mut u32,
    );
}

fn check_fault(name: &str, fault_bits: u32) -> Result<()> {
    if fault_bits == LAM_FAULT_NONE {
        return Ok(());
    }
    let mut flags = Vec::new();
    if fault_bits & LAM_FAULT_DIV_ZERO != 0 {
        flags.push("DIV_ZERO");
    }
    if fault_bits & LAM_FAULT_DOMAIN != 0 {
        flags.push("DOMAIN");
    }
    if fault_bits & LAM_FAULT_NONFINITE != 0 {
        flags.push("NONFINITE");
    }
    if fault_bits & LAM_FAULT_OOB != 0 {
        flags.push("OOB");
    }
    if fault_bits & LAM_FAULT_NOCONVERGE != 0 {
        flags.push("NOCONVERGE");
    }
    bail!(
        "Laminate kernel `{name}` reported fault_bits=0x{fault_bits:x} ({})",
        flags.join("|")
    )
}

#[inline]
fn ptr_or_dummy<T>(slice: &[T], dummy: &T) -> *const T {
    if slice.is_empty() {
        dummy as *const T
    } else {
        slice.as_ptr()
    }
}

#[inline]
fn mut_ptr_or_dummy<T>(slice: &mut [T], dummy: &mut T) -> *mut T {
    if slice.is_empty() {
        dummy as *mut T
    } else {
        slice.as_mut_ptr()
    }
}

pub fn call_coarse_screen(
    tasks: &[LamCoarseTask],
    coarse_pts: &[LamSurfSite],
    grid_idx: &[i32],
    sites: &[LamSurfSite],
    meta: LamGridMeta,
) -> Result<Vec<f32>> {
    if tasks.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = vec![0.0f64; tasks.len()];
    let mut faults = 0u32;
    let d_pt = LamSurfSite::default();
    let d_idx = 0i32;
    unsafe {
        lam_tenon__coarseScreen(
            tasks.len() as i32,
            coarse_pts.len() as i32,
            grid_idx.len() as i32,
            sites.len() as i32,
            tasks.as_ptr(),
            ptr_or_dummy(coarse_pts, &d_pt),
            ptr_or_dummy(grid_idx, &d_idx),
            ptr_or_dummy(sites, &d_pt),
            meta,
            out.as_mut_ptr(),
            &mut faults,
        );
    }
    check_fault("coarseScreen", faults)?;
    Ok(out.into_iter().map(|v| v as f32).collect())
}

pub fn call_fine_score(
    tasks: &[LamFineScoreTask],
    fine_pts: &[LamSurfSite],
    grid_idx: &[i32],
    sites: &[LamSurfSite],
    meta: LamGridMeta,
) -> Result<Vec<LamFineScoreOut>> {
    if tasks.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = vec![LamFineScoreOut::default(); tasks.len()];
    let mut faults = 0u32;
    let d_pt = LamSurfSite::default();
    let d_idx = 0i32;
    unsafe {
        lam_tenon__fineScore(
            tasks.len() as i32,
            fine_pts.len() as i32,
            grid_idx.len() as i32,
            sites.len() as i32,
            tasks.as_ptr(),
            ptr_or_dummy(fine_pts, &d_pt),
            ptr_or_dummy(grid_idx, &d_idx),
            ptr_or_dummy(sites, &d_pt),
            meta,
            out.as_mut_ptr(),
            &mut faults,
        );
    }
    check_fault("fineScore", faults)?;
    Ok(out)
}

/// Reusable scratch buffers for zero-allocation repeated calls to `assemblyEnergy.vjp`.
#[derive(Default)]
pub struct AssemblyVjpScratch {
    pub grad_poses: Vec<LamPose6>,
    pub grad_init_poses: Vec<LamPose6>,
    pub grad_samples: Vec<LamSampleObsCot>,
    pub grad_sockets: Vec<LamSocketPairCot>,
    pub grad_creases: Vec<LamCreasePullCot>,
    pub grad_clearances: Vec<LamClearancePairCot>,
    pub grad_obstacles: Vec<LamObstaclePushCot>,
    pub grad_covers: Vec<LamCoverObsCot>,
    pub grad_weights: LamOptWeights,
}

impl AssemblyVjpScratch {
    #[allow(clippy::too_many_arguments)]
    pub fn resize_for(
        &mut self,
        k: usize,
        m: usize,
        c: usize,
        e: usize,
        q: usize,
        o: usize,
        v: usize,
    ) {
        self.grad_poses.resize(k, LamPose6::default());
        self.grad_init_poses.resize(k, LamPose6::default());
        self.grad_samples.resize(m, LamSampleObsCot::default());
        self.grad_sockets.resize(c, LamSocketPairCot::default());
        self.grad_creases.resize(e, LamCreasePullCot::default());
        self.grad_clearances.resize(q, LamClearancePairCot::default());
        self.grad_obstacles.resize(o, LamObstaclePushCot::default());
        self.grad_covers.resize(v, LamCoverObsCot::default());
    }
}

#[allow(clippy::too_many_arguments)]
pub fn call_assembly_energy(
    poses: &[LamPose6],
    init_poses: &[LamPose6],
    samples: &[LamSampleObs],
    sockets: &[LamSocketPair],
    creases: &[LamCreasePull],
    clearances: &[LamClearancePair],
    obstacles: &[LamObstaclePush],
    covers: &[LamCoverObs],
    weights: LamOptWeights,
) -> Result<f64> {
    if poses.len() != init_poses.len() {
        bail!("poses length {} != init_poses length {}", poses.len(), init_poses.len());
    }
    let mut energy = 0.0f64;
    let mut faults = 0u32;
    let d_pose = LamPose6::default();
    let d_samp = LamSampleObs::default();
    let d_sock = LamSocketPair::default();
    let d_cr = LamCreasePull::default();
    let d_cl = LamClearancePair::default();
    let d_ob = LamObstaclePush::default();
    let d_cv = LamCoverObs::default();
    unsafe {
        lam_tenon__assemblyEnergy(
            poses.len() as i32,
            samples.len() as i32,
            sockets.len() as i32,
            creases.len() as i32,
            clearances.len() as i32,
            obstacles.len() as i32,
            covers.len() as i32,
            ptr_or_dummy(poses, &d_pose),
            ptr_or_dummy(init_poses, &d_pose),
            ptr_or_dummy(samples, &d_samp),
            ptr_or_dummy(sockets, &d_sock),
            ptr_or_dummy(creases, &d_cr),
            ptr_or_dummy(clearances, &d_cl),
            ptr_or_dummy(obstacles, &d_ob),
            ptr_or_dummy(covers, &d_cv),
            weights,
            &mut energy,
            &mut faults,
        );
    }
    check_fault("assemblyEnergy", faults)?;
    Ok(energy)
}

#[allow(clippy::too_many_arguments)]
pub fn call_assembly_energy_vjp<'a>(
    poses: &[LamPose6],
    init_poses: &[LamPose6],
    samples: &[LamSampleObs],
    sockets: &[LamSocketPair],
    creases: &[LamCreasePull],
    clearances: &[LamClearancePair],
    obstacles: &[LamObstaclePush],
    covers: &[LamCoverObs],
    weights: LamOptWeights,
    scratch: &'a mut AssemblyVjpScratch,
) -> Result<&'a [LamPose6]> {
    if poses.len() != init_poses.len() {
        bail!("poses length {} != init_poses length {}", poses.len(), init_poses.len());
    }
    scratch.resize_for(
        poses.len(),
        samples.len(),
        sockets.len(),
        creases.len(),
        clearances.len(),
        obstacles.len(),
        covers.len(),
    );

    let mut faults = 0u32;
    let d_pose = LamPose6::default();
    let d_samp = LamSampleObs::default();
    let d_sock = LamSocketPair::default();
    let d_cr = LamCreasePull::default();
    let d_cl = LamClearancePair::default();
    let d_ob = LamObstaclePush::default();
    let d_cv = LamCoverObs::default();

    let mut dm_pose = LamPose6::default();
    let mut dm_pose2 = LamPose6::default();
    let mut dm_samp = LamSampleObsCot::default();
    let mut dm_sock = LamSocketPairCot::default();
    let mut dm_cr = LamCreasePullCot::default();
    let mut dm_cl = LamClearancePairCot::default();
    let mut dm_ob = LamObstaclePushCot::default();
    let mut dm_cv = LamCoverObsCot::default();

    unsafe {
        lam_tenon__assemblyEnergy__vjp(
            poses.len() as i32,
            samples.len() as i32,
            sockets.len() as i32,
            creases.len() as i32,
            clearances.len() as i32,
            obstacles.len() as i32,
            covers.len() as i32,
            ptr_or_dummy(poses, &d_pose),
            ptr_or_dummy(init_poses, &d_pose),
            ptr_or_dummy(samples, &d_samp),
            ptr_or_dummy(sockets, &d_sock),
            ptr_or_dummy(creases, &d_cr),
            ptr_or_dummy(clearances, &d_cl),
            ptr_or_dummy(obstacles, &d_ob),
            ptr_or_dummy(covers, &d_cv),
            weights,
            1.0,
            mut_ptr_or_dummy(&mut scratch.grad_poses, &mut dm_pose),
            mut_ptr_or_dummy(&mut scratch.grad_init_poses, &mut dm_pose2),
            mut_ptr_or_dummy(&mut scratch.grad_samples, &mut dm_samp),
            mut_ptr_or_dummy(&mut scratch.grad_sockets, &mut dm_sock),
            mut_ptr_or_dummy(&mut scratch.grad_creases, &mut dm_cr),
            mut_ptr_or_dummy(&mut scratch.grad_clearances, &mut dm_cl),
            mut_ptr_or_dummy(&mut scratch.grad_obstacles, &mut dm_ob),
            mut_ptr_or_dummy(&mut scratch.grad_covers, &mut dm_cv),
            &mut scratch.grad_weights,
            &mut faults,
        );
    }
    check_fault("assemblyEnergy.vjp", faults)?;
    Ok(&scratch.grad_poses)
}
