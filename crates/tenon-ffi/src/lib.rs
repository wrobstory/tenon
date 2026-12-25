//! Hardened C-ABI dynamic library (`libtenon`) for zero-copy Python/NumPy, Swift, C++,
//! and multi-language FFI.
//!
//! Safety guarantees:
//! - Every `unsafe extern "C"` entrypoint wraps execution in `catch_unwind` (never aborts host)
//! - Private per-engine `rayon::ThreadPool` (never hijacks the host's global thread pool)
//! - Strict backend name validation (`"auto"`, `"metal"`, `"cpu"`) + thread-local `tenon_last_error()`
//! - Persistent `TenonPreparedSurface` handles for repeated queries without rebuilding the Voronoi grid

use anyhow::{Result, bail};
use tenon_atlas::Atlas;
use tenon_core::{
    ComputeBackend, PartSkinCache, PoseQuery, PreparedSurface, SurfaceQuery, mirror_parts,
    score_poses_cached,
};
use tenon_cpu::CpuBackend;
use tenon_cpu::kinematics::{
    BallMountQuery, FreeConnectorsQuery, MobilityQuery, PinAndLinkQuery, SweepQuery, TwoPinsQuery,
    check_mobility, check_sweep, free_connectors, solve_ball_mount, solve_pin_and_link,
    solve_two_pins,
};
use tenon_cpu::outline::{OutlineQuery, search_outline};
use tenon_cpu::verify::{check_model, overlap_depths};
#[cfg(feature = "laminate")]
use tenon_laminate::{AssemblyOptProblem, LaminateBackend, optimize_assembly};
use tenon_ldraw::{PlacedPart, load_model};
use tenon_metal::MetalBackend;
use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

pub const TENON_ABI_VERSION: u32 = 3;
const MAX_FFI_SURFACE_POINTS: usize = 5_000_000;

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_last_error(msg: impl std::fmt::Display) {
    let cs = CString::new(msg.to_string())
        .unwrap_or_else(|_| CString::new("error contained interior NUL").unwrap());
    LAST_ERROR.with(|cell| *cell.borrow_mut() = Some(cs));
}

fn clear_last_error() {
    LAST_ERROR.with(|cell| *cell.borrow_mut() = None);
}

pub struct TenonEngine {
    atlas: Atlas,
    backend: Box<dyn ComputeBackend>,
    pool: rayon::ThreadPool,
    skin_cache: PartSkinCache,
}

pub struct TenonPreparedSurface {
    inner: Box<dyn PreparedSurface>,
    engine_backend_name: &'static str,
}

impl TenonEngine {
    pub fn open(atlas_path: &Path, backend_name: &str, threads: usize) -> Result<Self> {
        let mut builder = rayon::ThreadPoolBuilder::new();
        if threads > 0 {
            builder = builder.num_threads(threads);
        }
        let pool = builder.build()?;
        let atlas = Atlas::open(atlas_path)?;
        let backend: Box<dyn ComputeBackend> = match backend_name {
            "cpu" => Box::new(CpuBackend::new()),
            "metal" => Box::new(MetalBackend::new()?),
            #[cfg(feature = "laminate")]
            "laminate" => Box::new(LaminateBackend::new()),
            "auto" => match MetalBackend::new() {
                Ok(m) => Box::new(m),
                Err(_) => Box::new(CpuBackend::new()),
            },
            other => bail!(
                "unknown backend `{other}` (expected \"auto\", \"metal\", \"cpu\", or \"laminate\")"
            ),
        };
        Ok(Self {
            atlas,
            backend,
            pool,
            skin_cache: PartSkinCache::new(),
        })
    }
}

unsafe fn cstr_to_str<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(ptr) }.to_str().ok()
}

fn json_to_cstr<T: serde::Serialize>(val: &T) -> *mut c_char {
    clear_last_error();
    let s = serde_json::to_string(val).unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}"));
    CString::new(s)
        .unwrap_or_else(|_| CString::new("{\"error\":\"interior nul\"}").unwrap())
        .into_raw()
}

fn err_to_cstr(msg: impl std::fmt::Display) -> *mut c_char {
    let text = msg.to_string();
    set_last_error(&text);
    let val = serde_json::json!({ "error": text });
    let s = serde_json::to_string(&val).unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}"));
    CString::new(s)
        .unwrap_or_else(|_| CString::new("{\"error\":\"interior nul\"}").unwrap())
        .into_raw()
}

#[unsafe(no_mangle)]
pub extern "C" fn tenon_abi_version() -> u32 {
    TENON_ABI_VERSION
}

/// Return a newly allocated copy of the last thread-local error message, or null if none.
/// Free with `tenon_free_string`.
#[unsafe(no_mangle)]
pub extern "C" fn tenon_last_error() -> *mut c_char {
    LAST_ERROR.with(|cell| match cell.borrow().as_ref() {
        Some(cs) => cs.clone().into_raw(),
        None => std::ptr::null_mut(),
    })
}

/// Create a new engine holding a memory-mapped atlas, private Rayon pool, and compute backend.
///
/// # Safety
/// `atlas_path` and `backend` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_engine_new(
    atlas_path: *const c_char,
    backend: *const c_char,
    threads: u32,
) -> *mut TenonEngine {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| {
        let Some(path) = (unsafe { cstr_to_str(atlas_path) }) else {
            set_last_error("atlas_path is null or invalid UTF-8");
            return std::ptr::null_mut();
        };
        let bname = match unsafe { cstr_to_str(backend) } {
            Some(s) => s,
            None => "auto",
        };
        match TenonEngine::open(Path::new(path), bname, threads as usize) {
            Ok(eng) => Box::into_raw(Box::new(eng)),
            Err(e) => {
                set_last_error(e);
                std::ptr::null_mut()
            }
        }
    }));
    match res {
        Ok(ptr) => ptr,
        Err(_) => {
            set_last_error("panic inside tenon_engine_new");
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// `handle` must be null or a live pointer returned by `tenon_engine_new`, not concurrently in use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_engine_free(handle: *mut TenonEngine) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            unsafe { drop(Box::from_raw(handle)) };
        }
    }));
}

/// # Safety
/// `handle` must be a valid pointer returned by `tenon_engine_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_engine_info_json(handle: *const TenonEngine) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return err_to_cstr("null handle");
        }
        let eng = unsafe { &*handle };
        let val = serde_json::json!({
            "abi_version": TENON_ABI_VERSION,
            "backend": eng.backend.name(),
            "threads": eng.pool.current_num_threads(),
            "part_count": eng.atlas.parts().len(),
            "has_colors": eng.atlas.has_colors(),
            "coarse_points": eng.atlas.coarse_points().len(),
            "fine_points": eng.atlas.fine_points().len(),
            "connectors": eng.atlas.connectors().len(),
            "solid_boxes": eng.atlas.collision_boxes().len(),
        });
        json_to_cstr(&val)
    }));
    res.unwrap_or_else(|_| err_to_cstr("panic inside tenon_engine_info_json"))
}

/// Prepare and upload a target surface once for repeated queries. Free with `tenon_surface_free`.
///
/// # Safety
/// `points_ptr` and `normals_ptr` must be 4-byte aligned buffers of `n_pts * 3` `f32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_prepare_surface(
    handle: *const TenonEngine,
    points_ptr: *const f32,
    normals_ptr: *const f32,
    n_pts: usize,
    cell: f32,
    pad: f32,
) -> *mut TenonPreparedSurface {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null()
            || points_ptr.is_null()
            || normals_ptr.is_null()
            || n_pts == 0
            || n_pts > MAX_FFI_SURFACE_POINTS
        {
            set_last_error("invalid null, empty, or oversized surface point cloud");
            return std::ptr::null_mut();
        }
        if (points_ptr as usize) % std::mem::align_of::<f32>() != 0
            || (normals_ptr as usize) % std::mem::align_of::<f32>() != 0
        {
            set_last_error("points_ptr and normals_ptr must be 4-byte aligned float32 buffers");
            return std::ptr::null_mut();
        }
        let eng = unsafe { &*handle };
        let pts: &[[f32; 3]] =
            unsafe { std::slice::from_raw_parts(points_ptr as *const [f32; 3], n_pts) };
        let nrms: &[[f32; 3]] =
            unsafe { std::slice::from_raw_parts(normals_ptr as *const [f32; 3], n_pts) };

        match eng
            .pool
            .install(|| eng.backend.prepare_surface(pts, nrms, cell, pad))
        {
            Ok(inner) => Box::into_raw(Box::new(TenonPreparedSurface {
                inner,
                engine_backend_name: eng.backend.name(),
            })),
            Err(e) => {
                set_last_error(e);
                std::ptr::null_mut()
            }
        }
    }));
    match res {
        Ok(ptr) => ptr,
        Err(_) => {
            set_last_error("panic inside tenon_prepare_surface");
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// `surf` must be null or returned by `tenon_prepare_surface`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_surface_free(surf: *mut TenonPreparedSurface) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !surf.is_null() {
            unsafe { drop(Box::from_raw(surf)) };
        }
    }));
}

/// Search against an already-prepared surface handle (zero grid rebuild or GPU upload!).
///
/// # Safety
/// `handle`, `surf`, and `query_json` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_search_prepared_surface_json(
    handle: *const TenonEngine,
    surf: *const TenonPreparedSurface,
    query_json: *const c_char,
) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || surf.is_null() {
            return err_to_cstr("null engine or surface handle");
        }
        let eng = unsafe { &*handle };
        let s = unsafe { &*surf };
        if s.engine_backend_name != eng.backend.name() {
            return err_to_cstr("prepared surface belongs to a different backend");
        }
        let Some(qstr) = (unsafe { cstr_to_str(query_json) }) else {
            return err_to_cstr("invalid query json utf-8");
        };
        let query: SurfaceQuery = match serde_json::from_str(qstr) {
            Ok(q) => q,
            Err(e) => return err_to_cstr(format!("query json parse error: {e}")),
        };
        let build_ms = s.inner.grid().build_ms;
        match eng
            .pool
            .install(|| eng.backend.search_surface(&eng.atlas, s.inner.as_ref(), &query))
        {
            Ok(report) => json_to_cstr(&serde_json::json!({
                "surface_build_ms": build_ms,
                "report": report,
            })),
            Err(e) => err_to_cstr(e),
        }
    }));
    res.unwrap_or_else(|_| err_to_cstr("panic inside tenon_search_prepared_surface_json"))
}

/// How well placed parts lie on the surface where they are, each on its own:
/// `{"poses": [part, ...]}` -> one entry per part in `score`, `good`, `out`, `rms`, `mean`, `max`, `near`.
///
/// # Safety
/// All pointers must be valid; the surface must come from this engine.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_score_poses_json(
    handle: *const TenonEngine,
    surf: *const TenonPreparedSurface,
    query_json: *const c_char,
) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || surf.is_null() {
            return err_to_cstr("null engine or surface handle");
        }
        let (eng, s) = unsafe { (&*handle, &*surf) };
        let Some(text) = (unsafe { cstr_to_str(query_json) }) else {
            return err_to_cstr("invalid query json");
        };
        match serde_json::from_str::<PoseQuery>(text) {
            Ok(q) => match eng
                .pool
                .install(|| score_poses_cached(&eng.atlas, s.inner.grid(), &q, &eng.skin_cache))
            {
                Ok(scores) => json_to_cstr(&scores),
                Err(e) => err_to_cstr(e),
            },
            Err(e) => err_to_cstr(format!("pose query parse error: {e}")),
        }
    }));
    res.unwrap_or_else(|_| err_to_cstr("panic inside tenon_score_poses_json"))
}

/// Convenience one-shot 3D surface search with zero-copy float32 arrays.
///
/// # Safety
/// `points_ptr` and `normals_ptr` must be 4-byte aligned buffers of `n_pts * 3` `f32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_search_surface_json(
    handle: *const TenonEngine,
    points_ptr: *const f32,
    normals_ptr: *const f32,
    n_pts: usize,
    cell: f32,
    pad: f32,
    query_json: *const c_char,
) -> *mut c_char {
    let surf = unsafe { tenon_prepare_surface(handle, points_ptr, normals_ptr, n_pts, cell, pad) };
    if surf.is_null() {
        let msg = LAST_ERROR.with(|c| {
            c.borrow()
                .as_ref()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "prepare_surface failed".to_string())
        });
        return err_to_cstr(msg);
    }
    let out = unsafe { tenon_search_prepared_surface_json(handle, surf, query_json) };
    unsafe { tenon_surface_free(surf) };
    out
}

/// # Safety
/// `handle` and `query_json` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_search_outline_json(
    handle: *const TenonEngine,
    query_json: *const c_char,
) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return err_to_cstr("null handle");
        }
        let eng = unsafe { &*handle };
        let Some(qstr) = (unsafe { cstr_to_str(query_json) }) else {
            return err_to_cstr("invalid query json");
        };
        let query: OutlineQuery = match serde_json::from_str(qstr) {
            Ok(q) => q,
            Err(e) => return err_to_cstr(format!("outline query parse error: {e}")),
        };
        let report = eng.pool.install(|| search_outline(&eng.atlas, &query));
        json_to_cstr(&report)
    }));
    res.unwrap_or_else(|_| err_to_cstr("panic inside tenon_search_outline_json"))
}

/// # Safety
/// `handle` and `ldr_path` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_check_model_json(
    handle: *const TenonEngine,
    ldr_path: *const c_char,
    tolerance_ldu: f32,
) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return err_to_cstr("null handle");
        }
        let eng = unsafe { &*handle };
        let Some(path) = (unsafe { cstr_to_str(ldr_path) }) else {
            return err_to_cstr("invalid ldr_path");
        };
        let model = match load_model(Path::new(path)) {
            Ok(m) => m,
            Err(e) => return err_to_cstr(e),
        };
        let report = eng
            .pool
            .install(|| check_model(&eng.atlas, &model, tolerance_ldu));
        json_to_cstr(&report)
    }));
    res.unwrap_or_else(|_| err_to_cstr("panic inside tenon_check_model_json"))
}

/// `tenon_check_model_json` for placed parts in memory: `[{"part_id", "rot", "pos"}, ...]`.
///
/// # Safety
/// `handle` and `parts_json` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_check_parts_json(
    handle: *const TenonEngine,
    parts_json: *const c_char,
    tolerance_ldu: f32,
) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return err_to_cstr("null handle");
        }
        let eng = unsafe { &*handle };
        let Some(text) = (unsafe { cstr_to_str(parts_json) }) else {
            return err_to_cstr("invalid parts json");
        };
        let model: Vec<PlacedPart> = match serde_json::from_str(text) {
            Ok(m) => m,
            Err(e) => return err_to_cstr(format!("parts parse error: {e}")),
        };
        json_to_cstr(&eng.pool.install(|| check_model(&eng.atlas, &model, tolerance_ldu)))
    }));
    res.unwrap_or_else(|_| err_to_cstr("panic inside tenon_check_parts_json"))
}

/// The placed parts seen in a mirror at x = 0, as buildable parts: a JSON list with `null` where a part
/// has no mirror image.
///
/// # Safety
/// `handle` and `parts_json` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_mirror_parts_json(
    handle: *const TenonEngine,
    parts_json: *const c_char,
) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return err_to_cstr("null handle");
        }
        let eng = unsafe { &*handle };
        let Some(text) = (unsafe { cstr_to_str(parts_json) }) else {
            return err_to_cstr("invalid parts json");
        };
        let parts: Vec<PlacedPart> = match serde_json::from_str(text) {
            Ok(p) => p,
            Err(e) => return err_to_cstr(format!("parts parse error: {e}")),
        };
        match mirror_parts(&eng.atlas, &parts) {
            Ok(mirrored) => json_to_cstr(&mirrored),
            Err(e) => err_to_cstr(e),
        }
    }));
    res.unwrap_or_else(|_| err_to_cstr("panic inside tenon_mirror_parts_json"))
}

#[derive(serde::Deserialize)]
struct OverlapQuery {
    candidates: Vec<Vec<PlacedPart>>,
    #[serde(default)]
    fixed: Vec<PlacedPart>,
}

/// How deep each candidate (a list of placed parts) is inside the fixed parts or itself:
/// `{"candidates": [[part, ...], ...], "fixed": [part, ...]}` -> `{"depths", "missing_parts"}`.
///
/// # Safety
/// `handle` and `query_json` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_overlap_depths_json(
    handle: *const TenonEngine,
    query_json: *const c_char,
    tolerance_ldu: f32,
) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return err_to_cstr("null handle");
        }
        let eng = unsafe { &*handle };
        let Some(text) = (unsafe { cstr_to_str(query_json) }) else {
            return err_to_cstr("invalid query json");
        };
        let q: OverlapQuery = match serde_json::from_str(text) {
            Ok(q) => q,
            Err(e) => return err_to_cstr(format!("overlap query parse error: {e}")),
        };
        let report = eng
            .pool
            .install(|| overlap_depths(&eng.atlas, &q.candidates, &q.fixed, tolerance_ldu));
        json_to_cstr(&report)
    }));
    res.unwrap_or_else(|_| err_to_cstr("panic inside tenon_overlap_depths_json"))
}

/// Jointly optimize 6-DOF poses of multiple coupled LEGO parts using Laminate `@grad` AD.
///
/// # Safety
/// `handle` and `problem_json` must be valid pointers.
#[cfg(feature = "laminate")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_optimize_assembly_json(
    handle: *const TenonEngine,
    problem_json: *const c_char,
) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return err_to_cstr("null handle");
        }
        let eng = unsafe { &*handle };
        let Some(pstr) = (unsafe { cstr_to_str(problem_json) }) else {
            return err_to_cstr("invalid problem json");
        };
        let problem: AssemblyOptProblem = match serde_json::from_str(pstr) {
            Ok(p) => p,
            Err(e) => return err_to_cstr(format!("assembly problem parse error: {e}")),
        };
        match eng.pool.install(|| optimize_assembly(&eng.atlas, &problem)) {
            Ok(report) => json_to_cstr(&report),
            Err(e) => err_to_cstr(e),
        }
    }));
    res.unwrap_or_else(|_| err_to_cstr("panic inside tenon_optimize_assembly_json"))
}

fn load_model_or_parts(
    model_path: Option<&str>,
    parts: Option<Vec<PlacedPart>>,
) -> Result<Vec<PlacedPart>> {
    if let Some(p) = parts {
        Ok(p)
    } else if let Some(path) = model_path {
        load_model(Path::new(path))
    } else {
        bail!("query must specify either `parts` or `model_path`")
    }
}

#[derive(serde::Deserialize)]
struct FreeConnectorsFfiQuery {
    #[serde(default)]
    model_path: Option<String>,
    #[serde(default)]
    parts: Option<Vec<PlacedPart>>,
    #[serde(flatten)]
    query: FreeConnectorsQuery,
}

/// Find unmated connectors whose insertion corridor is unobstructed by solid plastic.
///
/// # Safety
/// `handle` and `query_json` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_free_connectors_json(
    handle: *const TenonEngine,
    query_json: *const c_char,
) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return err_to_cstr("null handle");
        }
        let eng = unsafe { &*handle };
        let Some(text) = (unsafe { cstr_to_str(query_json) }) else {
            return err_to_cstr("invalid query json");
        };
        let q: FreeConnectorsFfiQuery = match serde_json::from_str(text) {
            Ok(q) => q,
            Err(e) => return err_to_cstr(format!("free_connectors query parse error: {e}")),
        };
        let model = match load_model_or_parts(q.model_path.as_deref(), q.parts) {
            Ok(m) => m,
            Err(e) => return err_to_cstr(e),
        };
        match eng
            .pool
            .install(|| free_connectors(&eng.atlas, &model, &q.query))
        {
            Ok(rep) => json_to_cstr(&rep),
            Err(e) => err_to_cstr(e),
        }
    }));
    res.unwrap_or_else(|_| err_to_cstr("panic inside tenon_free_connectors_json"))
}

#[derive(serde::Deserialize)]
struct SweepFfiQuery {
    #[serde(default)]
    model_path: Option<String>,
    #[serde(default)]
    parts: Option<Vec<PlacedPart>>,
    #[serde(flatten)]
    query: SweepQuery,
}

/// Swept-angle collision check for rotating sub-assemblies (steering forks, swingarms).
///
/// # Safety
/// `handle` and `query_json` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_check_sweep_json(
    handle: *const TenonEngine,
    query_json: *const c_char,
) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return err_to_cstr("null handle");
        }
        let eng = unsafe { &*handle };
        let Some(text) = (unsafe { cstr_to_str(query_json) }) else {
            return err_to_cstr("invalid query json");
        };
        let q: SweepFfiQuery = match serde_json::from_str(text) {
            Ok(q) => q,
            Err(e) => return err_to_cstr(format!("check_sweep query parse error: {e}")),
        };
        let model = match load_model_or_parts(q.model_path.as_deref(), q.parts) {
            Ok(m) => m,
            Err(e) => return err_to_cstr(e),
        };
        match eng.pool.install(|| check_sweep(&eng.atlas, &model, &q.query)) {
            Ok(rep) => json_to_cstr(&rep),
            Err(e) => err_to_cstr(e),
        }
    }));
    res.unwrap_or_else(|_| err_to_cstr("panic inside tenon_check_sweep_json"))
}

#[derive(serde::Deserialize)]
struct MobilityFfiQuery {
    #[serde(default)]
    model_path: Option<String>,
    #[serde(default)]
    parts: Option<Vec<PlacedPart>>,
    #[serde(flatten)]
    query: MobilityQuery,
}

/// Infinitesimal kinematic rigidity & DOF analysis (`free_dofs`, `rigid_bodies`, `modes`).
///
/// # Safety
/// `handle` and `query_json` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_check_mobility_json(
    handle: *const TenonEngine,
    query_json: *const c_char,
) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return err_to_cstr("null handle");
        }
        let eng = unsafe { &*handle };
        let Some(text) = (unsafe { cstr_to_str(query_json) }) else {
            return err_to_cstr("invalid query json");
        };
        let q: MobilityFfiQuery = match serde_json::from_str(text) {
            Ok(q) => q,
            Err(e) => return err_to_cstr(format!("check_mobility query parse error: {e}")),
        };
        let model = match load_model_or_parts(q.model_path.as_deref(), q.parts) {
            Ok(m) => m,
            Err(e) => return err_to_cstr(e),
        };
        match eng
            .pool
            .install(|| check_mobility(&eng.atlas, &model, &q.query))
        {
            Ok(rep) => json_to_cstr(&rep),
            Err(e) => err_to_cstr(e),
        }
    }));
    res.unwrap_or_else(|_| err_to_cstr("panic inside tenon_check_mobility_json"))
}

/// Exact 2D rigid alignment of two local holes/pins onto two frame holes/pins.
///
/// # Safety
/// `query_json` must be a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_solve_two_pins_json(query_json: *const c_char) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let Some(text) = (unsafe { cstr_to_str(query_json) }) else {
            return err_to_cstr("invalid query json");
        };
        let q: TwoPinsQuery = match serde_json::from_str(text) {
            Ok(q) => q,
            Err(e) => return err_to_cstr(format!("solve_two_pins query parse error: {e}")),
        };
        match solve_two_pins(&q) {
            Ok(sols) => json_to_cstr(&sols),
            Err(e) => err_to_cstr(e),
        }
    }));
    res.unwrap_or_else(|_| err_to_cstr("panic inside tenon_solve_two_pins_json"))
}

/// Exact 2D pin-and-link solver for tilted Technic mounts using standard beams & L-beams.
///
/// # Safety
/// `query_json` must be a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_solve_pin_and_link_json(query_json: *const c_char) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let Some(text) = (unsafe { cstr_to_str(query_json) }) else {
            return err_to_cstr("invalid query json");
        };
        let q: PinAndLinkQuery = match serde_json::from_str(text) {
            Ok(q) => q,
            Err(e) => return err_to_cstr(format!("solve_pin_and_link query parse error: {e}")),
        };
        match solve_pin_and_link(&q) {
            Ok(sols) => json_to_cstr(&sols),
            Err(e) => err_to_cstr(e),
        }
    }));
    res.unwrap_or_else(|_| err_to_cstr("panic inside tenon_solve_pin_and_link_json"))
}

/// Solve 3-ball rigid tripod and 2-ball (+ roll sweep) mounts enforcing 38-deg socket cones & obstacle clearance.
///
/// # Safety
/// `handle` and `query_json` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_solve_ball_mount_json(
    handle: *const TenonEngine,
    query_json: *const c_char,
) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return err_to_cstr("null handle");
        }
        let eng = unsafe { &*handle };
        let Some(text) = (unsafe { cstr_to_str(query_json) }) else {
            return err_to_cstr("invalid query json");
        };
        let q: BallMountQuery = match serde_json::from_str(text) {
            Ok(q) => q,
            Err(e) => return err_to_cstr(format!("solve_ball_mount query parse error: {e}")),
        };
        match eng.pool.install(|| solve_ball_mount(&eng.atlas, &q)) {
            Ok(sols) => json_to_cstr(&sols),
            Err(e) => err_to_cstr(e),
        }
    }));
    res.unwrap_or_else(|_| err_to_cstr("panic inside tenon_solve_ball_mount_json"))
}

/// # Safety
/// `ptr` must be null or a pointer returned by a `tenon_*` string function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tenon_free_string(ptr: *mut c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() {
            unsafe { drop(CString::from_raw(ptr)) };
        }
    }));
}
