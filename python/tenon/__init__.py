"""Thread-safe zero-copy Python bindings for Tenon (`libtenon`) via ctypes + NumPy."""

from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

EXPECTED_ABI_VERSION = 3

_LIB_LOCK = threading.Lock()
_CACHED_LIB: ctypes.CDLL | None = None


def _find_library() -> Path:
    ext = {"darwin": "dylib", "win32": "dll"}.get(sys.platform, "so")
    prefix = "" if sys.platform == "win32" else "lib"
    fname = f"{prefix}tenon.{ext}"

    env = os.environ.get("TENON_LIB")
    if env:
        return Path(env)

    root = Path(__file__).resolve().parents[2]
    for cand in (
        root / "target" / "release" / fname,
        root / "target" / "debug" / fname,
        Path(__file__).resolve().parent / fname,
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"Could not locate {fname}. Run `cargo build --release` or set TENON_LIB."
    )


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_find_library()))
    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_float_p = ctypes.POINTER(ctypes.c_float)

    lib.tenon_abi_version.argtypes = []
    lib.tenon_abi_version.restype = ctypes.c_uint32
    abi = lib.tenon_abi_version()
    if abi != EXPECTED_ABI_VERSION:
        raise RuntimeError(
            f"Tenon ABI mismatch: native library is v{abi}, Python wrapper expects v{EXPECTED_ABI_VERSION}"
        )

    lib.tenon_last_error.argtypes = []
    lib.tenon_last_error.restype = c_void_p

    lib.tenon_engine_new.argtypes = [c_char_p, c_char_p, ctypes.c_uint32]
    lib.tenon_engine_new.restype = c_void_p

    lib.tenon_engine_free.argtypes = [c_void_p]
    lib.tenon_engine_free.restype = None

    lib.tenon_engine_info_json.argtypes = [c_void_p]
    lib.tenon_engine_info_json.restype = c_void_p

    lib.tenon_prepare_surface.argtypes = [
        c_void_p,
        c_float_p,
        c_float_p,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_float,
    ]
    lib.tenon_prepare_surface.restype = c_void_p

    lib.tenon_surface_free.argtypes = [c_void_p]
    lib.tenon_surface_free.restype = None

    lib.tenon_search_prepared_surface_json.argtypes = [c_void_p, c_void_p, c_char_p]
    lib.tenon_search_prepared_surface_json.restype = c_void_p

    lib.tenon_search_surface_json.argtypes = [
        c_void_p,
        c_float_p,
        c_float_p,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_float,
        c_char_p,
    ]
    lib.tenon_search_surface_json.restype = c_void_p

    lib.tenon_search_outline_json.argtypes = [c_void_p, c_char_p]
    lib.tenon_search_outline_json.restype = c_void_p

    lib.tenon_check_model_json.argtypes = [c_void_p, c_char_p, ctypes.c_float]
    lib.tenon_check_model_json.restype = c_void_p

    lib.tenon_check_parts_json.argtypes = [c_void_p, c_char_p, ctypes.c_float]
    lib.tenon_check_parts_json.restype = c_void_p

    lib.tenon_score_poses_json.argtypes = [c_void_p, c_void_p, c_char_p]
    lib.tenon_score_poses_json.restype = c_void_p
    lib.tenon_overlap_depths_json.argtypes = [c_void_p, c_char_p, ctypes.c_float]
    lib.tenon_overlap_depths_json.restype = c_void_p

    lib.tenon_mirror_parts_json.argtypes = [c_void_p, c_char_p]
    lib.tenon_mirror_parts_json.restype = c_void_p

    if hasattr(lib, "tenon_optimize_assembly_json"):
        lib.tenon_optimize_assembly_json.argtypes = [c_void_p, c_char_p]
        lib.tenon_optimize_assembly_json.restype = c_void_p

    lib.tenon_free_connectors_json.argtypes = [c_void_p, c_char_p]
    lib.tenon_free_connectors_json.restype = c_void_p

    lib.tenon_check_sweep_json.argtypes = [c_void_p, c_char_p]
    lib.tenon_check_sweep_json.restype = c_void_p

    lib.tenon_check_mobility_json.argtypes = [c_void_p, c_char_p]
    lib.tenon_check_mobility_json.restype = c_void_p

    lib.tenon_solve_two_pins_json.argtypes = [c_char_p]
    lib.tenon_solve_two_pins_json.restype = c_void_p

    lib.tenon_solve_pin_and_link_json.argtypes = [c_char_p]
    lib.tenon_solve_pin_and_link_json.restype = c_void_p

    lib.tenon_solve_ball_mount_json.argtypes = [c_void_p, c_char_p]
    lib.tenon_solve_ball_mount_json.restype = c_void_p

    lib.tenon_free_string.argtypes = [c_void_p]
    lib.tenon_free_string.restype = None
    return lib


def _get_lib() -> ctypes.CDLL:
    global _CACHED_LIB
    with _LIB_LOCK:
        if _CACHED_LIB is None:
            _CACHED_LIB = _load_lib()
        return _CACHED_LIB


def _take_json_from(lib: ctypes.CDLL, ptr: int):
    if not ptr:
        err_ptr = lib.tenon_last_error()
        msg = "unknown error"
        if err_ptr:
            try:
                raw = ctypes.cast(err_ptr, ctypes.c_char_p).value
                if raw:
                    msg = raw.decode("utf-8")
            finally:
                lib.tenon_free_string(err_ptr)
        raise RuntimeError(f"Tenon returned null pointer: {msg}")
    try:
        raw = ctypes.cast(ptr, ctypes.c_char_p).value
        data = json.loads(raw.decode("utf-8"))
    finally:
        lib.tenon_free_string(ptr)
    if isinstance(data, dict) and "error" in data:
        raise RuntimeError(data["error"])
    return data


def _model_or_parts_payload(model_or_parts: str | Path | Sequence[dict]) -> dict:
    if isinstance(model_or_parts, (str, Path)):
        return {"model_path": str(model_or_parts)}
    return {"parts": list(model_or_parts)}


def solve_two_pins(
    local_a: Sequence[float],
    local_b: Sequence[float],
    frame_a: Sequence[float],
    frame_b: Sequence[float],
    plane_normal: Sequence[float],
    *,
    base_rot=None,
    allow_swap: bool = True,
    max_mismatch_ldu: float = 2.5,
) -> list[dict]:
    """Exact 2D in-plane rigid placement aligning two local holes/pins onto two frame holes/pins."""
    lib = _get_lib()
    payload: dict = {
        "local_a": [float(v) for v in local_a],
        "local_b": [float(v) for v in local_b],
        "frame_a": [float(v) for v in frame_a],
        "frame_b": [float(v) for v in frame_b],
        "plane_normal": [float(v) for v in plane_normal],
        "allow_swap": bool(allow_swap),
        "max_mismatch_ldu": float(max_mismatch_ldu),
    }
    if base_rot is not None:
        payload["base_rot"] = base_rot
    return _take_json_from(lib, lib.tenon_solve_two_pins_json(_dumps(payload)))


def solve_pin_and_link(
    local_pivot: Sequence[float],
    local_attach: Sequence[float],
    frame_pivot: Sequence[float],
    frame_anchors: Sequence[Sequence[float]],
    plane_normal: Sequence[float],
    *,
    base_rot=None,
    target_angle_deg: float | None = None,
    angle_range_deg: Sequence[float] | None = None,
    link_lengths_ldu: Sequence[float] = (),
    max_mismatch_ldu: float = 1.5,
    top: int = 20,
) -> list[dict]:
    """Exact 2D pin-and-link solver for tilted Technic mounts using standard beams & L-beams."""
    lib = _get_lib()
    payload: dict = {
        "local_pivot": [float(v) for v in local_pivot],
        "local_attach": [float(v) for v in local_attach],
        "frame_pivot": [float(v) for v in frame_pivot],
        "frame_anchors": [[float(v) for v in p] for p in frame_anchors],
        "plane_normal": [float(v) for v in plane_normal],
        "link_lengths_ldu": [float(v) for v in link_lengths_ldu],
        "max_mismatch_ldu": float(max_mismatch_ldu),
        "top": int(top),
    }
    if base_rot is not None:
        payload["base_rot"] = base_rot
    if target_angle_deg is not None:
        payload["target_angle_deg"] = float(target_angle_deg)
    if angle_range_deg is not None:
        payload["angle_range_deg"] = [float(angle_range_deg[0]), float(angle_range_deg[1])]
    return _take_json_from(lib, lib.tenon_solve_pin_and_link_json(_dumps(payload)))


def _dumps(obj) -> bytes:
    """JSON for the native library; NumPy arrays and scalars are welcome anywhere in it."""
    return json.dumps(obj, default=lambda o: o.tolist()).encode("utf-8")


def anchor_from_normal(pos: Sequence[float], normal: Sequence[float]) -> dict:
    """Create a surface anchor frame from a 3D position and outward unit normal."""
    n = np.asarray(normal, dtype=np.float64)
    norm = float(np.linalg.norm(n))
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("anchor normal must be finite and non-zero")
    n = n / norm
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.99 else np.array([0.0, 0.0, 1.0])
    ax = ref - np.dot(ref, n) * n
    ax = ax / np.linalg.norm(ax)
    col1 = -n
    col2 = np.cross(ax, col1)
    col2 = col2 / np.linalg.norm(col2)
    return {
        "pos": [float(pos[0]), float(pos[1]), float(pos[2])],
        "basis": [ax.tolist(), col1.tolist(), col2.tolist()],
    }


def _aligned_f32_Nx3(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.require(arr, dtype=np.float32, requirements=["C", "A"])
    if out.ndim != 2 or out.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {out.shape}")
    return out


class PreparedSurface:
    """Reusable prepared Voronoi grid (and GPU buffers) for repeated searches."""

    def __init__(self, engine: "Engine", handle: int) -> None:
        self._engine = engine
        self._handle = handle

    def search(self, anchors: Sequence[dict] = (), **query_overrides) -> dict:
        with self._engine._lock:
            if not self._handle or not self._engine._handle:
                raise RuntimeError("PreparedSurface or Engine has been closed")
            payload = {"anchors": list(anchors)}
            payload.update(query_overrides)
            ptr = self._engine._lib.tenon_search_prepared_surface_json(
                self._engine._handle,
                self._handle,
                _dumps(payload),
            )
            return self._engine._take_json(ptr)

    def score_poses(self, poses: Sequence[dict], **query_overrides) -> dict:
        """How well placed parts lie on the surface where they are, each on its own; nothing is moved.

        Returns lists with one entry per part: `rms`, `mean` and `max` height of its skin above the
        surface (LDU, of the points within `reach`), `near` (the share of its skin that is), `covered`
        (the share of the surface that the part covers, counting distances up to about `cover` LDU),
        `tilt` (mean angle between the two there, degrees), and `score`, `good` and `out` as in
        `search`. Thousands of poses per call.
        """
        with self._engine._lock:
            if not self._handle or not self._engine._handle:
                raise RuntimeError("PreparedSurface or Engine has been closed")
            ptr = self._engine._lib.tenon_score_poses_json(
                self._engine._handle,
                self._handle,
                _dumps({"poses": list(poses), **query_overrides}),
            )
            return self._engine._take_json(ptr)

    def close(self) -> None:
        with self._engine._lock:
            if getattr(self, "_handle", None):
                self._engine._lib.tenon_surface_free(self._handle)
                self._handle = None

    def __del__(self) -> None:
        if hasattr(self, "_engine"):
            self.close()

    def __enter__(self) -> "PreparedSurface":
        return self

    def __exit__(self, *args) -> None:
        self.close()


class Engine:
    """Thread-safe stateful Tenon engine holding an mmap'd atlas and hot CPU/Metal backend."""

    def __init__(
        self,
        atlas_path: str | Path,
        backend: str = "auto",
        threads: int = 4,
    ) -> None:
        self._lib = _get_lib()
        self._lock = threading.RLock()
        self._handle = self._lib.tenon_engine_new(
            str(atlas_path).encode("utf-8"),
            backend.encode("utf-8"),
            int(threads),
        )
        if not self._handle:
            err = self._take_last_error()
            raise RuntimeError(
                f"Failed to initialize Tenon engine (atlas={atlas_path}, backend={backend}): {err}"
            )

    def _take_last_error(self) -> str:
        ptr = self._lib.tenon_last_error()
        if not ptr:
            return "unknown error"
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value
            return raw.decode("utf-8") if raw else "unknown error"
        finally:
            self._lib.tenon_free_string(ptr)

    def close(self) -> None:
        with self._lock:
            if getattr(self, "_handle", None):
                self._lib.tenon_engine_free(self._handle)
                self._handle = None

    def __del__(self) -> None:
        if hasattr(self, "_lock"):
            self.close()

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _take_json(self, ptr: int) -> dict:
        if not ptr:
            raise RuntimeError(f"Tenon returned null pointer: {self._take_last_error()}")
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value
            data = json.loads(raw.decode("utf-8"))
        finally:
            self._lib.tenon_free_string(ptr)
        if isinstance(data, dict) and "error" in data:
            raise RuntimeError(data["error"])
        return data

    def info(self) -> dict:
        with self._lock:
            if not self._handle:
                raise RuntimeError("Engine is closed")
            return self._take_json(self._lib.tenon_engine_info_json(self._handle))

    def prepare_surface(
        self,
        points: np.ndarray,
        normals: np.ndarray,
        *,
        cell: float = 4.0,
        pad: float = 48.0,
    ) -> PreparedSurface:
        """Prepare a target surface once (builds Voronoi grid + uploads to GPU)."""
        pts = _aligned_f32_Nx3(points, "points")
        nrms = _aligned_f32_Nx3(normals, "normals")
        if pts.shape != nrms.shape:
            raise ValueError("points and normals must have identical shape")
        with self._lock:
            if not self._handle:
                raise RuntimeError("Engine is closed")
            sh = self._lib.tenon_prepare_surface(
                self._handle,
                pts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                nrms.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                pts.shape[0],
                float(cell),
                float(pad),
            )
            if not sh:
                raise RuntimeError(f"prepare_surface failed: {self._take_last_error()}")
            return PreparedSurface(self, sh)

    def search_surface(
        self,
        points: np.ndarray,
        normals: np.ndarray,
        anchors: Sequence[dict],
        *,
        cell: float = 4.0,
        pad: float = 48.0,
        **query_overrides,
    ) -> dict:
        """One-shot zero-copy NumPy 3D surface search (Rust supplies all unspecified defaults)."""
        with self.prepare_surface(points, normals, cell=cell, pad=pad) as surf:
            return surf.search(anchors, **query_overrides)

    def search_outline(
        self,
        polygon: Sequence[Sequence[float]],
        *,
        colors: Iterable[int] = (),
        **query_overrides,
    ) -> dict:
        query = {"polygon": [[float(p[0]), float(p[1])] for p in polygon]}
        if colors:
            query["colors"] = [int(c) for c in colors]
        query.update(query_overrides)
        with self._lock:
            if not self._handle:
                raise RuntimeError("Engine is closed")
            ptr = self._lib.tenon_search_outline_json(
                self._handle, _dumps(query)
            )
            return self._take_json(ptr)

    def check_model(self, ldr_path: str | Path, tolerance_ldu: float = 0.35) -> dict:
        with self._lock:
            if not self._handle:
                raise RuntimeError("Engine is closed")
            ptr = self._lib.tenon_check_model_json(
                self._handle, str(ldr_path).encode("utf-8"), float(tolerance_ldu)
            )
            return self._take_json(ptr)

    def check_parts(self, parts: Sequence[dict], tolerance_ldu: float = 0.35) -> dict:
        """`check_model` for placed parts in memory: dicts with part_id, rot (3x3) and pos."""
        with self._lock:
            if not self._handle:
                raise RuntimeError("Engine is closed")
            ptr = self._lib.tenon_check_parts_json(
                self._handle, _dumps(list(parts)), float(tolerance_ldu)
            )
            return self._take_json(ptr)

    def mirror_parts(self, parts: Sequence[dict]) -> list[dict | None]:
        """The same parts on the other side of x = 0, using the mirrored sister part where there is one.

        None for parts that have no mirror image.
        """
        with self._lock:
            if not self._handle:
                raise RuntimeError("Engine is closed")
            ptr = self._lib.tenon_mirror_parts_json(self._handle, _dumps(list(parts)))
            return self._take_json(ptr)

    def overlap_depths(
        self,
        candidates: Sequence[Sequence[dict]],
        fixed: Sequence[dict] = (),
        tolerance_ldu: float = 0.35,
    ) -> dict:
        """How deep each candidate (a list of placed parts) is inside the fixed parts or itself.

        Returns `depths` (LDU, 0 = clear) and `missing_parts`. Thousands of small checks per second.
        """
        query = {"candidates": [list(c) for c in candidates], "fixed": list(fixed)}
        with self._lock:
            if not self._handle:
                raise RuntimeError("Engine is closed")
            ptr = self._lib.tenon_overlap_depths_json(
                self._handle, _dumps(query), float(tolerance_ldu)
            )
            return self._take_json(ptr)

    def optimize_assembly(self, problem: dict) -> dict:
        """Jointly optimize 6-DOF poses of multiple coupled LEGO parts via Laminate @grad AD.

        Supports target `surfaces`, `sockets`, `creases`, `clearances`, fixed `obstacles`
        (smooth half-space SDF repulsion), and `config.cover_weight` / `config.cover_sigma`
        (smooth Gaussian surface coverage).
        """
        with self._lock:
            if not self._handle:
                raise RuntimeError("Engine is closed")
            if not hasattr(self._lib, "tenon_optimize_assembly_json"):
                raise RuntimeError("Tenon library was built without the `laminate` feature")
            ptr = self._lib.tenon_optimize_assembly_json(
                self._handle, _dumps(problem)
            )
            return self._take_json(ptr)

    def free_connectors(
        self,
        model_or_parts: str | Path | Sequence[dict],
        *,
        region: Sequence[Sequence[float | None]] | None = None,
        kinds: Sequence[str] = (),
        min_clearance_ldu: float = 16.0,
        corridor_radius_ldu: float = 4.5,
        tolerance_ldu: float = 0.35,
    ) -> dict:
        """Find unmated connectors whose outward insertion corridor is clear of solid plastic."""
        payload = _model_or_parts_payload(model_or_parts)
        payload.update(
            {
                "kinds": list(kinds),
                "min_clearance_ldu": float(min_clearance_ldu),
                "corridor_radius_ldu": float(corridor_radius_ldu),
                "tolerance_ldu": float(tolerance_ldu),
            }
        )
        if region is not None:
            payload["region"] = region
        with self._lock:
            if not self._handle:
                raise RuntimeError("Engine is closed")
            ptr = self._lib.tenon_free_connectors_json(self._handle, _dumps(payload))
            return self._take_json(ptr)

    def check_sweep(
        self,
        model_or_parts: str | Path | Sequence[dict],
        moving_indices: Sequence[int],
        pivot: Sequence[float],
        axis: Sequence[float],
        angle_min_deg: float,
        angle_max_deg: float,
        *,
        steps: int = 25,
        tolerance_ldu: float = 0.35,
    ) -> dict:
        """Sweep a moving sub-assembly around `(pivot, axis)` and detect collisions against static parts."""
        payload = _model_or_parts_payload(model_or_parts)
        payload.update(
            {
                "moving_indices": [int(i) for i in moving_indices],
                "pivot": [float(v) for v in pivot],
                "axis": [float(v) for v in axis],
                "angle_min_deg": float(angle_min_deg),
                "angle_max_deg": float(angle_max_deg),
                "steps": int(steps),
                "tolerance_ldu": float(tolerance_ldu),
            }
        )
        with self._lock:
            if not self._handle:
                raise RuntimeError("Engine is closed")
            ptr = self._lib.tenon_check_sweep_json(self._handle, _dumps(payload))
            return self._take_json(ptr)

    def check_mobility(
        self,
        model_or_parts: str | Path | Sequence[dict],
        *,
        ground_indices: Sequence[int] = (),
        subset_indices: Sequence[int] = (),
        friction_pins_rigid: bool = False,
        tolerance_ldu: float = 0.35,
    ) -> dict:
        """Infinitesimal kinematic rigidity & DOF analysis (`free_dofs`, `rigid_bodies`, `modes`)."""
        payload = _model_or_parts_payload(model_or_parts)
        payload.update(
            {
                "ground_indices": [int(i) for i in ground_indices],
                "subset_indices": [int(i) for i in subset_indices],
                "friction_pins_rigid": bool(friction_pins_rigid),
                "tolerance_ldu": float(tolerance_ldu),
            }
        )
        with self._lock:
            if not self._handle:
                raise RuntimeError("Engine is closed")
            ptr = self._lib.tenon_check_mobility_json(self._handle, _dumps(payload))
            return self._take_json(ptr)

    def solve_two_pins(
        self,
        local_a: Sequence[float],
        local_b: Sequence[float],
        frame_a: Sequence[float],
        frame_b: Sequence[float],
        plane_normal: Sequence[float],
        *,
        base_rot=None,
        allow_swap: bool = True,
        max_mismatch_ldu: float = 2.5,
    ) -> list[dict]:
        """Exact 2D in-plane rigid placement aligning two local holes/pins onto two frame holes/pins."""
        return solve_two_pins(
            local_a,
            local_b,
            frame_a,
            frame_b,
            plane_normal,
            base_rot=base_rot,
            allow_swap=allow_swap,
            max_mismatch_ldu=max_mismatch_ldu,
        )

    def solve_pin_and_link(
        self,
        local_pivot: Sequence[float],
        local_attach: Sequence[float],
        frame_pivot: Sequence[float],
        frame_anchors: Sequence[Sequence[float]],
        plane_normal: Sequence[float],
        *,
        base_rot=None,
        target_angle_deg: float | None = None,
        angle_range_deg: Sequence[float] | None = None,
        link_lengths_ldu: Sequence[float] = (),
        max_mismatch_ldu: float = 1.5,
        top: int = 20,
    ) -> list[dict]:
        """Exact 2D pin-and-link solver for tilted Technic mounts using standard beams & L-beams."""
        return solve_pin_and_link(
            local_pivot,
            local_attach,
            frame_pivot,
            frame_anchors,
            plane_normal,
            base_rot=base_rot,
            target_angle_deg=target_angle_deg,
            angle_range_deg=angle_range_deg,
            link_lengths_ldu=link_lengths_ldu,
            max_mismatch_ldu=max_mismatch_ldu,
            top=top,
        )

    def solve_ball_mount(
        self,
        target_rot,
        target_pos: Sequence[float],
        panel_anchors: Sequence[dict],
        frame_sockets: Sequence[dict],
        *,
        panel_parts: Sequence[dict] = (),
        obstacles: Sequence[dict] = (),
        mode: str = "auto",
        max_side_angle_deg: float = 38.0,
        max_pair_error_ldu: float = 3.0,
        roll_step_deg: float = 5.0,
        tolerance_ldu: float = 0.35,
        max_overlap_ldu: float = 0.0,
        top: int = 20,
    ) -> list[dict]:
        """Solve 3-ball rigid tripod and 2-ball (+ roll sweep) panel mounts respecting 38-deg socket cones."""
        payload = {
            "target_rot": target_rot,
            "target_pos": [float(v) for v in target_pos],
            "panel_anchors": list(panel_anchors),
            "frame_sockets": list(frame_sockets),
            "panel_parts": list(panel_parts),
            "obstacles": list(obstacles),
            "mode": str(mode),
            "max_side_angle_deg": float(max_side_angle_deg),
            "max_pair_error_ldu": float(max_pair_error_ldu),
            "roll_step_deg": float(roll_step_deg),
            "tolerance_ldu": float(tolerance_ldu),
            "max_overlap_ldu": float(max_overlap_ldu),
            "top": int(top),
        }
        with self._lock:
            if not self._handle:
                raise RuntimeError("Engine is closed")
            ptr = self._lib.tenon_solve_ball_mount_json(self._handle, _dumps(payload))
            return self._take_json(ptr)
