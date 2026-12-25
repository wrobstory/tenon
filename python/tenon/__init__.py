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

EXPECTED_ABI_VERSION = 2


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

    lib.tenon_free_string.argtypes = [c_void_p]
    lib.tenon_free_string.restype = None
    return lib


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
        self._lib = _load_lib()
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
        """Jointly optimize 6-DOF poses of multiple coupled LEGO parts via Laminate @grad AD."""
        with self._lock:
            if not self._handle:
                raise RuntimeError("Engine is closed")
            if not hasattr(self._lib, "tenon_optimize_assembly_json"):
                raise RuntimeError("Tenon library was built without the `laminate` feature")
            ptr = self._lib.tenon_optimize_assembly_json(
                self._handle, _dumps(problem)
            )
            return self._take_json(ptr)
