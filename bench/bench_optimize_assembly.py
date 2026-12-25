#!/usr/bin/env python3
"""End-to-end benchmark & demonstration of Tenon's Laminate @grad differentiable
multi-part LEGO fairing pose optimizer on the NSR500V cheek + white fairing surfaces."""

import json
import math
import subprocess
import tempfile
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TENON = ROOT / "target" / "release" / "tenon"
ATLAS = ROOT / "bench" / "parts.atlas"


def rot_z(deg: float) -> list[list[float]]:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def rot_y(deg: float) -> list[list[float]]:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]


def rot_x(deg: float) -> list[list[float]]:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]


def mm(a, b):
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def mv(r, v):
    return [sum(r[i][j] * v[j] for j in range(3)) for i in range(3)]


def main() -> None:
    cheek = json.loads((ROOT / "bench" / "surfaces" / "cheek.json").read_text())
    white = json.loads((ROOT / "bench" / "surfaces" / "white.json").read_text())

    # 1. Run real Tenon surface search on cheek & white to get top fitted LEGO parts
    cheek_res = json.loads(
        subprocess.check_output(
            [str(TENON), "search-surface", "--atlas", str(ATLAS), "--surface", str(ROOT / "bench/surfaces/cheek.json"), "--backend", "cpu", "--json-out"],
            text=True,
        )
    )["report"]["matches"]
    white_res = json.loads(
        subprocess.check_output(
            [str(TENON), "search-surface", "--atlas", str(ATLAS), "--surface", str(ROOT / "bench/surfaces/white.json"), "--backend", "cpu", "--json-out"],
            text=True,
        )
    )["report"]["matches"]

    p0 = cheek_res[0]  # Top cheek fairing part
    p1 = white_res[0]  # Top white fairing part

    # Construct a coupled 2-part fairing assembly test:
    # - Part 0 starts perturbed from its cheek fairing fit (+6 deg, +5 LDU protruding outward)
    # - Part 1 starts perturbed from its white nose fit (-7 deg, +6 LDU offset)
    # - Coupled via a seam/socket joint connecting a boundary point on part 0 to part 1
    #   (computed from their unperturbed mid-seam point so the joint is physically realizable!)
    r0_true = p0["rot"]
    t0_true = p0["pos"]
    r1_true = p1["rot"]
    t1_true = p1["pos"]

    # Pick a seam joint at the midpoint of the two true part origins, expressed in each part's local frame
    mid = [0.5 * (t0_true[i] + t1_true[i]) for i in range(3)]
    r0_t = [[r0_true[j][i] for j in range(3)] for i in range(3)]
    r1_t = [[r1_true[j][i] for j in range(3)] for i in range(3)]
    seam_local_0 = mv(r0_t, [mid[i] - t0_true[i] for i in range(3)])
    seam_local_1 = mv(r1_t, [mid[i] - t1_true[i] for i in range(3)])
    # Anti-parallel world seam axes (+X on part 0, -X on part 1) expressed in each local frame
    axis_local_0 = mv(r0_t, [1.0, 0.0, 0.0])
    axis_local_1 = mv(r1_t, [-1.0, 0.0, 0.0])

    # Apply realistic misalignment perturbations (+5 deg / +6 LDU on part 0, -6 deg / -5 LDU on part 1)
    r0_init = mm(mm(rot_x(5.0), rot_y(-4.0)), r0_true)
    t0_init = [t0_true[0] + 4.5, t0_true[1] - 3.5, t0_true[2] + 3.0]
    r1_init = mm(mm(rot_z(-6.0), rot_x(4.0)), r1_true)
    t1_init = [t1_true[0] - 4.0, t1_true[1] + 4.0, t1_true[2] - 3.5]

    problem = {
        "surfaces": [
            {"points": cheek["points"], "normals": cheek["normals"], "cell": 4.0, "pad": 32.0},
            {"points": white["points"], "normals": white["normals"], "cell": 4.0, "pad": 32.0},
        ],
        "parts": [
            {
                "part_id": p0["part_id"],
                "surface_index": 0,
                "rotation": r0_init,
                "translation": t0_init,
                "surface_weight": 1.0,
            },
            {
                "part_id": p1["part_id"],
                "surface_index": 1,
                "rotation": r1_init,
                "translation": t1_init,
                "surface_weight": 1.0,
            },
        ],
        "sockets": [
            {
                "part_a": 0,
                "pos_a": seam_local_0,
                "axis_a": axis_local_0,
                "part_b": 1,
                "pos_b": seam_local_1,
                "axis_b": axis_local_1,
                "pos_weight": 3.0,
                "axis_weight": 120.0,
            }
        ],
        "creases": [],
        "clearances": [],
        "config": {
            "outer_iters": 8,
            "inner_steps": 35,
            "lr_rot": 0.025,
            "lr_trans": 1.0,
            "huber_delta": 3.0,
            "out_margin": 2.0,
            "out_weight": 2.5,
            "norm_weight": 35.0,
            "reg_weight": 0.001,
            "auto_clearance": True,
            "auto_clearance_weight": 1.5,
        },
    }

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(problem, f)
        prob_path = f.name

    try:
        out = subprocess.check_output(
            [str(TENON), "optimize-assembly", "--atlas", str(ATLAS), "--problem", prob_path],
            text=True,
        )
        print("=== NSR500V Coupled 2-Part Differentiable Fairing Optimization (Laminate @grad AD) ===")
        print(out)
    finally:
        os.unlink(prob_path)


if __name__ == "__main__":
    main()
