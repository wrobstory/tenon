"""Generate the exact NSR500V motorcycle clay surfaces (cheek, white, screen, under)
for benchmarking Tenon's surface search and differentiable assembly optimizer.
Pure Python stdlib (no NumPy/SciPy required)."""

from __future__ import annotations

import json
import math
from pathlib import Path


def make_pchip(pts: list[tuple[float, float]]):
    pts = sorted(pts)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    n = len(xs)
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    delta = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    d = [0.0] * n
    for k in range(1, n - 1):
        if delta[k - 1] * delta[k] > 0:
            w1 = 2 * h[k] + h[k - 1]
            w2 = h[k] + 2 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])

    def end_slope(h0, h1, m0, m1):
        s = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        if (s > 0) != (m0 > 0) or s == 0:
            return 0.0
        if (m0 > 0) != (m1 > 0) and abs(s) > abs(3 * m0):
            return 3 * m0
        return s

    d[0] = end_slope(h[0], h[1], delta[0], delta[1])
    d[-1] = end_slope(h[-1], h[-2], delta[-1], delta[-2])

    def eval_one(x: float) -> float:
        idx = n - 2
        if x <= xs[0]:
            idx = 0
        elif x >= xs[-1]:
            idx = n - 2
        else:
            for k in range(n - 1):
                if xs[k] <= x <= xs[k + 1]:
                    idx = k
                    break
        t = (x - xs[idx]) / h[idx]
        t2 = t * t
        t3 = t2 * t
        return (
            (2 * t3 - 3 * t2 + 1) * ys[idx]
            + (t3 - 2 * t2 + t) * h[idx] * d[idx]
            + (-2 * t3 + 3 * t2) * ys[idx + 1]
            + (t3 - t2) * h[idx] * d[idx + 1]
        )

    return eval_one


NOSE = make_pchip([(-706, -300), (-680, -338), (-650, -372), (-618, -396), (-585, -424), (-549, -446), (-520, -458), (-500, -464), (-480, -466)])
WID = make_pchip([(-706, 84), (-690, 100), (-658, 113), (-628, 120), (-600, 131), (-570, 138), (-545, 143), (-531, 145), (-515, 142), (-495, 133), (-478, 128)])
ARCH = make_pchip([(-706, -205), (-660, -195), (-640, -262), (-620, -290), (-600, -304), (-560, -326), (-530, -330), (-512, -300), (-500, -220), (-478, -150)])
POW = make_pchip([(-706, 2.0), (-620, 2.0), (-560, 3.0), (-520, 3.8), (-478, 3.6)])

BORDER = [(39.0, -504.0, -456.0), (46.0, -516.0, -450.0), (53.0, -527.0, -444.0), (60.0, -539.0, -434.0), (66.0, -549.0, -422.0), (74.0, -560.0, -410.0), (81.0, -572.0, -392.0), (88.0, -583.0, -374.0), (94.0, -598.0, -358.0)]
CREASE = [(39.0, -503.0, -457.0), (67.0, -497.0, -442.0), (88.0, -501.0, -420.0), (111.0, -509.0, -394.0), (138.0, -516.0, -366.0), (149.0, -518.0, -357.0)]
UNDER = [(73.0, -491.0, -438.0), (95.0, -487.0, -400.0), (118.0, -484.0, -340.0), (134.0, -483.0, -273.0), (139.0, -484.0, -230.0)]


def interp1(x: float, xs: list[float], ys: list[float]) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            t = (x - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + t * (ys[i + 1] - ys[i])
    return ys[-1]


def along(poly: list[tuple[float, float, float]], u: float) -> tuple[float, float, float]:
    dists = [0.0]
    for i in range(1, len(poly)):
        dx = poly[i][0] - poly[i - 1][0]
        dy = poly[i][1] - poly[i - 1][1]
        dz = poly[i][2] - poly[i - 1][2]
        dists.append(dists[-1] + math.sqrt(dx * dx + dy * dy + dz * dz))
    tot = dists[-1]
    ds = [d / tot for d in dists]
    return (
        interp1(u, ds, [p[0] for p in poly]),
        interp1(u, ds, [p[1] for p in poly]),
        interp1(u, ds, [p[2] for p in poly]),
    )


def ruled(P, Q, u: float, v: float):
    a, b = along(P, u), along(Q, u)
    return (-(a[0] + (b[0] - a[0]) * v), a[1] + (b[1] - a[1]) * v, a[2] + (b[2] - a[2]) * v)


def cowl(u: float, v: float):
    y = -706.0 + v * 108.0
    w, n, p = WID(y), NOSE(y), POW(y)
    c = -209.0
    g = max(-0.99, min(0.99, (c - ARCH(y)) / (c - n)))
    t0 = math.asin(max(0.0, min(1.0, g)) ** (p / 2.0))
    t = t0 + u * (math.pi / 2.0 - t0)
    cs, sn = math.cos(t), math.sin(t)
    a = math.copysign(abs(cs) ** (2.0 / p), cs)
    b_ = math.copysign(abs(sn) ** (2.0 / p), sn)
    return (-w * a, y, c + b_ * (n - c))


def white(u: float, v: float):
    y = -504.0 - 94.0 * v
    neg_by = [-p[1] for p in BORDER]
    bx = interp1(-y, neg_by, [p[0] for p in BORDER])
    bz = interp1(-y, neg_by, [p[2] for p in BORDER])
    n = NOSE(y)
    return (-bx * u, y, n + (bz - n) * u * u)


CHEEK_Q = BORDER + [(118.0, -600.0, -326.0), (132.0, -598.0, -304.0)]
UNDER_P = CREASE[1:] + [(146.0, -510.0, -335.0), (142.0, -496.0, -293.0), (140.0, -489.0, -250.0)]


def cheek(u: float, v: float):
    return ruled(CREASE, CHEEK_Q, u, v)


def under(u: float, v: float):
    return ruled(UNDER_P, UNDER, u, v)


BODY = dict(cowl=cowl, white=white, cheek=cheek, under=under)


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cloud(name: str, nu: int = 80, nv: int = 60):
    fn = BODY[name]
    grid = [[fn(i / (nu - 1), j / (nv - 1)) for j in range(nv)] for i in range(nu)]
    pts, nrms = [], []
    for i in range(nu):
        i0, i1 = max(0, i - 1), min(nu - 1, i + 1)
        for j in range(nv):
            j0, j1 = max(0, j - 1), min(nv - 1, j + 1)
            du = sub(grid[i1][j], grid[i0][j])
            dv = sub(grid[i][j1], grid[i][j0])
            n = cross(du, dv)
            ln = math.sqrt(dot(n, n))
            if ln > 1e-3:
                pts.append(grid[i][j])
                nrms.append((n[0] / ln, n[1] / ln, n[2] / ln))
    return pts, nrms


def orient_normals(pts, nrms, target_dir):
    avg = sum(dot(n, target_dir) for n in nrms) / max(len(nrms), 1)
    if avg < 0:
        nrms = [(-n[0], -n[1], -n[2]) for n in nrms]
    return pts, nrms


def cl(name, sym, cut=None, k=(80, 60)):
    pts, nrms = cloud(name, *k)
    if cut is not None:
        keep = [(p, n) for p, n in zip(pts, nrms) if cut(p)]
        pts = [x[0] for x in keep]
        nrms = [x[1] for x in keep]
    if sym:
        pts = pts + [(-p[0], p[1], p[2]) for p in pts]
        nrms = nrms + [(-n[0], n[1], n[2]) for n in nrms]
    return pts, nrms


def main():
    out_dir = Path(__file__).resolve().parent / "surfaces"
    out_dir.mkdir(parents=True, exist_ok=True)
    nc = (-0.655, -0.294, -0.696)

    faces = {}
    # 1. cheek
    P, N = orient_normals(*cl("cheek", False), nc)
    faces["cheek"] = dict(
        points=[[round(c, 3) for c in p] for p in P],
        normals=[[round(c, 4) for c in n] for n in N],
        anchors=[
            {"pos": [-95.0, -535.0, -395.0], "normal": list(nc)},
            {"pos": [-100.0, -560.0, -375.0], "normal": list(nc)},
        ],
        query={"symmetric": False, "min_extent": 60.0, "max_extent": 260.0, "top": 25},
    )

    # 2. white
    aP, aN = cl("white", True)
    bP, bN = cl("cowl", True, lambda p: p[1] > -622.0 and abs(p[0]) < 92.0)
    P, N = orient_normals(aP + bP, aN + bN, (0.0, -0.4, -0.9))
    faces["white"] = dict(
        points=[[round(c, 3) for c in p] for p in P],
        normals=[[round(c, 4) for c in n] for n in N],
        anchors=[
            {"pos": [0.0, -530.0, -452.0], "normal": [0.0, -0.35, -0.94]},
            {"pos": [0.0, -560.0, -438.0], "normal": [0.0, -0.50, -0.86]},
        ],
        query={"symmetric": True, "min_extent": 60.0, "max_extent": 260.0, "top": 25},
    )

    # 3. under
    nu_dir = (-0.6, 0.75, -0.2)
    P, N = orient_normals(*cl("under", False), nu_dir)
    faces["under"] = dict(
        points=[[round(c, 3) for c in p] for p in P],
        normals=[[round(c, 4) for c in n] for n in N],
        anchors=[
            {"pos": [-118.0, -500.0, -380.0], "normal": list(nu_dir)},
            {"pos": [-125.0, -492.0, -340.0], "normal": list(nu_dir)},
        ],
        query={"symmetric": False, "min_extent": 50.0, "max_extent": 240.0, "top": 25},
    )

    # 4. screen
    P, N = orient_normals(*cl("cowl", True, lambda p: p[1] < -618.0), (0.0, -0.75, -0.66))
    faces["screen"] = dict(
        points=[[round(c, 3) for c in p] for p in P],
        normals=[[round(c, 4) for c in n] for n in N],
        anchors=[
            {"pos": [0.0, -660.0, -365.0], "normal": [0.0, -0.75, -0.66]},
            {"pos": [0.0, -690.0, -325.0], "normal": [0.0, -0.80, -0.60]},
        ],
        query={"symmetric": True, "min_extent": 80.0, "max_extent": 420.0, "top": 25},
    )

    for name, payload in faces.items():
        p = out_dir / f"{name}.json"
        p.write_text(json.dumps(payload))
        print(f"wrote {p} ({len(payload['points'])} pts)")


if __name__ == "__main__":
    main()
