#include <metal_stdlib>
using namespace metal;

// Compact 16-byte skin point & surface site: xyz = position, w = octahedral 2x16-bit packed normal.
struct PackedPoint {
    float x;
    float y;
    float z;
    uint normal_oct;
};

struct SurfaceParams {
    float4 origin_inv_cell; // xyz = origin, w = 1.0 / cell
    uint4 dims;             // xyz = nx, ny, nz, w = num_sites
};

struct CoarsePoseTask {
    float4 r0;   // xyz = row 0 of R1, w = coarse_tol
    float4 r1;   // xyz = row 1 of R1, w = coarse_off^2
    float4 r2;   // xyz = row 2 of R1, w = 0.5 * coarse_point_area
    float4 t;    // xyz = t, w = 0
    uint4 meta;  // x = coarse_off, y = coarse_len, z = part_idx, w = 0
};

struct RefineTask {
    float4 r0;         // xyz = row 0 of R0, w = tol
    float4 r1;         // xyz = row 1 of R0, w = off
    float4 r2;         // xyz = row 2 of R0, w = out_penalty
    float4 t_area;     // xyz = t0, w = fine_point_area
    float4 center_sym; // xyz = part bbox center, w = sym ? 1.0 : 0.0
    uint4 meta;        // x = fine_off, y = fine_len, z = part_idx, w = 0
};

struct RefineResult {
    float4 scores; // x = score, y = good, z = out, w = valid (1.0 or 0.0)
    float4 r0;
    float4 r1;
    float4 r2;
    float4 t_part; // xyz = refined t, w = as_type<float>(part_idx)
};

inline float3 decode_oct_normal(uint packed) {
    short qx = short(packed & 0xFFFFu);
    short qy = short(packed >> 16);
    float ox = float(qx) * (1.0f / 32767.0f);
    float oy = float(qy) * (1.0f / 32767.0f);
    float oz = 1.0f - fabs(ox) - fabs(oy);
    float x = ox;
    float y = oy;
    if (oz < 0.0f) {
        float sx = ox >= 0.0f ? 1.0f : -1.0f;
        float sy = oy >= 0.0f ? 1.0f : -1.0f;
        x = (1.0f - fabs(oy)) * sx;
        y = (1.0f - fabs(ox)) * sy;
    }
    float3 v = float3(x, y, oz);
    float len2 = dot(v, v);
    return len2 > 1e-12f ? v * rsqrt(len2) : float3(0.0f);
}

inline float3 rot_mul(float3 r0, float3 r1, float3 r2, float3 v) {
    return float3(dot(r0, v), dot(r1, v), dot(r2, v));
}

// Single aligned 16-byte site load (eliminates the old 2-buffer dependent load chain!).
// Uses `rint` (round-half-to-even), matching Rust `f32::round_ties_even()` bit-for-bit.
inline void surface_sd(
    float3 q,
    constant SurfaceParams& sp,
    device const uint* grid_idx,
    device const PackedPoint* sites,
    thread float& out_h,
    thread float& out_m2,
    thread float3& out_n
) {
    float inv_c = sp.origin_inv_cell.w;
    float3 rel = (q - sp.origin_inv_cell.xyz) * inv_c;
    int ix = clamp(int(rint(rel.x)), 0, int(sp.dims.x) - 1);
    int iy = clamp(int(rint(rel.y)), 0, int(sp.dims.y) - 1);
    int iz = clamp(int(rint(rel.z)), 0, int(sp.dims.z) - 1);
    uint flat = (uint(ix) * sp.dims.y + uint(iy)) * sp.dims.z + uint(iz);
    uint site_id = grid_idx[flat];
    PackedPoint s = sites[site_id];
    float3 v = q - float3(s.x, s.y, s.z);
    float3 n_s = decode_oct_normal(s.normal_oct);
    float h = dot(v, n_s);
    float m2 = max(dot(v, v) - h * h, 0.0f);
    out_h = h;
    out_m2 = m2;
    out_n = n_s;
}

// Kernel 1: Lockstep 1-SIMD-group (32 threads) coarse screening per pose.
// ZERO threadgroup memory, ZERO threadgroup barriers, exact integer sample count!
kernel void coarse_screen(
    device const PackedPoint* coarse_pts [[buffer(0)]],
    device const CoarsePoseTask* tasks   [[buffer(1)]],
    constant SurfaceParams& sp           [[buffer(2)]],
    device const uint* grid_idx          [[buffer(3)]],
    device const PackedPoint* sites      [[buffer(4)]],
    device float* out_good               [[buffer(5)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    CoarsePoseTask task = tasks[tg_id];
    uint off = task.meta.x;
    uint len = task.meta.y;
    float tol = task.r0.w;
    float off2 = task.r1.w;
    float half_pt_area = task.r2.w;
    float3 r0 = task.r0.xyz;
    float3 r1 = task.r1.xyz;
    float3 r2 = task.r2.xyz;
    float3 t = task.t.xyz;

    uint local_count = 0u;
    for (uint i = lane; i < len; i += 32u) {
        PackedPoint pt = coarse_pts[off + i];
        float3 q = rot_mul(r0, r1, r2, float3(pt.x, pt.y, pt.z)) + t;
        float h, m2;
        float3 n_s;
        surface_sd(q, sp, grid_idx, sites, h, m2, n_s);
        if (m2 < off2 && fabs(h) < tol) {
            float3 n_p = rot_mul(r0, r1, r2, decode_oct_normal(pt.normal_oct));
            if (fabs(dot(n_s, n_p)) > 0.93f) {
                local_count += 1u;
            }
        }
    }

    uint total_count = simd_sum(local_count);
    if (lane == 0u) {
        out_good[tg_id] = float(total_count) * half_pt_area;
    }
}

inline bool solve_spd_3(thread float a[3][3], thread float b[3], thread float x[3]) {
    float l[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j <= i; ++j) {
            float sum = a[i][j];
            for (int k = 0; k < j; ++k) sum -= l[i][k] * l[j][k];
            if (i == j) {
                if (!(sum > 1e-12f) || !isfinite(sum)) return false;
                l[i][j] = sqrt(sum);
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    float y[3];
    for (int i = 0; i < 3; ++i) {
        float sum = b[i];
        for (int k = 0; k < i; ++k) sum -= l[i][k] * y[k];
        y[i] = sum / l[i][i];
    }
    for (int i = 2; i >= 0; --i) {
        float sum = y[i];
        for (int k = i + 1; k < 3; ++k) sum -= l[k][i] * x[k];
        x[i] = sum / l[i][i];
        if (!isfinite(x[i])) return false;
    }
    return true;
}

inline bool solve_spd_6(thread float a[6][6], thread float b[6], thread float x[6]) {
    float l[6][6];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j <= i; ++j) {
            float sum = a[i][j];
            for (int k = 0; k < j; ++k) sum -= l[i][k] * l[j][k];
            if (i == j) {
                if (!(sum > 1e-12f) || !isfinite(sum)) return false;
                l[i][j] = sqrt(sum);
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    float y[6];
    for (int i = 0; i < 6; ++i) {
        float sum = b[i];
        for (int k = 0; k < i; ++k) sum -= l[i][k] * y[k];
        y[i] = sum / l[i][i];
    }
    for (int i = 5; i >= 0; --i) {
        float sum = y[i];
        for (int k = i + 1; k < 6; ++k) sum -= l[k][i] * x[k];
        x[i] = sum / l[i][i];
        if (!isfinite(x[i])) return false;
    }
    return true;
}

inline void rodrigues_rows(float3 w, thread float3& d0, thread float3& d1, thread float3& d2) {
    float theta2 = dot(w, w);
    if (theta2 < 1e-12f) {
        d0 = float3(1.0f, -w.z,  w.y);
        d1 = float3( w.z, 1.0f, -w.x);
        d2 = float3(-w.y,  w.x, 1.0f);
        return;
    }
    float theta = sqrt(theta2);
    float3 k = w / theta;
    float s = sin(theta);
    float c = cos(theta);
    float omc = 1.0f - c;
    d0 = float3(c + k.x * k.x * omc, k.x * k.y * omc - k.z * s, k.x * k.z * omc + k.y * s);
    d1 = float3(k.y * k.x * omc + k.z * s, c + k.y * k.y * omc, k.y * k.z * omc - k.x * s);
    d2 = float3(k.z * k.x * omc - k.y * s, k.z * k.y * omc + k.x * s, c + k.z * k.z * omc);
}

inline void mat3_mul_rows(
    float3 a0, float3 a1, float3 a2,
    float3 b0, float3 b1, float3 b2,
    thread float3& o0, thread float3& o1, thread float3& o2
) {
    float3 bc0 = float3(b0.x, b1.x, b2.x);
    float3 bc1 = float3(b0.y, b1.y, b2.y);
    float3 bc2 = float3(b0.z, b1.z, b2.z);
    o0 = float3(dot(a0, bc0), dot(a0, bc1), dot(a0, bc2));
    o1 = float3(dot(a1, bc0), dot(a1, bc1), dot(a1, bc2));
    o2 = float3(dot(a2, bc0), dot(a2, bc1), dot(a2, bc2));
}

// Best-scoring pose seen so far during the ICP descent (counts are SIMD-wide totals).
struct BestPose {
    float s;
    uint good;
    uint out;
    float3 r0;
    float3 r1;
    float3 r2;
    float3 t;
};

inline void keep_best(
    thread BestPose& best, uint good, uint out, float out_pen,
    float3 r0, float3 r1, float3 r2, float3 t
) {
    float s = float(good) - out_pen * float(out);
    if (s > best.s) {
        best.s = s; best.good = good; best.out = out;
        best.r0 = r0; best.r1 = r1; best.r2 = r2; best.t = t;
    }
}

inline void write_result(
    thread const BestPose& best, uint part_idx, float pt_area, float out_pen, uint tg_id,
    device RefineResult* results
) {
    float half_w = 0.5f * pt_area;
    float good = float(best.good) * half_w;
    float out = float(best.out) * half_w;
    RefineResult res;
    res.scores = float4(good - out_pen * out, good, out, 1.0f);
    res.r0 = float4(best.r0, 0.0f);
    res.r1 = float4(best.r1, 0.0f);
    res.r2 = float4(best.r2, 0.0f);
    res.t_part = float4(best.t, as_type<float>(part_idx));
    results[tg_id] = res;
}

inline void eval_full_counts(
    uint lane,
    uint fine_off,
    uint fine_len,
    float tol,
    float off2,
    float3 r0,
    float3 r1,
    float3 r2,
    float3 t,
    device const PackedPoint* fine_pts,
    constant SurfaceParams& sp,
    device const uint* grid_idx,
    device const PackedPoint* sites,
    thread uint& tot_good,
    thread uint& tot_out
) {
    const float OUT_OFF2 = 1600.0f;
    uint l_good = 0u;
    uint l_out = 0u;
    for (uint i = lane; i < fine_len; i += 32u) {
        PackedPoint pt = fine_pts[fine_off + i];
        float3 q = rot_mul(r0, r1, r2, float3(pt.x, pt.y, pt.z)) + t;
        float h, m2;
        float3 n_s;
        surface_sd(q, sp, grid_idx, sites, h, m2, n_s);
        float3 n_p = rot_mul(r0, r1, r2, decode_oct_normal(pt.normal_oct));
        float c = fabs(dot(n_s, n_p));
        bool on = m2 < off2;
        if (on && fabs(h) < tol && c > 0.93f) l_good += 1u;
        if ((on || m2 < OUT_OFF2) && h > tol && c > 0.5f) l_out += 1u;
    }
    tot_good = simd_sum(l_good);
    tot_out = simd_sum(l_out);
}

inline void finish_fine_score(
    BestPose best,
    BestPose best_s4,
    int status,
    uint tg_id,
    uint lane,
    uint fine_off,
    uint fine_len,
    uint part_idx,
    float pt_area,
    float tol,
    float off,
    float out_pen,
    float3 r0,
    float3 r1,
    float3 r2,
    float3 t,
    device const PackedPoint* fine_pts,
    constant SurfaceParams& sp,
    device const uint* grid_idx,
    device const PackedPoint* sites,
    device RefineResult* results
) {
    float off2 = off * off;
    if (status == 0) {
        if (best_s4.s > 0.0f) {
            uint sg, so;
            eval_full_counts(lane, fine_off, fine_len, tol, off2, best_s4.r0, best_s4.r1, best_s4.r2, best_s4.t, fine_pts, sp, grid_idx, sites, sg, so);
            keep_best(best, sg, so, out_pen, best_s4.r0, best_s4.r1, best_s4.r2, best_s4.t);
        }
        if (lane == 0u) {
            if (best.s > 0.0f) {
                write_result(best, part_idx, pt_area, out_pen, tg_id, results);
            } else {
                RefineResult res;
                res.scores = float4(0.0f);
                res.r0 = float4(0.0f); res.r1 = float4(0.0f); res.r2 = float4(0.0f);
                res.t_part = float4(0.0f, 0.0f, 0.0f, as_type<float>(part_idx));
                results[tg_id] = res;
            }
        }
        return;
    }

    uint tot_good, tot_out;
    eval_full_counts(lane, fine_off, fine_len, tol, off2, r0, r1, r2, t, fine_pts, sp, grid_idx, sites, tot_good, tot_out);
    float fin_s = float(tot_good) - out_pen * float(tot_out);
    // Ties go to the final pose, matching CPU
    if (!(best.s > fin_s)) {
        best.s = fin_s; best.good = tot_good; best.out = tot_out;
        best.r0 = r0; best.r1 = r1; best.r2 = r2; best.t = t;
    }
    // Rescue intermediate stride-4 peak if it beat all full-resolution evaluations
    if (best_s4.s * 4.0f > best.s) {
        uint sg, so;
        eval_full_counts(lane, fine_off, fine_len, tol, off2, best_s4.r0, best_s4.r1, best_s4.r2, best_s4.t, fine_pts, sp, grid_idx, sites, sg, so);
        float s_full = float(sg) - out_pen * float(so);
        if (s_full > best.s) {
            best.s = s_full; best.good = sg; best.out = so;
            best.r0 = best_s4.r0; best.r1 = best_s4.r1; best.r2 = best_s4.r2; best.t = best_s4.t;
        }
    }
    if (lane == 0u) {
        write_result(best, part_idx, pt_area, out_pen, tg_id, results);
    }
}

// Kernel 2A: Specialized 3-DOF 2-stage symmetric ICP (1 SIMD group = 32 lanes, ZERO TG memory/barriers!)
kernel void refine_icp_sym(
    device const PackedPoint* fine_pts [[buffer(0)]],
    device const RefineTask* tasks     [[buffer(1)]],
    constant SurfaceParams& sp         [[buffer(2)]],
    device const uint* grid_idx        [[buffer(3)]],
    device const PackedPoint* sites    [[buffer(4)]],
    device RefineResult* results       [[buffer(5)]],
    uint tg_id                         [[threadgroup_position_in_grid]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    RefineTask task = tasks[tg_id];
    uint fine_off = task.meta.x;
    uint fine_len = task.meta.y;
    uint part_idx = task.meta.z;
    float pt_area = task.t_area.w;
    float3 center_local = task.center_sym.xyz;

    float3 r0 = task.r0.xyz;
    float3 r1 = task.r1.xyz;
    float3 r2 = task.r2.xyz;
    float3 t = task.t_area.xyz;

    const float GATES[12] = {28.0f, 28.0f, 28.0f, 20.0f, 20.0f, 16.0f, 16.0f, 12.0f, 12.0f, 9.0f, 9.0f, 9.0f};
    const float tol = task.r0.w, off2 = task.r1.w * task.r1.w, out_pen = task.r2.w;
    BestPose best = {0.0f, 0u, 0u, r0, r1, r2, t};
    BestPose best_s4 = {0.0f, 0u, 0u, r0, r1, r2, t};
    const float INV_ROT_SCALE = 1.0f / 50.0f;
    const float INV_HUBER_DELTA = 1.0f / 3.0f;
    const float M2_MAX = 81.0f;

    int status = 1; // 1=running, 2=converged, 0=rejected
    for (int iter = 0; iter < 12; ++iter) {
        if (status != 1) break;
        uint step = (fine_len >= 512u && iter >= 1 && iter <= 9) ? 4u : 1u;
        float eff_area = max(pt_area * float(step), 1e-6f);
        uint min_active = uint(ceil(1500.0f / eff_area));
        float abs_lam = 1e-2f / eff_area;

        float3 c_world = rot_mul(r0, r1, r2, center_local) + t;
        float3 pivot = float3(0.0f, c_world.y, c_world.z);
        float h_gate = GATES[iter];

        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a11 = 0.0f, a12 = 0.0f, a22 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
        uint active = 0u, n_good = 0u, n_out = 0u;

        for (uint i = lane * step; i < fine_len; i += 32u * step) {
            PackedPoint pt = fine_pts[fine_off + i];
            float3 q = rot_mul(r0, r1, r2, float3(pt.x, pt.y, pt.z)) + t;
            float h, m2;
            float3 n_s;
            surface_sd(q, sp, grid_idx, sites, h, m2, n_s);
            float cn = fabs(dot(n_s, rot_mul(r0, r1, r2, decode_oct_normal(pt.normal_oct))));
            if (m2 < off2 && fabs(h) < tol && cn > 0.93f) n_good += 1u;
            if ((m2 < off2 || m2 < 1600.0f) && h > tol && cn > 0.5f) n_out += 1u;
            if (m2 >= M2_MAX || fabs(h) >= h_gate || cn <= 0.75f) continue;

            active += 1u;
            float hd = h * INV_HUBER_DELTA;
            float w = rsqrt(1.0f + hd * hd);
            float3 rel = q - pivot;
            float j0 = (rel.y * n_s.z - rel.z * n_s.y) * INV_ROT_SCALE;
            float j1 = n_s.y;
            float j2 = n_s.z;
            float wj0 = w * j0, wj1 = w * j1, wj2 = w * j2;
            a00 += wj0 * j0; a01 += wj0 * j1; a02 += wj0 * j2;
            a11 += wj1 * j1; a12 += wj1 * j2; a22 += wj2 * j2;
            b0 -= wj0 * h;   b1 -= wj1 * h;   b2 -= wj2 * h;
        }

        uint sg = simd_sum(n_good);
        uint so = simd_sum(n_out);
        if (step == 1u) {
            keep_best(best, sg, so, out_pen, r0, r1, r2, t);
        } else {
            keep_best(best_s4, sg, so, out_pen, r0, r1, r2, t);
        }
        uint tot_active = simd_sum(active);
        if (tot_active < min_active) {
            status = 0;
            break;
        }

        float A[3][3];
        float B[3];
        A[0][0] = simd_sum(a00);
        A[0][1] = A[1][0] = simd_sum(a01);
        A[0][2] = A[2][0] = simd_sum(a02);
        A[1][1] = simd_sum(a11);
        A[1][2] = A[2][1] = simd_sum(a12);
        A[2][2] = simd_sum(a22);
        B[0] = simd_sum(b0);
        B[1] = simd_sum(b1);
        B[2] = simd_sum(b2);

        // Every lane holds the exact identical `simd_sum` result -> solve redundantly in registers (0 barriers!)
        float trace = A[0][0] + A[1][1] + A[2][2];
        float lam = 1e-3f * (trace / 3.0f) + abs_lam;
        A[0][0] += lam; A[1][1] += lam; A[2][2] += lam;

        float v[3];
        if (!solve_spd_3(A, B, v)) {
            status = 0;
            break;
        }
        float wx = clamp(v[0] * INV_ROT_SCALE, -0.35f, 0.35f);
        float3 dt = float3(0.0f, v[1], v[2]);
        float dlen = length(dt);
        if (dlen > 25.0f) dt *= (25.0f / dlen);

        // Specialized X-axis rotation (no general Rodrigues needed!)
        float s = sin(wx), c = cos(wx);
        float3 d0 = float3(1.0f, 0.0f, 0.0f);
        float3 d1 = float3(0.0f, c, -s);
        float3 d2 = float3(0.0f, s,  c);
        float3 nr0, nr1, nr2;
        mat3_mul_rows(d0, d1, d2, r0, r1, r2, nr0, nr1, nr2);
        r0 = nr0; r1 = nr1; r2 = nr2;
        t = pivot + rot_mul(d0, d1, d2, t - pivot) + dt;

        // Only break on convergence once inside the final full-res 9-LDU gate!
        if (iter >= 10 && fabs(wx) < 1e-4f && dlen < 0.03f) {
            status = 2;
        }
    }

    finish_fine_score(
        best, best_s4, status, tg_id, lane, fine_off, fine_len, part_idx, pt_area,
        task.r0.w, task.r1.w, task.r2.w,
        r0, r1, r2, t,
        fine_pts, sp, grid_idx, sites, results
    );
}

// Kernel 2B: Specialized 6-DOF 2-stage free ICP (1 SIMD group = 32 lanes, ZERO TG memory/barriers!)
kernel void refine_icp_free(
    device const PackedPoint* fine_pts [[buffer(0)]],
    device const RefineTask* tasks     [[buffer(1)]],
    constant SurfaceParams& sp         [[buffer(2)]],
    device const uint* grid_idx        [[buffer(3)]],
    device const PackedPoint* sites    [[buffer(4)]],
    device RefineResult* results       [[buffer(5)]],
    uint tg_id                         [[threadgroup_position_in_grid]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    RefineTask task = tasks[tg_id];
    uint fine_off = task.meta.x;
    uint fine_len = task.meta.y;
    uint part_idx = task.meta.z;
    float pt_area = task.t_area.w;
    float3 center_local = task.center_sym.xyz;

    float3 r0 = task.r0.xyz;
    float3 r1 = task.r1.xyz;
    float3 r2 = task.r2.xyz;
    float3 t = task.t_area.xyz;

    const float GATES[12] = {28.0f, 28.0f, 28.0f, 20.0f, 20.0f, 16.0f, 16.0f, 12.0f, 12.0f, 9.0f, 9.0f, 9.0f};
    const float tol = task.r0.w, off2 = task.r1.w * task.r1.w, out_pen = task.r2.w;
    BestPose best = {0.0f, 0u, 0u, r0, r1, r2, t};
    BestPose best_s4 = {0.0f, 0u, 0u, r0, r1, r2, t};
    const float INV_ROT_SCALE = 1.0f / 50.0f;
    const float INV_HUBER_DELTA = 1.0f / 3.0f;
    const float M2_MAX = 81.0f;

    int status = 1;
    for (int iter = 0; iter < 12; ++iter) {
        if (status != 1) break;
        uint step = (fine_len >= 512u && iter >= 1 && iter <= 9) ? 4u : 1u;
        float eff_area = max(pt_area * float(step), 1e-6f);
        uint min_active = uint(ceil(1500.0f / eff_area));
        float abs_lam = 1e-2f / eff_area;

        float3 pivot = rot_mul(r0, r1, r2, center_local) + t;
        float h_gate = GATES[iter];

        // Explicitly unrolled 21 upper-triangular + 6 RHS scalars (zero dynamic indexing!)
        float a00=0, a01=0, a02=0, a03=0, a04=0, a05=0;
        float        a11=0, a12=0, a13=0, a14=0, a15=0;
        float               a22=0, a23=0, a24=0, a25=0;
        float                      a33=0, a34=0, a35=0;
        float                             a44=0, a45=0;
        float                                    a55=0;
        float b0=0, b1=0, b2=0, b3=0, b4=0, b5=0;
        uint active = 0u, n_good = 0u, n_out = 0u;

        for (uint i = lane * step; i < fine_len; i += 32u * step) {
            PackedPoint pt = fine_pts[fine_off + i];
            float3 q = rot_mul(r0, r1, r2, float3(pt.x, pt.y, pt.z)) + t;
            float h, m2;
            float3 n_s;
            surface_sd(q, sp, grid_idx, sites, h, m2, n_s);
            float cn = fabs(dot(n_s, rot_mul(r0, r1, r2, decode_oct_normal(pt.normal_oct))));
            if (m2 < off2 && fabs(h) < tol && cn > 0.93f) n_good += 1u;
            if ((m2 < off2 || m2 < 1600.0f) && h > tol && cn > 0.5f) n_out += 1u;
            if (m2 >= M2_MAX || fabs(h) >= h_gate || cn <= 0.75f) continue;

            active += 1u;
            float hd = h * INV_HUBER_DELTA;
            float w = rsqrt(1.0f + hd * hd);
            float3 rxn = cross(q - pivot, n_s) * INV_ROT_SCALE;
            float j0 = rxn.x, j1 = rxn.y, j2 = rxn.z;
            float j3 = n_s.x, j4 = n_s.y, j5 = n_s.z;

            float w0 = w * j0, w1 = w * j1, w2 = w * j2;
            float w3 = w * j3, w4 = w * j4, w5 = w * j5;

            a00 += w0 * j0; a01 += w0 * j1; a02 += w0 * j2; a03 += w0 * j3; a04 += w0 * j4; a05 += w0 * j5;
            a11 += w1 * j1; a12 += w1 * j2; a13 += w1 * j3; a14 += w1 * j4; a15 += w1 * j5;
            a22 += w2 * j2; a23 += w2 * j3; a24 += w2 * j4; a25 += w2 * j5;
            a33 += w3 * j3; a34 += w3 * j4; a35 += w3 * j5;
            a44 += w4 * j4; a45 += w4 * j5;
            a55 += w5 * j5;

            b0 -= w0 * h; b1 -= w1 * h; b2 -= w2 * h;
            b3 -= w3 * h; b4 -= w4 * h; b5 -= w5 * h;
        }

        uint sg = simd_sum(n_good);
        uint so = simd_sum(n_out);
        if (step == 1u) {
            keep_best(best, sg, so, out_pen, r0, r1, r2, t);
        } else {
            keep_best(best_s4, sg, so, out_pen, r0, r1, r2, t);
        }
        uint tot_active = simd_sum(active);
        if (tot_active < min_active) {
            status = 0;
            break;
        }

        float A[6][6];
        float B[6];
        A[0][0] = simd_sum(a00);
        A[0][1] = A[1][0] = simd_sum(a01);
        A[0][2] = A[2][0] = simd_sum(a02);
        A[0][3] = A[3][0] = simd_sum(a03);
        A[0][4] = A[4][0] = simd_sum(a04);
        A[0][5] = A[5][0] = simd_sum(a05);
        A[1][1] = simd_sum(a11);
        A[1][2] = A[2][1] = simd_sum(a12);
        A[1][3] = A[3][1] = simd_sum(a13);
        A[1][4] = A[4][1] = simd_sum(a14);
        A[1][5] = A[5][1] = simd_sum(a15);
        A[2][2] = simd_sum(a22);
        A[2][3] = A[3][2] = simd_sum(a23);
        A[2][4] = A[4][2] = simd_sum(a24);
        A[2][5] = A[5][2] = simd_sum(a25);
        A[3][3] = simd_sum(a33);
        A[3][4] = A[4][3] = simd_sum(a34);
        A[3][5] = A[5][3] = simd_sum(a35);
        A[4][4] = simd_sum(a44);
        A[4][5] = A[5][4] = simd_sum(a45);
        A[5][5] = simd_sum(a55);

        B[0] = simd_sum(b0); B[1] = simd_sum(b1); B[2] = simd_sum(b2);
        B[3] = simd_sum(b3); B[4] = simd_sum(b4); B[5] = simd_sum(b5);

        float trace = A[0][0] + A[1][1] + A[2][2] + A[3][3] + A[4][4] + A[5][5];
        float lam = 1e-3f * (trace / 6.0f) + abs_lam;
        for (int i = 0; i < 6; ++i) A[i][i] += lam;

        // Solve in lane 0 and broadcast 6 floats via simd_broadcast (zero barriers, zero TG memory!)
        float v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0;
        int ok = 1;
        if (lane == 0u) {
            float v[6];
            if (!solve_spd_6(A, B, v)) {
                ok = 0;
            } else {
                v0 = v[0]; v1 = v[1]; v2 = v[2]; v3 = v[3]; v4 = v[4]; v5 = v[5];
            }
        }
        ok = simd_broadcast(ok, 0);
        if (ok == 0) {
            status = 0;
            break;
        }
        float3 omega = float3(simd_broadcast(v0, 0), simd_broadcast(v1, 0), simd_broadcast(v2, 0)) * INV_ROT_SCALE;
        float olen = length(omega);
        if (olen > 0.35f) omega *= (0.35f / olen);
        float3 dt = float3(simd_broadcast(v3, 0), simd_broadcast(v4, 0), simd_broadcast(v5, 0));
        float dlen = length(dt);
        if (dlen > 25.0f) dt *= (25.0f / dlen);

        float3 d0, d1, d2, nr0, nr1, nr2;
        rodrigues_rows(omega, d0, d1, d2);
        mat3_mul_rows(d0, d1, d2, r0, r1, r2, nr0, nr1, nr2);
        r0 = nr0; r1 = nr1; r2 = nr2;
        t = pivot + rot_mul(d0, d1, d2, t - pivot) + dt;

        if (iter >= 10 && olen < 1e-4f && dlen < 0.03f) {
            status = 2;
        }
    }

    finish_fine_score(
        best, best_s4, status, tg_id, lane, fine_off, fine_len, part_idx, pt_area,
        task.r0.w, task.r1.w, task.r2.w,
        r0, r1, r2, t,
        fine_pts, sp, grid_idx, sites, results
    );
}
