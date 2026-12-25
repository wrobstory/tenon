//! Offline parallel builder for `parts.atlas` v5 (atomic temp-file publish, compact 16B skins,
//! solid boxes, scale-aware normal-checked symmetry, and fixed Fourier descriptors).

use crate::{
    ATLAS_MAGIC, ATLAS_VERSION, AtlasHeader, COARSE_POINTS_PER_PART, ConnectorRecord,
    FINE_POINTS_PER_PART, FLAG_HAS_COLORS, FLAG_LITTLE_ENDIAN, OUTLINE_FOURIER_BINS, OutlineView,
    PART_LOOKUP_ONLY, PartRecord, Reflection, SkinPoint, SolidBox, encode_oct_normal,
};
use crate::solid::solid_boxes;
use anyhow::{Context, Result};
use tenon_ldraw::{LDrawLibrary, PartGeometry, RebrickableColors, Triangle};
use bytemuck::{Pod, bytes_of, cast_slice};
use glam::{Mat3, Vec2, Vec3};
use rayon::prelude::*;
use regex::Regex;
use rustfft::{FftPlanner, num_complex::Complex};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

/// Configuration for building an atlas.
#[derive(Debug, Clone)]
pub struct BuildConfig {
    /// Exclude stickers, patterns, minifigs, Duplo, etc. by default.
    pub skip_non_structural: bool,
    /// Only include canonical numeric part IDs matching `^\d+[a-z]?$`, and those that end in `-f1`, `-f2`, ... (one
    /// position of a moving or flexible part).
    pub canonical_ids_only: bool,
    /// Minimum bounding-box max extent in LDU to include.
    pub min_extent: f32,
    /// Parts with a larger bounding-box max extent in LDU can be looked up, but not searched.
    pub max_extent: f32,
}

impl Default for BuildConfig {
    fn default() -> Self {
        Self {
            skip_non_structural: true,
            canonical_ids_only: true,
            min_extent: 8.0,
            max_extent: 640.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BuildStats {
    pub scanned_parts: usize,
    pub baked_parts: usize,
    pub total_coarse_points: usize,
    pub total_fine_points: usize,
    pub total_connectors: usize,
    pub output_bytes: u64,
}

/// Of 256 skin samples.
const MAX_MIRROR_MISSES: usize = 25;

struct BakedPart {
    id: String,
    desc: String,
    colors: Vec<u16>,
    bbox_min: [f32; 3],
    bbox_max: [f32; 3],
    total_area: f32,
    max_extent: f32,
    mid_extent: f32,
    axis_area: [f32; 3],
    sym_flags: u32,
    coarse: Vec<SkinPoint>,
    fine: Vec<SkinPoint>,
    outlines: [OutlineView; 3],
    connectors: Vec<ConnectorRecord>,
    boxes: Vec<SolidBox>,
}

const SKIP_PATTERN: &str = concat!(
    r"(?i)Pattern|Sticker|Minifig|Duplo|Quatro|Baseplate|Fabuland|Znap|Primo|Scala|",
    r"Figure|Train Track|Animal|Plant|Electric|Flag|Mursten|Modulex|Constraction Head|",
    r"Belville|Clikits|Homemaker|Hero Factory|Bionicle"
);

/// Compile an LDraw library (+ optional Rebrickable colors) into a binary `parts.atlas`,
/// writing atomically via a temporary file + `sync_all` + `rename` so live `mmap` readers never SIGBUS.
pub fn build_atlas<P: AsRef<Path>>(
    lib: &LDrawLibrary,
    rebrickable: Option<&RebrickableColors>,
    out_path: P,
    cfg: &BuildConfig,
) -> Result<BuildStats> {
    let id_re = Regex::new(r"^\d+[a-z]?(-f\d+)?$")?;
    let skip_re = Regex::new(SKIP_PATTERN)?;

    let candidate_ids: Vec<String> = lib
        .part_ids()
        .iter()
        .filter(|id| !cfg.canonical_ids_only || id_re.is_match(id))
        .cloned()
        .collect();
    let scanned_parts = candidate_ids.len();

    let mut planner = FftPlanner::<f32>::new();
    let fft64 = planner.plan_fft_forward(64);

    let mut baked: Vec<BakedPart> = candidate_ids
        .par_iter()
        .filter_map(|id| {
            // Renamed parts (`~Moved to 3023b`), `~`/`=`/`_` subparts and aliases, and the positions
            // of a moving part (`-f1`) must not show up twice in searches, and very large parts not at
            // all, but models use them: bake them so that they can only be looked up by name.
            let raw = lib.raw_title(id)?;
            let title = lib.description(id)?;
            let hidden = |t: &str| t.starts_with(['~', '=', '_']);
            if cfg.skip_non_structural && skip_re.is_match(&title) {
                return None;
            }
            let geom = lib.load_part(id)?;
            let mut part = bake_part(&geom, rebrickable, cfg, Arc::clone(&fft64))?;
            if hidden(&raw) || id.contains('-') || part.max_extent > cfg.max_extent {
                part.desc = title;
                part.sym_flags |= PART_LOOKUP_ONLY;
            }
            Some(part)
        })
        .collect();

    baked.sort_by(|a, b| a.id.cmp(&b.id));
    let mirrors: Vec<u32> =
        (0..baked.len()).into_par_iter().map(|i| find_mirror_image(lib, &baked, i)).collect();
    for (part, m) in baked.iter_mut().zip(mirrors) {
        part.sym_flags |= m;
    }

    let mut parts: Vec<PartRecord> = Vec::with_capacity(baked.len());
    let mut strings: Vec<u8> = Vec::new();
    let mut coarse_pts: Vec<SkinPoint> = Vec::with_capacity(baked.len() * COARSE_POINTS_PER_PART);
    let mut fine_pts: Vec<SkinPoint> = Vec::with_capacity(baked.len() * FINE_POINTS_PER_PART);
    let mut outlines: Vec<OutlineView> = Vec::with_capacity(baked.len() * 3);
    let mut conns: Vec<ConnectorRecord> = Vec::new();
    let mut boxes: Vec<SolidBox> = Vec::new();
    let mut color_ovf: Vec<u16> = Vec::new();

    for bp in &baked {
        let id_off = strings.len() as u32;
        strings.extend_from_slice(bp.id.as_bytes());
        let id_len = bp.id.len() as u32;

        let desc_off = strings.len() as u32;
        strings.extend_from_slice(bp.desc.as_bytes());
        let desc_len = bp.desc.len() as u32;

        let coarse_off = coarse_pts.len() as u32;
        let coarse_len = bp.coarse.len() as u32;
        coarse_pts.extend_from_slice(&bp.coarse);

        let fine_off = fine_pts.len() as u32;
        let fine_len = bp.fine.len() as u32;
        fine_pts.extend_from_slice(&bp.fine);

        let outline_idx = outlines.len() as u32;
        outlines.extend_from_slice(&bp.outlines);

        let conn_off = conns.len() as u32;
        let conn_len = bp.connectors.len() as u32;
        conns.extend_from_slice(&bp.connectors);

        let box_off = boxes.len() as u32;
        let box_len = bp.boxes.len() as u32;
        boxes.extend_from_slice(&bp.boxes);

        let mut color_bits = [0u64; 4];
        let color_ovf_off = color_ovf.len() as u32;
        for &cid in &bp.colors {
            if cid < 256 {
                color_bits[(cid as usize) >> 6] |= 1u64 << ((cid as usize) & 63);
            } else {
                color_ovf.push(cid);
            }
        }
        let color_ovf_len = color_ovf.len() as u32 - color_ovf_off;

        parts.push(PartRecord {
            color_bits,
            bbox_min: bp.bbox_min,
            total_area: bp.total_area,
            bbox_max: bp.bbox_max,
            max_extent: bp.max_extent,
            axis_area: bp.axis_area,
            mid_extent: bp.mid_extent,
            id_off,
            id_len,
            desc_off,
            desc_len,
            coarse_off,
            coarse_len,
            fine_off,
            fine_len,
            outline_idx,
            conn_off,
            conn_len,
            box_off,
            box_len,
            color_ovf_off,
            color_ovf_len,
            sym_flags: bp.sym_flags,
        });
    }

    let align64 = |v: u64| (v + 63) & !63;
    let mut cursor = align64(std::mem::size_of::<AtlasHeader>() as u64);

    let parts_off = cursor;
    cursor = align64(cursor + (parts.len() * std::mem::size_of::<PartRecord>()) as u64);

    let strings_off = cursor;
    cursor = align64(cursor + strings.len() as u64);

    let coarse_off = cursor;
    cursor = align64(cursor + (coarse_pts.len() * std::mem::size_of::<SkinPoint>()) as u64);

    let fine_off = cursor;
    cursor = align64(cursor + (fine_pts.len() * std::mem::size_of::<SkinPoint>()) as u64);

    let outlines_off = cursor;
    cursor = align64(cursor + (outlines.len() * std::mem::size_of::<OutlineView>()) as u64);

    let conns_off = cursor;
    cursor = align64(cursor + (conns.len() * std::mem::size_of::<ConnectorRecord>()) as u64);

    let boxes_off = cursor;
    cursor = align64(cursor + (boxes.len() * std::mem::size_of::<SolidBox>()) as u64);

    let color_ovf_off = cursor;
    let total_size = align64(cursor + (color_ovf.len() * std::mem::size_of::<u16>()) as u64);

    let mut flags = FLAG_LITTLE_ENDIAN;
    if rebrickable.is_some_and(|r| !r.is_empty()) {
        flags |= FLAG_HAS_COLORS;
    }

    let header = AtlasHeader {
        magic: ATLAS_MAGIC,
        version: ATLAS_VERSION,
        part_count: parts.len() as u32,
        flags,
        parts_off,
        parts_len: parts.len() as u64,
        strings_off,
        strings_len: strings.len() as u64,
        coarse_off,
        coarse_len: coarse_pts.len() as u64,
        fine_off,
        fine_len: fine_pts.len() as u64,
        outlines_off,
        outlines_len: outlines.len() as u64,
        conns_off,
        conns_len: conns.len() as u64,
        boxes_off,
        boxes_len: boxes.len() as u64,
        color_ovf_off,
        color_ovf_len: color_ovf.len() as u64,
    };

    let out_path = out_path.as_ref();
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    // Atomic publish: write to sibling temp file, fsync, then rename so active mmap readers never SIGBUS
    let tmp_name = format!(
        ".{}.tmp.{}",
        out_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("parts.atlas"),
        std::process::id()
    );
    let tmp_path = out_path.with_file_name(tmp_name);
    {
        let file = File::create(&tmp_path)
            .with_context(|| format!("creating temp atlas {}", tmp_path.display()))?;
        let mut w = BufWriter::new(file);
        let mut pos: u64 = 0;

        write_padded(&mut w, &mut pos, bytes_of(&header), parts_off)?;
        write_slice_padded(&mut w, &mut pos, &parts, strings_off)?;
        write_padded(&mut w, &mut pos, &strings, coarse_off)?;
        write_slice_padded(&mut w, &mut pos, &coarse_pts, fine_off)?;
        write_slice_padded(&mut w, &mut pos, &fine_pts, outlines_off)?;
        write_slice_padded(&mut w, &mut pos, &outlines, conns_off)?;
        write_slice_padded(&mut w, &mut pos, &conns, boxes_off)?;
        write_slice_padded(&mut w, &mut pos, &boxes, color_ovf_off)?;
        write_slice_padded(&mut w, &mut pos, &color_ovf, total_size)?;
        w.flush()?;
        w.into_inner()?.sync_all()?;
    }
    fs::rename(&tmp_path, out_path)
        .with_context(|| format!("atomically publishing {}", out_path.display()))?;

    Ok(BuildStats {
        scanned_parts,
        baked_parts: parts.len(),
        total_coarse_points: coarse_pts.len(),
        total_fine_points: fine_pts.len(),
        total_connectors: conns.len(),
        output_bytes: total_size,
    })
}

fn write_padded(w: &mut BufWriter<File>, pos: &mut u64, data: &[u8], next_off: u64) -> Result<()> {
    w.write_all(data)?;
    *pos += data.len() as u64;
    if next_off > *pos {
        let pad = (next_off - *pos) as usize;
        static ZEROS: [u8; 64] = [0u8; 64];
        let mut rem = pad;
        while rem > 0 {
            let chunk = rem.min(ZEROS.len());
            w.write_all(&ZEROS[..chunk])?;
            rem -= chunk;
        }
        *pos = next_off;
    }
    Ok(())
}

fn write_slice_padded<T: Pod>(
    w: &mut BufWriter<File>,
    pos: &mut u64,
    slice: &[T],
    next_off: u64,
) -> Result<()> {
    write_padded(w, pos, cast_slice(slice), next_off)
}

fn bake_part(
    geom: &PartGeometry,
    rebrickable: Option<&RebrickableColors>,
    cfg: &BuildConfig,
    fft64: Arc<dyn rustfft::Fft<f32>>,
) -> Option<BakedPart> {
    if geom.triangles.is_empty() {
        return None;
    }

    let mut valid_tris: Vec<(&Triangle, Vec3, f32)> = Vec::with_capacity(geom.triangles.len());
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    let mut total_area = 0.0f32;
    let mut axis_area = [0.0f32; 3];

    for t in &geom.triangles {
        let n_raw = (t.v1 - t.v0).cross(t.v2 - t.v0);
        let len = n_raw.length();
        if len <= 0.5 || !len.is_finite() {
            continue;
        }
        let area = 0.5 * len;
        let n = n_raw / len;
        total_area += area;
        if n.x.abs() > 0.5 {
            axis_area[0] += area;
        }
        if n.y.abs() > 0.5 {
            axis_area[1] += area;
        }
        if n.z.abs() > 0.5 {
            axis_area[2] += area;
        }
        bmin = bmin.min(t.v0).min(t.v1).min(t.v2);
        bmax = bmax.max(t.v0).max(t.v1).max(t.v2);
        valid_tris.push((t, n, area));
    }

    if valid_tris.is_empty() || total_area < 10.0 {
        return None;
    }

    let ext = bmax - bmin;
    let mut sorted_ext = [ext.x, ext.y, ext.z];
    sorted_ext.sort_by(|a, b| a.total_cmp(b));
    let max_extent = sorted_ext[2];
    let mid_extent = sorted_ext[1];
    if max_extent < cfg.min_extent {
        return None;
    }

    let mut cdf = Vec::with_capacity(valid_tris.len());
    let mut acc = 0.0f32;
    for &(_, _, a) in &valid_tris {
        acc += a;
        cdf.push(acc);
    }

    let seed = fnv1a_64(geom.part_id.as_bytes());
    let fine = sample_stratified(
        &valid_tris,
        &cdf,
        total_area,
        FINE_POINTS_PER_PART,
        seed ^ 0x9E37_79B9_7F4A_7C15,
    );
    let coarse = sample_stratified(
        &valid_tris,
        &cdf,
        total_area,
        COARSE_POINTS_PER_PART,
        seed ^ 0xBF58_476D_1CE4_E5B9,
    );

    let center = 0.5 * (bmin + bmax);
    let mut sym_flags = compute_symmetry_flags(&fine, &valid_tris, center, ext);
    if geom.bfc_certified {
        sym_flags |= 1u32 << 3;
    }

    let outlines = [
        bake_outline_view(&geom.triangles, Vec3::X, Vec3::Z, &fft64),
        bake_outline_view(&geom.triangles, Vec3::Z, Vec3::Y, &fft64),
        bake_outline_view(&geom.triangles, Vec3::X, Vec3::Y, &fft64),
    ];

    let connectors: Vec<ConnectorRecord> = geom
        .connectors
        .iter()
        .map(|c| ConnectorRecord {
            pos: c.pos.to_array(),
            kind: c.kind as u32,
            axis: c.axis.to_array(),
            half_len: c.half_len,
            arm: c.arm.to_array(),
        })
        .collect();

    let solid_tris: Vec<[Vec3; 3]> = geom.triangles.iter().map(|t| [t.v0, t.v1, t.v2]).collect();
    let boxes = solid_boxes(&solid_tris);

    let colors = rebrickable
        .map(|r| r.colors_for(&geom.part_id))
        .unwrap_or_default();

    Some(BakedPart {
        id: geom.part_id.clone(),
        desc: geom.description.clone(),
        colors,
        bbox_min: bmin.to_array(),
        bbox_max: bmax.to_array(),
        total_area,
        max_extent,
        mid_extent,
        axis_area,
        sym_flags,
        coarse,
        fine,
        outlines,
        connectors,
        boxes,
    })
}

/// `sym_flags` bits naming the mirror image of a part: itself, turned or not, or another part. Tries the
/// parts of the same size and area in every orientation in which the boxes match. Studs, pins and holes
/// have to end up in the right places first, then as much of the skin as possible: a left door is almost
/// its own mirror image when stood on its head, but the right door is a better one.
fn find_mirror_image(lib: &LDrawLibrary, baked: &[BakedPart], idx: usize) -> u32 {
    let part = &baked[idx];
    let size = |p: &BakedPart| Vec3::from_array(p.bbox_max) - Vec3::from_array(p.bbox_min);
    let center = |p: &BakedPart| 0.5 * (Vec3::from_array(p.bbox_max) + Vec3::from_array(p.bbox_min));
    let mut best: Option<((usize, usize), u32)> = None;
    let others = (0..baked.len()).filter(|&j| j != idx && baked[j].sym_flags & PART_LOOKUP_ONLY == 0);
    for j in std::iter::once(idx).chain(others) {
        let other = &baked[j];
        if (other.max_extent - part.max_extent).abs() > 1.0
            || (other.mid_extent - part.mid_extent).abs() > 1.0
            || (other.total_area / part.total_area - 1.0).abs() > 0.03
        {
            continue;
        }
        let Some(geom) = lib.load_part(&other.id) else { continue };
        let tris: Vec<(&Triangle, Vec3, f32)> = geom
            .triangles
            .iter()
            .filter_map(|t| {
                let n = (t.v1 - t.v0).cross(t.v2 - t.v0);
                (n.length() > 0.5).then(|| (t, n.normalize(), 0.0))
            })
            .collect();
        for s in Reflection::all() {
            let m = s.matrix();
            let turned = (m * size(part)).abs();
            if (turned - size(other)).abs().max_element() > 1.0 {
                continue;
            }
            let map = |p: Vec3| m * (p - center(part)) + center(other);
            // The part's own mirror planes, found with a wider tolerance, always count
            let plane = j == idx && s.0.is_power_of_two() && part.sym_flags & 0b111 & s.0 != 0;
            if !plane && count_misses(&part.fine, &tris, map, m, 1.0, MAX_MIRROR_MISSES).is_none() {
                continue;
            }
            let misses = count_misses(&part.fine, &tris, map, m, 0.25, usize::MAX).unwrap_or(usize::MAX);
            let rank = (connectors_off(&part.connectors, &other.connectors, map, m), misses);
            if best.is_none_or(|(b, _)| rank < b) {
                best = Some((rank, (j as u32 + 1) << 11 | s.0 << 5));
            }
        }
        // Symmetric up to a few samples: no other part can be meant
        if j == idx && best.is_some_and(|((off, misses), _)| off == 0 && misses <= 5) {
            break;
        }
    }
    best.map_or(0, |(_, bits)| bits)
}

/// How many connectors of `a`, moved by `map`, have no counterpart in `b`.
fn connectors_off(
    a: &[ConnectorRecord],
    b: &[ConnectorRecord],
    map: impl Fn(Vec3) -> Vec3,
    turn: Mat3,
) -> usize {
    a.iter()
        .filter(|c| {
            let (pos, axis) = (map(Vec3::from_array(c.pos)), turn * Vec3::from_array(c.axis));
            !b.iter().any(|d| {
                // Studs and anti-studs have a direction, the ends of a hole are alike
                let cos = axis.dot(Vec3::from_array(d.axis));
                c.kind == d.kind
                    && pos.distance(Vec3::from_array(d.pos)) < 1.5
                    && (c.half_len - d.half_len).abs() < 1.5
                    && if c.half_len == 0.0 { cos > 0.95 } else { cos.abs() > 0.95 }
            })
        })
        .count()
}

/// How many of about 256 skin samples, moved by `map`, are not on the triangles (within `tol` and with
/// the same normal up to sign). `None` if more than `limit`.
fn count_misses(
    pts: &[SkinPoint],
    tris: &[(&Triangle, Vec3, f32)],
    map: impl Fn(Vec3) -> Vec3,
    turn: Mat3,
    tol: f32,
    limit: usize,
) -> Option<usize> {
    let mut misses = 0;
    for p in pts.iter().step_by((pts.len() / 256).max(1)) {
        let (m, mn) = (map(Vec3::from_array(p.pos)), turn * p.normal());
        // Unsigned normal test because uncertified parts can flip winding
        let hit = tris.iter().any(|&(t, n, _)| {
            mn.dot(n).abs() >= 0.70
                && (m - t.v0).dot(n).abs() <= tol
                && point_triangle_dist2(m, t.v0, t.v1, t.v2) <= tol * tol
        });
        if !hit {
            misses += 1;
            if misses > limit {
                return None;
            }
        }
    }
    Some(misses)
}

fn sample_stratified(
    tris: &[(&Triangle, Vec3, f32)],
    cdf: &[f32],
    total_area: f32,
    count: usize,
    seed: u64,
) -> Vec<SkinPoint> {
    let mut rng = fastrand::Rng::with_seed(seed);
    let mut out = Vec::with_capacity(count);
    let step = total_area / (count as f32);

    for k in 0..count {
        let target = ((k as f32) + rng.f32()) * step;
        let idx = cdf
            .partition_point(|&v| v < target)
            .min(tris.len().saturating_sub(1));
        let (t, n, _) = tris[idx];
        let mut u = rng.f32();
        let mut v = rng.f32();
        if u + v > 1.0 {
            u = 1.0 - u;
            v = 1.0 - v;
        }
        let p = t.v0 + u * (t.v1 - t.v0) + v * (t.v2 - t.v0);
        out.push(SkinPoint {
            pos: p.to_array(),
            normal_oct: encode_oct_normal(n),
        });
    }
    out
}

/// Exact, normal-checked 3-axis mirror symmetry.
///
/// Every skin sample is mirrored and its distance to the part's own *triangles* is measured. (Comparing
/// against the other samples instead fails every large part: 256 samples on a big panel sit ~15 LDU
/// apart, further than any useful tolerance.) Requires BOTH position and reflected normal agreement
/// (prevents thin asymmetric shells and stud-top / hollow-bottom bricks like `3001` from passing
/// symmetry along their asymmetric axis).
fn compute_symmetry_flags(
    pts: &[SkinPoint],
    tris: &[(&Triangle, Vec3, f32)],
    center: Vec3,
    ext: Vec3,
) -> u32 {
    if pts.len() < 8 {
        return 0;
    }
    // At most 10% may miss their mirror image (small one-sided details)
    let mut flags = 0u32;
    for axis in 0..3 {
        let tol = (0.20 * ext[axis]).clamp(0.5, 2.0);
        let mut d = Vec3::ONE;
        d[axis] = -1.0;
        let m = Mat3::from_diagonal(d);
        if count_misses(pts, tris, |p| m * (p - center) + center, m, tol, MAX_MIRROR_MISSES).is_some() {
            flags |= 1u32 << axis;
        }
    }
    flags
}

/// Squared distance from `p` to triangle `abc` (Ericson, Real-Time Collision Detection 5.1.5).
fn point_triangle_dist2(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length_squared();
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length_squared();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return (ap - ab * (d1 / (d1 - d3))).length_squared();
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length_squared();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return (ap - ac * (d2 / (d2 - d6))).length_squared();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (bp - (c - b) * w).length_squared();
    }
    let denom = 1.0 / (va + vb + vc);
    (ap - ab * (vb * denom) - ac * (vc * denom)).length_squared()
}

/// Rasterize a 64x64 binary silhouette mask (pixel-center test) and compute orientation-invariant
/// PCA aspect ratio + DC-normalized radial Fourier descriptor with interpolated angular bins.
fn bake_outline_view(
    tris: &[Triangle],
    u_axis: Vec3,
    v_axis: Vec3,
    fft64: &Arc<dyn rustfft::Fft<f32>>,
) -> OutlineView {
    let mut min2 = Vec2::splat(f32::INFINITY);
    let mut max2 = Vec2::splat(f32::NEG_INFINITY);
    let mut proj: Vec<[Vec2; 3]> = Vec::with_capacity(tris.len());

    for t in tris {
        let p0 = Vec2::new(t.v0.dot(u_axis), t.v0.dot(v_axis));
        let p1 = Vec2::new(t.v1.dot(u_axis), t.v1.dot(v_axis));
        let p2 = Vec2::new(t.v2.dot(u_axis), t.v2.dot(v_axis));
        min2 = min2.min(p0).min(p1).min(p2);
        max2 = max2.max(p0).max(p1).max(p2);
        proj.push([p0, p1, p2]);
    }

    let center = 0.5 * (min2 + max2);
    let ext = (max2 - min2).max(Vec2::splat(1.0));
    let half_extent = 0.5 * ext.x.max(ext.y) * 1.04;
    let step = (2.0 * half_extent) / 64.0;
    let inv_step = 1.0 / step;

    let mut mask = [0u64; 64];
    for [a, b, c] in &proj {
        let q0 = (*a - center) * inv_step + Vec2::splat(32.0);
        let q1 = (*b - center) * inv_step + Vec2::splat(32.0);
        let q2 = (*c - center) * inv_step + Vec2::splat(32.0);
        raster_triangle_64(q0, q1, q2, &mut mask);
    }

    let (filled, cx, cy, aspect) = mask_moments(&mask);
    let area = (filled as f32) * step * step;
    let box_area = ext.x * ext.y;
    let solidity = (area / box_area).clamp(0.0, 1.0);
    let fourier = radial_fourier_descriptor(&mask, cx, cy, fft64);

    OutlineView {
        mask,
        fourier,
        area,
        half_extent,
        aspect,
        solidity,
        centroid_x: cx,
        centroid_y: cy,
    }
}

/// Compute filled pixel count, centroid `(cx, cy)`, and rotation-invariant PCA aspect ratio
/// (`sqrt(lambda_min / lambda_max)`) of a 64x64 binary mask.
pub fn mask_moments(mask: &[u64; 64]) -> (u32, f32, f32, f32) {
    let mut filled = 0u32;
    let mut sx = 0.0f32;
    let mut sy = 0.0f32;
    for (y, &row) in mask.iter().enumerate() {
        let mut r = row;
        while r != 0 {
            let x = r.trailing_zeros() as usize;
            filled += 1;
            sx += x as f32 + 0.5;
            sy += y as f32 + 0.5;
            r &= r - 1;
        }
    }
    if filled == 0 {
        return (0, 32.0, 32.0, 1.0);
    }
    let inv = 1.0 / (filled as f32);
    let cx = sx * inv;
    let cy = sy * inv;
    let mut cxx = 0.0f32;
    let mut cyy = 0.0f32;
    let mut cxy = 0.0f32;
    for (y, &row) in mask.iter().enumerate() {
        let dy = (y as f32 + 0.5) - cy;
        let mut r = row;
        while r != 0 {
            let x = r.trailing_zeros() as usize;
            let dx = (x as f32 + 0.5) - cx;
            cxx += dx * dx;
            cyy += dy * dy;
            cxy += dx * dy;
            r &= r - 1;
        }
    }
    let tr = cxx + cyy;
    let disc = ((cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy).sqrt();
    let lam_max = (0.5 * (tr + disc)).max(1e-6);
    let lam_min = (0.5 * (tr - disc)).max(0.0);
    let aspect = (lam_min / lam_max).sqrt().clamp(0.0, 1.0);
    (filled, cx, cy, aspect)
}

pub fn raster_triangle_64(a: Vec2, b: Vec2, c: Vec2, mask: &mut [u64; 64]) {
    let min_x = a.x.min(b.x).min(c.x).floor().clamp(0.0, 63.0) as usize;
    let max_x = a.x.max(b.x).max(c.x).ceil().clamp(0.0, 63.0) as usize;
    let min_y = a.y.min(b.y).min(c.y).floor().clamp(0.0, 63.0) as usize;
    let max_y = a.y.max(b.y).max(c.y).ceil().clamp(0.0, 63.0) as usize;

    let e0 = b - a;
    let e1 = c - b;
    let e2 = a - c;
    let area2 = e0.perp_dot(c - a);
    if area2.abs() < 1e-4 {
        for p in [a, b, c] {
            let ix = p.x.floor() as i32;
            let iy = p.y.floor() as i32;
            if (0..64).contains(&ix) && (0..64).contains(&iy) {
                mask[iy as usize] |= 1u64 << (ix as usize);
            }
        }
        return;
    }
    let sign = if area2 > 0.0 { 1.0 } else { -1.0 };

    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        let mut row = mask[y];
        for x in min_x..=max_x {
            let p = Vec2::new(x as f32 + 0.5, py);
            let w0 = e0.perp_dot(p - a) * sign;
            let w1 = e1.perp_dot(p - b) * sign;
            let w2 = e2.perp_dot(p - c) * sign;
            if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                row |= 1u64 << x;
            }
        }
        mask[y] = row;
    }
}

/// Compute rotation-, translation-, and scale-invariant radial FFT magnitude descriptor from a 64x64 mask.
/// Interpolates empty angular bins, divides by DC (`|F_0|`), drops DC, and L2-normalizes harmonics 1..32.
pub fn radial_fourier_descriptor(
    mask: &[u64; 64],
    cx: f32,
    cy: f32,
    fft64: &Arc<dyn rustfft::Fft<f32>>,
) -> [f32; OUTLINE_FOURIER_BINS] {
    let mut radii = [0.0f32; 64];
    let mut has = [false; 64];
    for (y, &row) in mask.iter().enumerate() {
        let mut r = row;
        while r != 0 {
            let x = r.trailing_zeros() as usize;
            let dx = (x as f32 + 0.5) - cx;
            let dy = (y as f32 + 0.5) - cy;
            let dist = dx.hypot(dy);
            let ang = dy.atan2(dx);
            let bin = (((ang + std::f32::consts::PI) / std::f32::consts::TAU) * 64.0).floor()
                as usize
                & 63;
            if !has[bin] || dist > radii[bin] {
                radii[bin] = dist;
                has[bin] = true;
            }
            r &= r - 1;
        }
    }

    // Linearly interpolate any empty angular bins cyclically around the circle
    if has.iter().any(|&h| h) && has.iter().any(|&h| !h) {
        let orig = radii;
        for i in 0..64 {
            if has[i] {
                continue;
            }
            let mut d_prev = 1usize;
            while d_prev < 64 && !has[(i + 64 - d_prev) & 63] {
                d_prev += 1;
            }
            let mut d_next = 1usize;
            while d_next < 64 && !has[(i + d_next) & 63] {
                d_next += 1;
            }
            let r_prev = orig[(i + 64 - d_prev) & 63];
            let r_next = orig[(i + d_next) & 63];
            let t = (d_prev as f32) / ((d_prev + d_next) as f32);
            radii[i] = r_prev + t * (r_next - r_prev);
        }
    }

    let mut buf: Vec<Complex<f32>> = radii.iter().map(|&r| Complex::new(r, 0.0)).collect();
    fft64.process(&mut buf);

    let dc = buf[0].norm().max(1e-6);
    let mut desc = [0.0f32; OUTLINE_FOURIER_BINS];
    let mut norm2 = 0.0f32;
    // Harmonics 1..=32 (drop DC so non-circular shape features dominate!)
    for k in 0..OUTLINE_FOURIER_BINS {
        let m = buf[k + 1].norm() / dc;
        desc[k] = m;
        norm2 += m * m;
    }
    if norm2 > 1e-12 {
        let inv = norm2.sqrt().recip();
        for v in &mut desc {
            *v *= inv;
        }
    }
    desc
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A barrel-vaulted panel, `len` long (Z) and `width` wide (X), curved about its long axis.
    fn vault(width: f32, len: f32, skew: f32) -> Vec<(Triangle, Vec3, f32)> {
        let (nu, nv) = (24, 6);
        let p = |i: usize, j: usize| {
            let (u, v) = (i as f32 / nu as f32 * 2.0 - 1.0, j as f32 / nv as f32);
            Vec3::new(u * width / 2.0, 40.0 * u * u + skew * u, v * len)
        };
        let mut out = Vec::new();
        for i in 0..nu {
            for j in 0..nv {
                for [a, b, c] in [
                    [p(i, j), p(i + 1, j), p(i + 1, j + 1)],
                    [p(i, j), p(i + 1, j + 1), p(i, j + 1)],
                ] {
                    let n = (b - a).cross(c - a);
                    let t = Triangle {
                        v0: a,
                        v1: b,
                        v2: c,
                        color: 16,
                        is_stud: false,
                    };
                    out.push((t, n.normalize(), 0.5 * n.length()));
                }
            }
        }
        out
    }

    fn flags(width: f32, len: f32, skew: f32) -> u32 {
        let owned = vault(width, len, skew);
        let tris: Vec<(&Triangle, Vec3, f32)> = owned.iter().map(|(t, n, a)| (t, *n, *a)).collect();
        let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        let (mut cdf, mut acc) = (Vec::new(), 0.0);
        for (t, _, a) in &owned {
            for v in [t.v0, t.v1, t.v2] {
                lo = lo.min(v);
                hi = hi.max(v);
            }
            acc += a;
            cdf.push(acc);
        }
        let pts = sample_stratified(&tris, &cdf, acc, FINE_POINTS_PER_PART, 1);
        compute_symmetry_flags(&pts, &tris, 0.5 * (lo + hi), hi - lo)
    }

    #[test]
    fn test_symmetry_does_not_depend_on_part_size() {
        // Mirror-symmetric in X and Z, not in Y, whether it is 60 or 400 LDU long
        assert_eq!(flags(60.0, 60.0, 0.0), 0b101);
        assert_eq!(flags(240.0, 400.0, 0.0), 0b101);
        // Leaning to one side: only Z is left
        assert_eq!(flags(240.0, 400.0, 30.0), 0b100);
    }
}
