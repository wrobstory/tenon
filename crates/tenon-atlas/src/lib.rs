//! Zero-copy memory-mapped binary part atlas (`parts.atlas` v6).
//!
//! Compiles an LDraw library (+ optional Rebrickable color availability) once into a single
//! 64-byte-aligned binary file published atomically via temp-file rename (safe against live
//! `mmap` readers) with full per-record validation at open time:
//! - Compact 16-byte GPU-aligned coarse (64-pt) & fine (1024-pt) skin points (`pos: [f32;3]` + octahedral normal `u32`)
//! - Uniform per-sample area weights derived from `PartRecord.total_area` (exact integer-count scoring)
//! - Scale-aware normal+position 3-axis mirror-symmetry flags, bounding boxes, & axis normal-area weights
//! - Precomputed 3-view 64x64 bit-packed silhouette masks, centroids, & DC-normalized Fourier descriptors
//! - Precomputed clean-room LDraw primitive connectors & boxes cut from each part's solid volume (holes and hollows stay empty)

pub mod builder;
mod solid;

use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable, cast_slice};
use glam::{Mat3, Vec3};
use memmap2::Mmap;
use rustc_hash::FxHashMap;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

pub const ATLAS_MAGIC: [u8; 4] = *b"TNAT";
pub const ATLAS_VERSION: u32 = 6;
pub const COARSE_POINTS_PER_PART: usize = 64;
/// 256 is too few: on large parts the score is then off by up to 25%, and because the search keeps the
/// best of thousands, lucky samples rise to the top.
pub const FINE_POINTS_PER_PART: usize = 1024;
pub const OUTLINE_FOURIER_BINS: usize = 32;
pub const OUTLINE_VIEWS_PER_PART: usize = 3;

/// Header flag: Rebrickable color availability data was baked into this atlas.
pub const FLAG_HAS_COLORS: u32 = 1 << 0;
/// Header flag: little-endian encoding (current standard format).
pub const FLAG_LITTLE_ENDIAN: u32 = 1 << 1;

/// `PartRecord::sym_flags` bit: renamed part, subpart or very large part. Found by its name, left out of searches.
pub const PART_LOOKUP_ONLY: u32 = 1 << 4;

static NEXT_ATLAS_UID: AtomicU64 = AtomicU64::new(1);

/// 144-byte file header at offset 0.
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct AtlasHeader {
    pub magic: [u8; 4],
    pub version: u32,
    pub part_count: u32,
    pub flags: u32,
    pub parts_off: u64,
    pub parts_len: u64,
    pub strings_off: u64,
    pub strings_len: u64,
    pub coarse_off: u64,
    pub coarse_len: u64,
    pub fine_off: u64,
    pub fine_len: u64,
    pub outlines_off: u64,
    pub outlines_len: u64,
    pub conns_off: u64,
    pub conns_len: u64,
    pub boxes_off: u64,
    pub boxes_len: u64,
    pub color_ovf_off: u64,
    pub color_ovf_len: u64,
}

const _: () = assert!(std::mem::size_of::<AtlasHeader>() == 144);

/// Compact 16-byte GPU-aligned surface sample point (2x smaller than v1!).
/// `normal_oct` packs two signed 16-bit octahedral coordinates (`lo16 = x, hi16 = y`).
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct SkinPoint {
    pub pos: [f32; 3],
    pub normal_oct: u32,
}

const _: () = assert!(std::mem::size_of::<SkinPoint>() == 16);

/// Encode a unit 3D normal into 32 bits (two signed 16-bit octahedral coordinates, <1e-4 error).
#[inline]
pub fn encode_oct_normal(n: Vec3) -> u32 {
    let n = n.normalize_or_zero();
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    if l1 < 1e-8 {
        return 0;
    }
    let mut ox = n.x / l1;
    let mut oy = n.y / l1;
    if n.z < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let nx = (1.0 - oy.abs()) * sx;
        let ny = (1.0 - ox.abs()) * sy;
        ox = nx;
        oy = ny;
    }
    let qx = (ox.clamp(-1.0, 1.0) * 32767.0).round_ties_even() as i16;
    let qy = (oy.clamp(-1.0, 1.0) * 32767.0).round_ties_even() as i16;
    ((qx as u16) as u32) | (((qy as u16) as u32) << 16)
}

/// Decode a 32-bit octahedral normal back to a unit `Vec3`.
#[inline]
pub fn decode_oct_normal(packed: u32) -> Vec3 {
    let qx = (packed & 0xFFFF) as u16 as i16;
    let qy = (packed >> 16) as u16 as i16;
    let ox = (qx as f32) * (1.0 / 32767.0);
    let oy = (qy as f32) * (1.0 / 32767.0);
    let oz = 1.0 - ox.abs() - oy.abs();
    let (x, y) = if oz < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        ((1.0 - oy.abs()) * sx, (1.0 - ox.abs()) * sy)
    } else {
        (ox, oy)
    };
    Vec3::new(x, y, oz).normalize_or_zero()
}

impl SkinPoint {
    #[inline]
    pub fn normal(&self) -> Vec3 {
        decode_oct_normal(self.normal_oct)
    }
}

/// Per-part metadata record (144 bytes, 8-byte aligned, zero padding).
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct PartRecord {
    /// Bitmask for Rebrickable color IDs 0..255.
    pub color_bits: [u64; 4],
    pub bbox_min: [f32; 3],
    pub total_area: f32,
    pub bbox_max: [f32; 3],
    pub max_extent: f32,
    /// Total triangle area whose normal aligns with local +/-X, +/-Y, +/-Z (|n_k| > 0.5).
    pub axis_area: [f32; 3],
    /// Middle sorted bounding-box extent.
    pub mid_extent: f32,
    pub id_off: u32,
    pub id_len: u32,
    pub desc_off: u32,
    pub desc_len: u32,
    pub coarse_off: u32,
    pub coarse_len: u32,
    pub fine_off: u32,
    pub fine_len: u32,
    pub outline_idx: u32,
    pub conn_off: u32,
    pub conn_len: u32,
    pub box_off: u32,
    pub box_len: u32,
    pub color_ovf_off: u32,
    pub color_ovf_len: u32,
    /// Bits 0..2: mirror-symmetric across local X, Y, Z center planes (scale-aware + normal-checked).
    /// Bit 3: BFC-certified part. Bit 4: [`PART_LOOKUP_ONLY`].
    /// Bits 5..11 and 11..32: [`Reflection`] and 1 + index of the part that looks like this one in a
    /// mirror, often itself; 0 if there is none.
    pub sym_flags: u32,
}

const _: () = assert!(std::mem::size_of::<PartRecord>() == 144);

/// One of the 48 ways to map the axes onto each other (6 orders times 8 signs); half are reflections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reflection(pub u32);

impl Reflection {
    pub const COUNT: u32 = 48;

    pub fn matrix(self) -> Mat3 {
        const ORDERS: [[usize; 3]; 6] =
            [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
        let order = ORDERS[(self.0 / 8) as usize];
        Mat3::from_cols_array_2d(&std::array::from_fn(|col| {
            let mut v = [0.0; 3];
            v[order[col]] = if self.0 >> col & 1 == 1 { -1.0 } else { 1.0 };
            v
        }))
    }

    /// All 24 that turn a left part into a right one.
    pub fn all() -> impl Iterator<Item = Self> {
        (0..Self::COUNT).map(Self).filter(|s| s.matrix().determinant() < 0.0)
    }
}

impl PartRecord {
    #[inline]
    pub fn is_symmetric_axis(&self, axis: usize) -> bool {
        (self.sym_flags & (1u32 << axis)) != 0
    }

    #[inline]
    pub fn is_lookup_only(&self) -> bool {
        (self.sym_flags & PART_LOOKUP_ONLY) != 0
    }

    #[inline]
    pub fn sym_mask(&self) -> u8 {
        (self.sym_flags & 0b111) as u8
    }

    #[inline]
    pub fn coarse_point_area(&self) -> f32 {
        self.total_area / (self.coarse_len.max(1) as f32)
    }

    #[inline]
    pub fn fine_point_area(&self) -> f32 {
        self.total_area / (self.fine_len.max(1) as f32)
    }

    #[inline]
    pub fn bbox_center(&self) -> [f32; 3] {
        [
            0.5 * (self.bbox_min[0] + self.bbox_max[0]),
            0.5 * (self.bbox_min[1] + self.bbox_max[1]),
            0.5 * (self.bbox_min[2] + self.bbox_max[2]),
        ]
    }

    #[inline]
    pub fn bbox_half_extents(&self) -> [f32; 3] {
        [
            0.5 * (self.bbox_max[0] - self.bbox_min[0]),
            0.5 * (self.bbox_max[1] - self.bbox_min[1]),
            0.5 * (self.bbox_max[2] - self.bbox_min[2]),
        ]
    }

    #[inline]
    pub fn has_color(&self, color_id: u16, overflow: &[u16]) -> bool {
        if color_id < 256 {
            let word = (color_id as usize) >> 6;
            let bit = (color_id as usize) & 63;
            (self.color_bits[word] & (1u64 << bit)) != 0
        } else {
            let start = self.color_ovf_off as usize;
            let end = start + self.color_ovf_len as usize;
            overflow[start..end].binary_search(&color_id).is_ok()
        }
    }
}

/// One canonical orthographic silhouette view (top=XZ, side=ZY, end=XY), 664 bytes (8-byte aligned).
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct OutlineView {
    /// 64x64 binary mask packed into 64 rows of u64 (bit x = pixel x).
    pub mask: [u64; 64],
    /// Rotation-, translation-, and scale-invariant radial Fourier descriptor (DC-normalized, harmonics 1..32).
    pub fourier: [f32; OUTLINE_FOURIER_BINS],
    /// Silhouette area in LDU^2.
    pub area: f32,
    /// Half-extent in LDU mapped to the 64x64 box (step = 2 * half_extent / 64).
    pub half_extent: f32,
    /// Orientation-invariant PCA aspect ratio (sqrt(lambda_min / lambda_max) in 0..1).
    pub aspect: f32,
    /// Filled pixel fraction inside bounding box.
    pub solidity: f32,
    /// Precomputed mask centroid (pixel coordinates 0..64).
    pub centroid_x: f32,
    pub centroid_y: f32,
}

const _: () = assert!(std::mem::size_of::<OutlineView>() == 664);

/// Pre-baked clean-room connector record (44 bytes).
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct ConnectorRecord {
    pub pos: [f32; 3],
    pub kind: u32,
    pub axis: [f32; 3],
    /// Half the length of a pin, axle or hole around `pos`; 0 for studs and anti-studs.
    pub half_len: f32,
    /// One arm of the cross of an axle or axle hole, else zero.
    pub arm: [f32; 3],
}

const _: () = assert!(std::mem::size_of::<ConnectorRecord>() == 44);

/// Axis-aligned box inside a part's plastic, in part coordinates, rounded inwards (12 bytes).
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct SolidBox {
    min: [i16; 3],
    max: [i16; 3],
}

const _: () = assert!(std::mem::size_of::<SolidBox>() == 12);

impl SolidBox {
    /// Steps per LDU (0.0625 LDU resolution); reaches +-2047.9 LDU without `i16` overflow.
    const STEPS: f32 = 16.0;
    const MAX_Q: f32 = 32767.0;

    /// Construct a quantized `SolidBox` rounded inwards, returning `None` if non-finite,
    /// out of representable range, or empty/inverted after quantization.
    pub fn try_new(min: Vec3, max: Vec3) -> Option<Self> {
        if !(min.is_finite() && max.is_finite()) {
            return None;
        }
        let mut qmin = [0i16; 3];
        let mut qmax = [0i16; 3];
        for k in 0..3 {
            let lo = (min[k] * Self::STEPS).ceil();
            let hi = (max[k] * Self::STEPS).floor();
            if lo < -Self::MAX_Q || hi > Self::MAX_Q || lo >= hi {
                return None;
            }
            qmin[k] = lo as i16;
            qmax[k] = hi as i16;
        }
        Some(Self { min: qmin, max: qmax })
    }

    pub fn new(min: Vec3, max: Vec3) -> Self {
        let mut qmin = [0i16; 3];
        let mut qmax = [0i16; 3];
        for k in 0..3 {
            let lo = (min[k] * Self::STEPS).ceil().clamp(-Self::MAX_Q, Self::MAX_Q) as i16;
            let hi = (max[k] * Self::STEPS).floor().clamp(-Self::MAX_Q, Self::MAX_Q) as i16;
            qmin[k] = lo.min(hi);
            qmax[k] = hi.max(lo);
        }
        Self { min: qmin, max: qmax }
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        self.min[0] <= self.max[0] && self.min[1] <= self.max[1] && self.min[2] <= self.max[2]
    }

    #[inline]
    pub fn min(&self) -> Vec3 {
        Vec3::from_array(self.min.map(f32::from)) / Self::STEPS
    }

    #[inline]
    pub fn max(&self) -> Vec3 {
        Vec3::from_array(self.max.map(f32::from)) / Self::STEPS
    }
}

/// Memory-mapped read-only view of a compiled `parts.atlas` file.
pub struct Atlas {
    uid: u64,
    mmap: Mmap,
    header: AtlasHeader,
    id_index: FxHashMap<String, usize>,
}

impl Atlas {
    /// Open, memory-map, and fully validate an atlas file (every section AND every `PartRecord`).
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).with_context(|| format!("opening atlas {}", path.display()))?;
        // Safety: atlas files are published atomically via temp-file rename so existing inodes stay immutable.
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < std::mem::size_of::<AtlasHeader>() {
            bail!("atlas file too small: {} bytes", mmap.len());
        }
        let header: AtlasHeader = *bytemuck::from_bytes(&mmap[..std::mem::size_of::<AtlasHeader>()]);
        if header.magic != ATLAS_MAGIC {
            bail!("invalid atlas magic: {:?}", header.magic);
        }
        if header.version != ATLAS_VERSION {
            bail!(
                "unsupported atlas version {} (expected {}) — rebuild with `tenon build-atlas`",
                header.version,
                ATLAS_VERSION
            );
        }
        if (header.part_count as u64) != header.parts_len {
            bail!(
                "corrupt atlas header: part_count {} != parts_len {}",
                header.part_count,
                header.parts_len
            );
        }

        validate_slice::<PartRecord>(&mmap, header.parts_off, header.parts_len)?;
        validate_slice::<u8>(&mmap, header.strings_off, header.strings_len)?;
        validate_slice::<SkinPoint>(&mmap, header.coarse_off, header.coarse_len)?;
        validate_slice::<SkinPoint>(&mmap, header.fine_off, header.fine_len)?;
        validate_slice::<OutlineView>(&mmap, header.outlines_off, header.outlines_len)?;
        validate_slice::<ConnectorRecord>(&mmap, header.conns_off, header.conns_len)?;
        validate_slice::<SolidBox>(&mmap, header.boxes_off, header.boxes_len)?;
        validate_slice::<u16>(&mmap, header.color_ovf_off, header.color_ovf_len)?;

        let mut atlas = Self {
            uid: NEXT_ATLAS_UID.fetch_add(1, Ordering::Relaxed),
            mmap,
            header,
            id_index: FxHashMap::default(),
        };

        // Full per-record validation (prevents panics on CPU AND unchecked OOB reads on Metal GPU!)
        let parts = atlas.parts();
        let strings_len = atlas.strings().len();
        let coarse_len = atlas.coarse_points().len();
        let fine_len = atlas.fine_points().len();
        let outlines_len = atlas.outline_views().len();
        let conns_len = atlas.connectors().len();
        let boxes_len = atlas.collision_boxes().len();
        let ovf_len = atlas.color_overflow().len();

        let mut id_index =
            FxHashMap::with_capacity_and_hasher(parts.len(), Default::default());

        for (i, p) in parts.iter().enumerate() {
            check_range("id", p.id_off, p.id_len, strings_len, i)?;
            check_range("desc", p.desc_off, p.desc_len, strings_len, i)?;
            check_range("coarse", p.coarse_off, p.coarse_len, coarse_len, i)?;
            check_range("fine", p.fine_off, p.fine_len, fine_len, i)?;
            check_range(
                "outline",
                p.outline_idx,
                OUTLINE_VIEWS_PER_PART as u32,
                outlines_len,
                i,
            )?;
            check_range("conn", p.conn_off, p.conn_len, conns_len, i)?;
            check_range("box", p.box_off, p.box_len, boxes_len, i)?;
            check_range("color_ovf", p.color_ovf_off, p.color_ovf_len, ovf_len, i)?;

            if !p.total_area.is_finite()
                || p.total_area <= 0.0
                || !p.max_extent.is_finite()
                || !p.mid_extent.is_finite()
                || !p.bbox_min.iter().all(|v| v.is_finite())
                || !p.bbox_max.iter().all(|v| v.is_finite())
            {
                bail!("corrupt atlas: non-finite metadata in part record {i}");
            }
            if p.coarse_len as usize != COARSE_POINTS_PER_PART
                || p.fine_len as usize != FINE_POINTS_PER_PART
            {
                bail!(
                    "corrupt atlas: part {i} has coarse_len={} fine_len={} (expected {}/{})",
                    p.coarse_len,
                    p.fine_len,
                    COARSE_POINTS_PER_PART,
                    FINE_POINTS_PER_PART
                );
            }
            if (p.sym_flags >> 11) as usize > parts.len()
                || (p.sym_flags >> 5 & 63) >= Reflection::COUNT
            {
                bail!("corrupt atlas: bad mirror image in part record {i}");
            }
            let id_bytes = &atlas.strings()[p.id_off as usize..(p.id_off + p.id_len) as usize];
            let id_str = std::str::from_utf8(id_bytes)
                .with_context(|| format!("non-UTF8 part id in record {i}"))?;
            let desc_bytes =
                &atlas.strings()[p.desc_off as usize..(p.desc_off + p.desc_len) as usize];
            if std::str::from_utf8(desc_bytes).is_err() {
                bail!("non-UTF8 part description in record {i}");
            }
            id_index.insert(id_str.to_string(), i);
        }

        for (bi, b) in atlas.collision_boxes().iter().enumerate() {
            if !b.is_valid() {
                bail!("corrupt atlas: inverted solid box at index {bi}");
            }
        }

        atlas.id_index = id_index;
        Ok(atlas)
    }

    /// Unique process-wide identity for safe GPU buffer caching (never collides on reused mmap addresses).
    #[inline]
    pub fn uid(&self) -> u64 {
        self.uid
    }

    #[inline]
    pub fn header(&self) -> &AtlasHeader {
        &self.header
    }

    #[inline]
    pub fn has_colors(&self) -> bool {
        (self.header.flags & FLAG_HAS_COLORS) != 0
    }

    #[inline]
    pub fn parts(&self) -> &[PartRecord] {
        slice_at(&self.mmap, self.header.parts_off, self.header.parts_len)
    }

    #[inline]
    pub fn strings(&self) -> &[u8] {
        slice_at(&self.mmap, self.header.strings_off, self.header.strings_len)
    }

    #[inline]
    pub fn coarse_points(&self) -> &[SkinPoint] {
        slice_at(&self.mmap, self.header.coarse_off, self.header.coarse_len)
    }

    #[inline]
    pub fn fine_points(&self) -> &[SkinPoint] {
        slice_at(&self.mmap, self.header.fine_off, self.header.fine_len)
    }

    #[inline]
    pub fn outline_views(&self) -> &[OutlineView] {
        slice_at(
            &self.mmap,
            self.header.outlines_off,
            self.header.outlines_len,
        )
    }

    #[inline]
    pub fn connectors(&self) -> &[ConnectorRecord] {
        slice_at(&self.mmap, self.header.conns_off, self.header.conns_len)
    }

    #[inline]
    pub fn collision_boxes(&self) -> &[SolidBox] {
        slice_at(&self.mmap, self.header.boxes_off, self.header.boxes_len)
    }

    #[inline]
    pub fn color_overflow(&self) -> &[u16] {
        slice_at(
            &self.mmap,
            self.header.color_ovf_off,
            self.header.color_ovf_len,
        )
    }

    /// A printed or stickered part (`71711p01`, `3069bd02`) that is not in the atlas itself is found
    /// as the plain part, which has the same shape.
    pub fn part_index(&self, part_id: &str) -> Option<usize> {
        if let Some(&i) = self.id_index.get(part_id) {
            return Some(i);
        }
        let id = part_id.to_ascii_lowercase();
        self.id_index.get(&id).or_else(|| self.id_index.get(&plain_part_id(&id)?)).copied()
    }

    /// Can this part be checked for overlaps? Not if it is missing, a sheet without thickness (cloth, sails),
    /// or drawn with gaps in its surface.
    pub fn has_solid(&self, part_id: &str) -> bool {
        self.part_index(part_id).is_some_and(|i| !self.part_boxes(i).is_empty())
    }

    #[inline]
    pub fn part_id(&self, idx: usize) -> &str {
        let p = &self.parts()[idx];
        let s = &self.strings()[p.id_off as usize..(p.id_off + p.id_len) as usize];
        std::str::from_utf8(s).unwrap_or("")
    }

    #[inline]
    pub fn part_desc(&self, idx: usize) -> &str {
        let p = &self.parts()[idx];
        let s = &self.strings()[p.desc_off as usize..(p.desc_off + p.desc_len) as usize];
        std::str::from_utf8(s).unwrap_or("")
    }

    #[inline]
    pub fn part_coarse(&self, idx: usize) -> &[SkinPoint] {
        let p = &self.parts()[idx];
        &self.coarse_points()[p.coarse_off as usize..(p.coarse_off + p.coarse_len) as usize]
    }

    #[inline]
    pub fn part_fine(&self, idx: usize) -> &[SkinPoint] {
        let p = &self.parts()[idx];
        &self.fine_points()[p.fine_off as usize..(p.fine_off + p.fine_len) as usize]
    }

    #[inline]
    pub fn part_outlines(&self, idx: usize) -> &[OutlineView] {
        let p = &self.parts()[idx];
        let base = p.outline_idx as usize;
        &self.outline_views()[base..base + OUTLINE_VIEWS_PER_PART]
    }

    #[inline]
    pub fn part_connectors(&self, idx: usize) -> &[ConnectorRecord] {
        let p = &self.parts()[idx];
        &self.connectors()[p.conn_off as usize..(p.conn_off + p.conn_len) as usize]
    }

    #[inline]
    pub fn part_boxes(&self, idx: usize) -> &[SolidBox] {
        let p = &self.parts()[idx];
        &self.collision_boxes()[p.box_off as usize..(p.box_off + p.box_len) as usize]
    }

    /// The part that looks like part `idx` in a mirror, and the reflection from this part's axes to
    /// that part's. Both are taken around the centers of the bounding boxes.
    pub fn mirror_image(&self, idx: usize) -> Option<(usize, Mat3)> {
        let p = &self.parts()[idx];
        let other = (p.sym_flags >> 11).checked_sub(1)?;
        Some((other as usize, Reflection(p.sym_flags >> 5 & 63).matrix()))
    }

    /// Part and pose that look like part `idx` at `rot`, `pos` in a mirror at x = 0.
    pub fn mirrored(&self, idx: usize, rot: Mat3, pos: Vec3) -> Option<(usize, Mat3, Vec3)> {
        let (other, s) = self.mirror_image(idx)?;
        let x = Mat3::from_diagonal(Vec3::new(-1.0, 1.0, 1.0));
        let center = |i: usize| Vec3::from_array(self.parts()[i].bbox_center());
        let r = x * rot * s.transpose();
        Some((other, r, x * (rot * center(idx) + pos) - r * center(other)))
    }

    #[inline]
    pub fn part_matches_colors(&self, idx: usize, colors: &[u16]) -> bool {
        if colors.is_empty() || !self.has_colors() {
            return true;
        }
        let p = &self.parts()[idx];
        let ovf = self.color_overflow();
        colors.iter().any(|&c| p.has_color(c, ovf))
    }
}

fn check_range(field: &str, off: u32, len: u32, limit: usize, idx: usize) -> Result<()> {
    let end = (off as usize)
        .checked_add(len as usize)
        .with_context(|| format!("corrupt atlas: {field} range overflow in part {idx}"))?;
    if end > limit {
        bail!("corrupt atlas: {field} range {off}+{len} > {limit} in part {idx}");
    }
    Ok(())
}

fn validate_slice<T: Pod>(buf: &[u8], off: u64, count: u64) -> Result<()> {
    let off = usize::try_from(off).context("section offset overflow")?;
    let count = usize::try_from(count).context("section count overflow")?;
    let byte_len = count
        .checked_mul(std::mem::size_of::<T>())
        .context("section byte length overflow")?;
    if off % std::mem::align_of::<T>() != 0 {
        bail!(
            "unaligned section offset {off} for align {}",
            std::mem::align_of::<T>()
        );
    }
    if off.checked_add(byte_len).is_none_or(|end| end > buf.len()) {
        bail!(
            "section out of bounds: off={off}, len={byte_len}, file={}",
            buf.len()
        );
    }
    Ok(())
}

#[inline]
fn slice_at<T: Pod>(buf: &[u8], off: u64, count: u64) -> &[T] {
    let off = off as usize;
    let byte_len = (count as usize) * std::mem::size_of::<T>();
    if byte_len == 0 {
        return &[];
    }
    cast_slice(&buf[off..off + byte_len])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_oct_normal_roundtrip() {
        for v in [
            Vec3::X,
            -Vec3::X,
            Vec3::Y,
            -Vec3::Y,
            Vec3::Z,
            -Vec3::Z,
            Vec3::new(0.655, -0.294, -0.696).normalize(),
            Vec3::new(-0.3, 0.8, 0.5).normalize(),
        ] {
            let dec = decode_oct_normal(encode_oct_normal(v));
            assert!((dec - v).length() < 3e-4, "v={v:?} dec={dec:?}");
        }
    }
}

/// `71711p01` and `71711d01` -> `71711`, `3069bp02` -> `3069b`, `79717p03-f1` -> `79717-f1`.
fn plain_part_id(id: &str) -> Option<String> {
    let digits = id.bytes().take_while(u8::is_ascii_digit).count();
    let cut = digits + id[digits..].find(['p', 'd']).filter(|&i| i <= 1)?;
    let end = id.find('-').unwrap_or(id.len());
    (digits > 0 && end > cut + 1).then(|| format!("{}{}", &id[..cut], &id[end..]))
}
