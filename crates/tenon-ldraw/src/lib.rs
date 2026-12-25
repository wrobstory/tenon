//! Fast parallel LDraw (.dat / .ldr / .mpd) parser, clean-room connector extractor,
//! and Rebrickable color availability loader.
//!
//! Uses only open LDraw geometry files and Rebrickable CSVs (never proprietary Studio files).

use anyhow::{Context, Result, bail};
use flate2::read::GzDecoder;
use glam::{Mat3, Vec3, Vec3Swizzles};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

/// A single triangle in LDraw coordinates (LDU: 20 = 1 stud, -Y is up).
#[derive(Debug, Clone, Copy)]
pub struct Triangle {
    pub v0: Vec3,
    pub v1: Vec3,
    pub v2: Vec3,
    pub color: i32,
    /// True if this triangle came from a stud primitive (`stud*.dat`), excluded from solid collision boxes.
    pub is_stud: bool,
}

/// Clean-room LEGO connector kinds extracted directly from canonical LDraw primitives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum ConnectorKind {
    Stud = 0,
    AntiStud = 1,
    PinHole = 2,
    AxleHole = 3,
    Axle = 4,
    Pin = 5,
    Bar = 6,
    /// Holds a bar: a clip, or a hole of the same size. Not listed for hollow studs and pins.
    BarHole = 7,
    /// Tow ball (radius 8 LDU).
    Ball = 8,
    /// Tow ball socket (radius 8 LDU). `axis` = jaw slot axis; `arm` = outward socket mouth opening.
    BallSocket = 9,
    /// Turning point of a click hinge (`clh*`) or finger hinge (`h1`/`h2`), with the hinge axis.
    Hinge = 10,
    /// Large Technic / Constraction ball joint (12.8 LDU or 22.9 LDU); radius stored in `arm.length()`.
    BallLarge = 11,
    /// Matching socket for `BallLarge`; radius stored in `arm.length()`.
    BallLargeSocket = 12,
    /// Meshing gear pitch circle; `half_len` = face half-width, `arm.length()` = pitch radius in LDU.
    Gear = 13,
    /// Technic chain link rear pin (`3711`); mates with `ChainSocket` and engages `Gear` sprockets.
    ChainPin = 14,
    /// Technic chain link front open clip (`3711`); mates with `ChainPin`.
    ChainSocket = 15,
    /// Wheel rim outer bead seat; `half_len` = rim half-width, `arm.length()` = rim outer radius.
    WheelRim = 16,
    /// Tyre inner bead bore; `half_len` = tyre half-width, `arm.length()` = inner bead radius.
    Tyre = 17,
}

impl ConnectorKind {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Stud),
            1 => Some(Self::AntiStud),
            2 => Some(Self::PinHole),
            3 => Some(Self::AxleHole),
            4 => Some(Self::Axle),
            5 => Some(Self::Pin),
            6 => Some(Self::Bar),
            7 => Some(Self::BarHole),
            8 => Some(Self::Ball),
            9 => Some(Self::BallSocket),
            10 => Some(Self::Hinge),
            11 => Some(Self::BallLarge),
            12 => Some(Self::BallLargeSocket),
            13 => Some(Self::Gear),
            14 => Some(Self::ChainPin),
            15 => Some(Self::ChainSocket),
            16 => Some(Self::WheelRim),
            17 => Some(Self::Tyre),
            _ => None,
        }
    }
}

/// A connector extracted from LDraw primitive references inside a part.
///
/// Pins, axles, bars, their holes and ball sockets are segments: `pos` is the middle, `half_len` half
/// the length. Studs and anti-studs are points (`half_len` 0) at the clutch plane, balls and hinges
/// points at their center.
#[derive(Debug, Clone, Copy)]
pub struct Connector {
    pub pos: Vec3,
    pub axis: Vec3,
    pub kind: ConnectorKind,
    pub half_len: f32,
    /// Axles and axle holes: where one arm of the cross points. Zero for all others.
    pub arm: Vec3,
}

/// Resolved geometry and connectors for a single LDraw part.
#[derive(Debug, Clone)]
pub struct PartGeometry {
    pub part_id: String,
    pub description: String,
    pub triangles: Vec<Triangle>,
    pub connectors: Vec<Connector>,
    pub bfc_certified: bool,
}

/// A placed part inside an `.ldr` or `.mpd` model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlacedPart {
    pub part_id: String,
    #[serde(default)]
    pub color: i32,
    /// Row-major 3x3 rotation matrix.
    pub rot: [[f32; 3]; 3],
    pub pos: [f32; 3],
}

/// Pre-tokenized LDraw block cached in memory so primitives like `stud.dat` are parsed once.
#[derive(Debug, Clone)]
enum ParsedCmd {
    BfcCcw(bool),
    BfcInvertNext,
    Subfile {
        color: i32,
        pos: Vec3,
        rot: Mat3,
        name: String,
    },
    Tri {
        color: i32,
        v0: Vec3,
        v1: Vec3,
        v2: Vec3,
    },
    Quad {
        color: i32,
        v0: Vec3,
        v1: Vec3,
        v2: Vec3,
        v3: Vec3,
    },
}

#[derive(Debug, Clone)]
struct ParsedBlock {
    raw_title: String,
    bfc_certified: bool,
    /// Says that it is a part or primitive (`0 !LDRAW_ORG Unofficial_Part ...`), or has polygons.
    is_part: bool,
    cmds: Vec<ParsedCmd>,
}

#[derive(Debug, Clone)]
struct ParsedFile {
    /// Root block name (for single-block `.dat`, `"__root__"`; for MPD-in-`.dat`, first `0 FILE` name).
    root: String,
    blocks: FxHashMap<String, ParsedBlock>,
}

/// Indexed LDraw library supporting one or more search roots (e.g. official + unofficial).
pub struct LDrawLibrary {
    /// Lowercased normalized relative key (e.g. "3001.dat", "s/64680s01.dat", "stud.dat") -> full path.
    files: FxHashMap<String, PathBuf>,
    /// Canonical top-level part IDs discovered under `parts/*.dat`.
    part_ids: Vec<String>,
    /// Optional color RGB table parsed from `LDConfig.ldr`.
    pub colors_rgb: FxHashMap<i32, [u8; 3]>,
    /// Parsed file cache (massive speedup during atlas builds when `stud.dat` etc. are referenced thousands of times).
    parse_cache: RwLock<FxHashMap<PathBuf, Arc<ParsedFile>>>,
}

fn normalize_ref(s: &str) -> String {
    s.trim().replace('\\', "/").to_ascii_lowercase()
}

impl LDrawLibrary {
    /// Index one or more LDraw root directories. Earlier roots win on name collision.
    /// Fails if none of the provided roots exist.
    pub fn open<P: AsRef<Path>>(roots: &[P]) -> Result<Self> {
        let mut files: FxHashMap<String, PathBuf> = FxHashMap::default();
        let mut top_parts: FxHashSet<String> = FxHashSet::default();
        let mut colors_rgb: FxHashMap<i32, [u8; 3]> = FxHashMap::default();
        let mut existing_roots = 0usize;

        for root in roots {
            let root = root.as_ref();
            if !root.exists() {
                continue;
            }
            existing_roots += 1;

            for cand in [root.join("LDConfig.ldr"), root.join("ldraw/LDConfig.ldr")] {
                if cand.is_file() && colors_rgb.is_empty() {
                    let _ = parse_ldconfig(&cand, &mut colors_rgb);
                }
            }

            let bases = if root.join("parts").is_dir() {
                vec![root.to_path_buf()]
            } else if root.join("ldraw/parts").is_dir() {
                vec![root.join("ldraw")]
            } else {
                vec![root.to_path_buf()]
            };

            for base in bases {
                let parts_dir = base.join("parts");
                if parts_dir.is_dir() {
                    index_dir(&parts_dir, "", true, &mut files, &mut top_parts)?;
                    let sub_s = parts_dir.join("s");
                    if sub_s.is_dir() {
                        index_dir(&sub_s, "s/", false, &mut files, &mut top_parts)?;
                    }
                }
                let p_dir = base.join("p");
                if p_dir.is_dir() {
                    index_dir(&p_dir, "", false, &mut files, &mut top_parts)?;
                    for sub in ["48", "8"] {
                        let sub_dir = p_dir.join(sub);
                        if sub_dir.is_dir() {
                            let prefix = format!("{sub}/");
                            index_dir(&sub_dir, &prefix, false, &mut files, &mut top_parts)?;
                        }
                    }
                }
            }
        }

        if existing_roots == 0 {
            bail!("none of the provided LDraw root directories exist");
        }

        let mut part_ids: Vec<String> = top_parts.into_iter().collect();
        part_ids.sort();

        Ok(Self {
            files,
            part_ids,
            colors_rgb,
            parse_cache: RwLock::new(FxHashMap::default()),
        })
    }

    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    pub fn part_ids(&self) -> &[String] {
        &self.part_ids
    }

    pub fn resolve(&self, name: &str) -> Option<&PathBuf> {
        let key = normalize_ref(name);
        if let Some(p) = self.files.get(&key) {
            return Some(p);
        }
        if !key.ends_with(".dat") {
            let with_ext = format!("{key}.dat");
            if let Some(p) = self.files.get(&with_ext) {
                return Some(p);
            }
        }
        None
    }

    fn load_parsed(&self, path: &Path) -> Option<Arc<ParsedFile>> {
        if let Ok(guard) = self.parse_cache.read() {
            if let Some(pf) = guard.get(path) {
                return Some(Arc::clone(pf));
            }
        }
        let bytes = fs::read(path).ok()?;
        let text = String::from_utf8_lossy(&bytes);
        let parsed = Arc::new(parse_ldraw_text(&text));
        if let Ok(mut guard) = self.parse_cache.write() {
            guard.insert(path.to_path_buf(), Arc::clone(&parsed));
        }
        Some(parsed)
    }

    /// Return the RAW title line of a part (preserving `~Moved to`, `~`, `=`, `_` prefixes so
    /// atlas builders can filter stubs and subparts accurately without duplicating moved parts!).
    pub fn raw_title(&self, part_id: &str) -> Option<String> {
        let key = if part_id.ends_with(".dat") {
            part_id.to_string()
        } else {
            format!("{part_id}.dat")
        };
        let path = self.resolve(&key)?;
        let f = File::open(path).ok()?;
        let reader = BufReader::new(f);
        let mut saw_file_header = false;
        for line in reader.lines().take(6).flatten() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with("0 FILE ") || trimmed.starts_with("0 file ") {
                saw_file_header = true;
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("0 ") {
                let d = rest.trim();
                // Skip pure metadata lines inside MPD-wrapped parts
                if d.starts_with("Name:") || d.starts_with("Author:") || d.starts_with('!') {
                    continue;
                }
                return Some(d.to_string());
            } else if !saw_file_header {
                return Some(trimmed.to_string());
            } else {
                break;
            }
        }
        None
    }

    /// Display description (resolving `~Moved to` redirects).
    pub fn description(&self, part_id: &str) -> Option<String> {
        self.description_depth(part_id, 0)
    }

    fn description_depth(&self, part_id: &str, depth: usize) -> Option<String> {
        if depth > 4 {
            return None;
        }
        let raw = self.raw_title(part_id)?;
        if let Some(rest) = raw.strip_prefix("~Moved to ") {
            if let Some(target) = rest.split_whitespace().next() {
                if let Some(moved) = self.description_depth(&target.to_ascii_lowercase(), depth + 1)
                {
                    return Some(moved);
                }
            }
        }
        Some(raw)
    }

    /// Recursively parse a part's triangles and clean-room LDraw primitive connectors.
    pub fn load_part(&self, part_id: &str) -> Option<PartGeometry> {
        let key = format!("{}.dat", part_id.to_ascii_lowercase());
        let path = self.resolve(&key)?;
        let parsed = self.load_parsed(path)?;
        let root_block = parsed.blocks.get(&parsed.root)?;
        let description = if !root_block.raw_title.is_empty() {
            root_block.raw_title.clone()
        } else {
            self.description(part_id).unwrap_or_default()
        };

        let mut triangles = Vec::with_capacity(256);
        let mut connectors = Vec::new();
        let mut tubes: Vec<(Vec3, Vec3, bool)> = Vec::new(); // (pos, axis, is_1wide_post)
        let mut teeth: Vec<Vec3> = Vec::new();
        let mut stack: Vec<String> = Vec::with_capacity(16);

        self.eval_block(
            &parsed,
            &parsed.root,
            Mat3::IDENTITY,
            Vec3::ZERO,
            16,
            false,
            false,
            &mut stack,
            &mut triangles,
            &mut connectors,
            &mut tubes,
            &mut teeth,
        );

        // Derive physical stud-grid AntiStud receptors from underside tubes & 1x1 hollows!
        infer_antistud_receptors(&triangles, &tubes, &mut connectors);
        // Derive clean-room gear pitch circles, giant Unimog ball, and tyre/rim coaxial seats
        infer_gears_and_wheels(&description, &triangles, &teeth, &mut connectors);
        dedup_connectors(&mut connectors);

        Some(PartGeometry {
            part_id: part_id.to_string(),
            description,
            triangles,
            connectors,
            bfc_certified: root_block.bfc_certified,
        })
    }

    /// Load many parts in parallel using Rayon.
    pub fn load_parts_parallel(&self, ids: &[String]) -> Vec<PartGeometry> {
        ids.par_iter().filter_map(|id| self.load_part(id)).collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_block(
        &self,
        current_file: &ParsedFile,
        block_name: &str,
        parent_rot: Mat3,
        parent_pos: Vec3,
        parent_color: i32,
        parent_invert: bool,
        in_stud: bool,
        stack: &mut Vec<String>,
        out_tris: &mut Vec<Triangle>,
        out_conns: &mut Vec<Connector>,
        out_tubes: &mut Vec<(Vec3, Vec3, bool)>,
        out_teeth: &mut Vec<Vec3>,
    ) {
        if stack.len() >= 18 {
            return;
        }
        let Some(block) = current_file.blocks.get(block_name) else {
            return;
        };

        let mut bfc_ccw = true;
        let mut invert_next = false;

        for cmd in &block.cmds {
            match cmd {
                ParsedCmd::BfcCcw(ccw) => {
                    bfc_ccw = *ccw;
                    invert_next = false;
                }
                ParsedCmd::BfcInvertNext => {
                    invert_next = true;
                }
                ParsedCmd::Subfile {
                    color,
                    pos,
                    rot,
                    name,
                } => {
                    let col = if *color == 16 { parent_color } else { *color };
                    let world_rot = parent_rot * *rot;
                    let world_pos = parent_rot * *pos + parent_pos;
                    let base = name.rsplit('/').next().unwrap_or(name);

                    let child_in_stud = in_stud || is_stud_primitive(base);

                    let det_neg = rot.determinant() < 0.0;
                    let child_invert = parent_invert ^ invert_next ^ det_neg;
                    invert_next = false;

                    // Clean-room connector & tube observation. A surface turned inside out is a
                    // hole, not a shaft; mirroring alone does not turn it.
                    let inward = child_invert ^ (world_rot.determinant() < 0.0);
                    if !in_stud {
                        let parent = stack.last().map_or("", |n| n.rsplit('/').next().unwrap_or(n));
                        observe_primitive(
                            base,
                            parent,
                            world_rot,
                            world_pos,
                            inward,
                            out_conns,
                            out_tubes,
                            out_teeth,
                        );
                    }

                    // First check embedded blocks inside the current MPD-wrapped `.dat`, then library files.
                    if current_file.blocks.contains_key(name) {
                        if !stack.iter().any(|s| s == name) {
                            stack.push(name.clone());
                            self.eval_block(
                                current_file,
                                name,
                                world_rot,
                                world_pos,
                                col,
                                child_invert,
                                child_in_stud,
                                stack,
                                out_tris,
                                out_conns,
                                out_tubes,
                                out_teeth,
                            );
                            stack.pop();
                        }
                    } else if let Some(sub_path) = self.resolve(name) {
                        if !stack.iter().any(|s| s == name) {
                            if let Some(sub_pf) = self.load_parsed(sub_path) {
                                stack.push(name.clone());
                                self.eval_block(
                                    &sub_pf,
                                    &sub_pf.root,
                                    world_rot,
                                    world_pos,
                                    col,
                                    child_invert,
                                    child_in_stud,
                                    stack,
                                    out_tris,
                                    out_conns,
                                    out_tubes,
                                    out_teeth,
                                );
                                stack.pop();
                            }
                        }
                    }
                }
                ParsedCmd::Tri { color, v0, v1, v2 } => {
                    let col = if *color == 16 { parent_color } else { *color };
                    let wa = parent_rot * *v0 + parent_pos;
                    let wb = parent_rot * *v1 + parent_pos;
                    let wc = parent_rot * *v2 + parent_pos;
                    let flip = parent_invert ^ (!bfc_ccw);
                    if flip {
                        out_tris.push(Triangle {
                            v0: wa,
                            v1: wc,
                            v2: wb,
                            color: col,
                            is_stud: in_stud,
                        });
                    } else {
                        out_tris.push(Triangle {
                            v0: wa,
                            v1: wb,
                            v2: wc,
                            color: col,
                            is_stud: in_stud,
                        });
                    }
                    invert_next = false;
                }
                ParsedCmd::Quad {
                    color,
                    v0,
                    v1,
                    v2,
                    v3,
                } => {
                    let col = if *color == 16 { parent_color } else { *color };
                    let wa = parent_rot * *v0 + parent_pos;
                    let wb = parent_rot * *v1 + parent_pos;
                    let wc = parent_rot * *v2 + parent_pos;
                    let wd = parent_rot * *v3 + parent_pos;
                    let flip = parent_invert ^ (!bfc_ccw);
                    if flip {
                        out_tris.push(Triangle {
                            v0: wa,
                            v1: wc,
                            v2: wb,
                            color: col,
                            is_stud: in_stud,
                        });
                        out_tris.push(Triangle {
                            v0: wa,
                            v1: wd,
                            v2: wc,
                            color: col,
                            is_stud: in_stud,
                        });
                    } else {
                        out_tris.push(Triangle {
                            v0: wa,
                            v1: wb,
                            v2: wc,
                            color: col,
                            is_stud: in_stud,
                        });
                        out_tris.push(Triangle {
                            v0: wa,
                            v1: wc,
                            v2: wd,
                            color: col,
                            is_stud: in_stud,
                        });
                    }
                    invert_next = false;
                }
            }
        }
    }
}

/// Parse an MPD `0 FILE <name>` directive (case-insensitive, tabs/multiple spaces allowed, UTF-8 safe).
fn parse_mpd_file_directive(line: &str) -> Option<&str> {
    let rest = line.strip_prefix('0')?.trim_start();
    let bytes = rest.as_bytes();
    if bytes.len() >= 5 && bytes[..4].eq_ignore_ascii_case(b"FILE") && bytes[4].is_ascii_whitespace() {
        Some(rest[4..].trim())
    } else {
        None
    }
}

/// Block-aware LDraw/MPD parser honoring preamble discard before `0 FILE` and `0 NOFILE`.
fn parse_ldraw_text(text: &str) -> ParsedFile {
    // Detect whether this file uses MPD `0 FILE` blocks.
    let has_mpd = text
        .lines()
        .any(|l| parse_mpd_file_directive(l.trim()).is_some());

    let mut blocks: FxHashMap<String, ParsedBlock> = FxHashMap::default();
    let mut root: Option<String> = None;
    let mut active: Option<String> = if has_mpd {
        None // Discard MPD preamble before first `0 FILE` per spec
    } else {
        let r = "__root__".to_string();
        root = Some(r.clone());
        blocks.insert(
            r.clone(),
            ParsedBlock {
                raw_title: String::new(),
                bfc_certified: false,
                is_part: false,
                cmds: Vec::new(),
            },
        );
        Some(r)
    };

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if has_mpd {
            if let Some(rest) = parse_mpd_file_directive(line) {
                let name = normalize_ref(rest);
                if root.is_none() {
                    root = Some(name.clone());
                }
                blocks.entry(name.clone()).or_insert_with(|| ParsedBlock {
                    raw_title: String::new(),
                    bfc_certified: false,
                    is_part: false,
                    cmds: Vec::new(),
                });
                active = Some(name);
                continue;
            }
            if line.eq_ignore_ascii_case("0 NOFILE") {
                active = None;
                continue;
            }
        }

        let Some(ref cur_name) = active else {
            continue;
        };
        let block = blocks.get_mut(cur_name).unwrap();

        let mut toks = line.split_whitespace();
        let Some(code) = toks.next() else { continue };

        match code {
            "0" => {
                if block.raw_title.is_empty() {
                    let rest = line.strip_prefix("0 ").unwrap_or("").trim();
                    if !rest.is_empty()
                        && !rest.starts_with("Name:")
                        && !rest.starts_with("Author:")
                        && !rest.starts_with('!')
                        && !rest.starts_with("BFC")
                    {
                        block.raw_title = rest.to_string();
                    }
                }
                if let Some(tok1) = toks.next() {
                    if tok1 == "!LDRAW_ORG" {
                        let kind = toks.next().unwrap_or("").to_ascii_lowercase();
                        block.is_part |= kind.ends_with("part") || kind.ends_with("primitive");
                    } else if tok1.eq_ignore_ascii_case("BFC") {
                        for t in toks {
                            if t.eq_ignore_ascii_case("CERTIFY") {
                                block.bfc_certified = true;
                            } else if t.eq_ignore_ascii_case("NOCERTIFY") {
                                block.bfc_certified = false;
                            } else if t.eq_ignore_ascii_case("CW") {
                                block.cmds.push(ParsedCmd::BfcCcw(false));
                            } else if t.eq_ignore_ascii_case("CCW") {
                                block.cmds.push(ParsedCmd::BfcCcw(true));
                            } else if t.eq_ignore_ascii_case("INVERTNEXT") {
                                block.cmds.push(ParsedCmd::BfcInvertNext);
                            }
                        }
                    }
                }
            }
            "1" => {
                let vals: Vec<&str> = toks.collect();
                if vals.len() < 14 {
                    continue;
                }
                let color = parse_color(vals[0]);
                let (Ok(tx), Ok(ty), Ok(tz)) = (
                    vals[1].parse::<f32>(),
                    vals[2].parse::<f32>(),
                    vals[3].parse::<f32>(),
                ) else {
                    continue;
                };
                let mut m = [0.0f32; 9];
                let mut ok = true;
                for (idx, s) in vals[4..13].iter().enumerate() {
                    match s.parse::<f32>() {
                        Ok(v) => m[idx] = v,
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    continue;
                }
                let rot = Mat3::from_cols(
                    Vec3::new(m[0], m[3], m[6]),
                    Vec3::new(m[1], m[4], m[7]),
                    Vec3::new(m[2], m[5], m[8]),
                );
                let name = normalize_ref(&vals[13..].join(" "));
                block.cmds.push(ParsedCmd::Subfile {
                    color,
                    pos: Vec3::new(tx, ty, tz),
                    rot,
                    name,
                });
            }
            "3" => {
                let vals: Vec<&str> = toks.collect();
                if vals.len() < 10 {
                    continue;
                }
                if let (Some(v0), Some(v1), Some(v2)) = (
                    parse_vec3(&vals[1..4]),
                    parse_vec3(&vals[4..7]),
                    parse_vec3(&vals[7..10]),
                ) {
                    block.is_part = true;
                    block.cmds.push(ParsedCmd::Tri {
                        color: parse_color(vals[0]),
                        v0,
                        v1,
                        v2,
                    });
                }
            }
            "4" => {
                let vals: Vec<&str> = toks.collect();
                if vals.len() < 13 {
                    continue;
                }
                if let (Some(v0), Some(v1), Some(v2), Some(v3)) = (
                    parse_vec3(&vals[1..4]),
                    parse_vec3(&vals[4..7]),
                    parse_vec3(&vals[7..10]),
                    parse_vec3(&vals[10..13]),
                ) {
                    block.is_part = true;
                    block.cmds.push(ParsedCmd::Quad {
                        color: parse_color(vals[0]),
                        v0,
                        v1,
                        v2,
                        v3,
                    });
                }
            }
            _ => {}
        }
    }

    ParsedFile {
        root: root.unwrap_or_else(|| "__root__".to_string()),
        blocks,
    }
}

fn is_stud_primitive(base: &str) -> bool {
    matches!(
        base,
        "stud.dat" | "stud2.dat" | "stud2a.dat" | "stud10.dat" | "stud15.dat" | "stud17a.dat"
    ) || (base.starts_with("studp") && base.ends_with(".dat"))
}

/// `connect.dat`, `connect2.dat`, ..., `confric.dat`, ...: whole pins, not their collars or slits.
fn is_pin_primitive(base: &str) -> bool {
    base.strip_suffix(".dat")
        .and_then(|b| b.strip_prefix("connect").or_else(|| b.strip_prefix("confric")))
        .is_some_and(|n| n.bytes().all(|c| c.is_ascii_digit()))
}

/// How much of the full circle a cylinder primitive covers: `5-16cylo.dat` -> 0.3125.
fn cylinder_share(base: &str) -> Option<f32> {
    let (n, m) = base.strip_suffix("cyli.dat").or(base.strip_suffix("cylo.dat"))?.split_once('-')?;
    Some(n.parse::<f32>().ok()? / m.parse::<f32>().ok()?)
}

/// Center of the hinge in the coordinates of a click hinge primitive; its axis is X.
fn click_hinge_center(base: &str) -> Option<Vec3> {
    let (y, z) = match base.strip_prefix("clh")?.strip_suffix(".dat")? {
        "1" | "3" | "6" | "6c" | "6d" | "6u" | "15" => (0.0, -10.0),
        "2" | "9" | "12" | "13" => (-7.0, 0.0),
        "2c" | "8" => (0.0, -7.0),
        "4" | "7" | "10" | "11" => (0.0, 4.0),
        "5" | "14" => (0.0, 10.0),
        _ => return None,
    };
    Some(Vec3::new(0.0, y, z))
}

/// Construct a vector orthogonal to unit `axis` with exact length `len` (preserves radius under rotation).
#[inline]
fn perp_with_len(axis: Vec3, len: f32) -> Vec3 {
    let a = axis.normalize_or_zero();
    if a.length_squared() < 0.5 {
        return Vec3::new(len, 0.0, 0.0);
    }
    let ref_v = if a.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    a.cross(ref_v).normalize_or_zero() * len
}

/// `parent` is the file that uses the primitive `base`.
#[allow(clippy::too_many_arguments)]
fn observe_primitive(
    base: &str,
    parent: &str,
    rot: Mat3,
    pos: Vec3,
    inward: bool,
    out_conns: &mut Vec<Connector>,
    out_tubes: &mut Vec<(Vec3, Vec3, bool)>,
    out_teeth: &mut Vec<Vec3>,
) {
    if is_stud_primitive(base) {
        let axis = (rot * -Vec3::Y).normalize_or_zero();
        if axis.length_squared() > 0.5 {
            out_conns.push(Connector {
                pos,
                axis,
                kind: ConnectorKind::Stud,
                half_len: 0.0,
                arm: Vec3::ZERO,
            });
        }
        return;
    }

    if base.starts_with("tooth") && base.ends_with(".dat") {
        out_teeth.push(pos);
        return;
    }

    if let Some(center) = click_hinge_center(base) {
        out_conns.push(Connector {
            pos: rot * center + pos,
            axis: rot.x_axis.normalize_or_zero(),
            kind: ConnectorKind::Hinge,
            half_len: 0.0,
            arm: Vec3::ZERO,
        });
        return;
    }

    // Brick & plate finger hinge primitives (`h1.dat` 2 fingers, `h2.dat` 3 fingers): pivot at (0, 10, 0), axis Z
    if matches!(base, "h1.dat" | "h2.dat") {
        let axis = rot.z_axis.normalize_or_zero();
        if axis.length_squared() > 0.5 {
            out_conns.push(Connector {
                pos: rot * Vec3::new(0.0, 10.0, 0.0) + pos,
                axis,
                kind: ConnectorKind::Hinge,
                half_len: 0.0,
                arm: Vec3::ZERO,
            });
        }
        return;
    }

    // Standard LDraw large ball joint subparts (12.8 LDU Constraction/Technic & 22.9 LDU Unimog)
    match base {
        "90617s01.dat" | "90617s02.dat" => {
            let axis = rot.y_axis.normalize_or_zero();
            out_conns.push(Connector {
                pos,
                axis: if axis.length_squared() > 0.5 { axis } else { Vec3::Y },
                kind: ConnectorKind::BallLarge,
                half_len: 0.0,
                arm: perp_with_len(axis, 12.8),
            });
            return;
        }
        "32174s01.dat" | "50898s01.dat" | "50898s02.dat" => {
            let axis = rot.y_axis.normalize_or_zero();
            out_conns.push(Connector {
                pos,
                axis: if axis.length_squared() > 0.5 { axis } else { Vec3::Y },
                kind: ConnectorKind::BallLargeSocket,
                half_len: 0.0,
                arm: perp_with_len(axis, 12.8),
            });
            return;
        }
        "92013s01.dat" => {
            let axis = rot.y_axis.normalize_or_zero();
            out_conns.push(Connector {
                pos: rot * Vec3::new(36.5, 10.0, 0.0) + pos,
                axis: if axis.length_squared() > 0.5 { axis } else { Vec3::Y },
                kind: ConnectorKind::BallLargeSocket,
                half_len: 0.0,
                arm: perp_with_len(axis, 12.8),
            });
            return;
        }
        "92911s01.dat" => {
            let axis = rot.z_axis.normalize_or_zero();
            out_conns.push(Connector {
                pos,
                axis: if axis.length_squared() > 0.5 { axis } else { Vec3::Z },
                kind: ConnectorKind::BallLargeSocket,
                half_len: 0.0,
                arm: perp_with_len(axis, 22.9),
            });
            return;
        }
        _ => {}
    }

    let near = |v: Vec3, r: f32| (v.length() - r).abs() < 0.15;
    let near_tol = |v: Vec3, r: f32, tol: f32| (v.length() - r).abs() <= tol;
    let has_radius = |r: f32| near(rot.x_axis, r) && near(rot.z_axis, r);
    if base == "8-8sphe.dat" && !inward && has_radius(8.0) && near(rot.y_axis, 8.0) {
        out_conns.push(Connector { pos, axis: Vec3::Y, kind: ConnectorKind::Ball, half_len: 0.0, arm: Vec3::ZERO });
        return;
    }
    if base.ends_with("sphe.dat")
        && near_tol(rot.x_axis, 12.8, 0.45)
        && near_tol(rot.y_axis, 12.8, 0.45)
        && near_tol(rot.z_axis, 12.8, 0.45)
    {
        let axis = rot.y_axis.normalize_or_zero();
        out_conns.push(Connector {
            pos,
            axis: if axis.length_squared() > 0.5 { axis } else { Vec3::Y },
            kind: if inward { ConnectorKind::BallLargeSocket } else { ConnectorKind::BallLarge },
            half_len: 0.0,
            arm: perp_with_len(axis, 12.8),
        });
        return;
    }

    // Connector between two points in the primitive's own coordinates
    let mut line = |kind: ConnectorKind, from: Vec3, to: Vec3| {
        let half = rot * (0.5 * (to - from));
        if half.length() > 0.5 {
            out_conns.push(Connector {
                pos: pos + rot * (0.5 * (from + to)),
                axis: half.normalize(),
                kind,
                half_len: half.length(),
                arm: match kind {
                    ConnectorKind::Axle | ConnectorKind::AxleHole => rot.x_axis.normalize_or_zero(),
                    ConnectorKind::BallSocket => (-rot.z_axis).normalize_or_zero(),
                    _ => Vec3::ZERO,
                },
            });
        }
    };
    let mut segment = |kind: ConnectorKind, y0: f32, y1: f32| line(kind, Vec3::Y * y0, Vec3::Y * y1);
    let len = rot.y_axis.length();

    match base {
        // Underside tubes sit BETWEEN stud grid sites; record for lattice anti-stud inference!
        _ if base.starts_with("stud3") || base.starts_with("stud4") => {
            let axis = (rot * Vec3::Y).normalize_or_zero();
            if axis.length_squared() > 0.5 {
                // 4 LDU high, and drawn from either end: the lower one is open
                let end = pos - rot.y_axis * 4.0;
                let open = if end.y > pos.y { end } else { pos };
                out_tubes.push((open, axis, base.starts_with("stud3")));
            }
        }
        "peghole.dat" => segment(ConnectorKind::PinHole, 0.0, 10.0),
        // Many holes and pins are drawn without `peghole` or `connect`, but always with this cylinder
        "4-4cyli.dat" | "4-4cylo.dat" if has_radius(6.0) && len >= 4.0 => {
            segment(if inward { ConnectorKind::PinHole } else { ConnectorKind::Pin }, 0.0, 1.0)
        }
        "joint8socket1.dat" | "joint8socket2.dat" => segment(ConnectorKind::BallSocket, -1.0, 1.0),
        // The two clips drawn with quarter cylinders, like many a rounded edge
        "clip8.dat" => line(ConnectorKind::BarHole, Vec3::new(0.0, -6.0, -4.0), Vec3::new(0.0, -6.0, 4.0)),
        "clip14.dat" => {
            line(ConnectorKind::BarHole, Vec3::new(0.0, -4.0, -10.0), Vec3::new(0.0, 4.0, -10.0))
        }
        // Drawn as a shaft: a hole when inverted
        "axle.dat" | "axlehol8.dat" => {
            segment(if inward { ConnectorKind::AxleHole } else { ConnectorKind::Axle }, 0.0, 1.0)
        }
        // Drawn as a hole
        "axlehole.dat" | "axlehol4.dat" | "axlehol5.dat" | "axl2hole.dat" | "axl2hol8.dat"
        | "axl3hole.dat" | "axl3hol8.dat" | "axl4hole.dat" | "axl5hol8.dat" => {
            segment(ConnectorKind::AxleHole, 0.0, 1.0)
        }
        "connect3.dat" | "connect4.dat" => segment(ConnectorKind::Pin, -10.0, 0.0),
        "confric3.dat" => segment(ConnectorKind::Pin, -40.0, 0.0),
        "connectcollar3.dat" | "connectcollar4.dat" => segment(ConnectorKind::Pin, 0.0, 10.0),
        _ if base.starts_with("connectcollar") => segment(ConnectorKind::Pin, 0.0, 7.0),
        "connectslit1.dat" => segment(ConnectorKind::Pin, -9.0, 9.0),
        _ if is_pin_primitive(base) => segment(ConnectorKind::Pin, -20.0, 0.0),
        // Bars, clips, brick hinge trunnions (`3937`/`3938`), chain link clips/pins (`3711`),
        // and round ball sockets without a dedicated primitive
        _ if !["stud", "connect", "confric"].iter().any(|p| parent.starts_with(p)) => {
            let share = cylinder_share(base).unwrap_or(0.0);
            if has_radius(4.0) && inward && share > 0.3 && len >= 3.0 {
                segment(ConnectorKind::BarHole, 0.0, 1.0);
            } else if has_radius(4.0) && !inward && share >= 0.75 && len >= 3.8 {
                segment(ConnectorKind::Bar, 0.0, 1.0);
            } else if has_radius(8.0) && inward && share > 0.3 && len >= 8.0 {
                segment(ConnectorKind::BallSocket, 0.0, 1.0);
            } else if near_tol(rot.x_axis, 12.8, 0.45)
                && near_tol(rot.z_axis, 12.8, 0.45)
                && inward
                && share > 0.3
                && len >= 6.0
            {
                let axis = rot.y_axis.normalize_or_zero();
                let mid = pos + rot.y_axis * 0.5;
                out_conns.push(Connector {
                    pos: mid,
                    axis: if axis.length_squared() > 0.5 { axis } else { Vec3::Y },
                    kind: ConnectorKind::BallLargeSocket,
                    half_len: 0.0,
                    arm: perp_with_len(axis, 12.8),
                });
            } else if near_tol(rot.x_axis, 1.5, 0.15)
                && near_tol(rot.z_axis, 1.5, 0.15)
                && len >= 2.0
            {
                if inward && share >= 0.5 {
                    segment(ConnectorKind::ChainSocket, 0.0, 1.0);
                } else if !inward && share >= 0.75 {
                    segment(ConnectorKind::ChainPin, 0.0, 1.0);
                }
            }
        }
        _ => {}
    }
}

/// Derive clean-room gear pitch circles (from `tooth*.dat` rings or LDraw `Gear N Tooth` hubs),
/// giant 2.25-stud ball joints (`92910`), and coaxial `WheelRim`/`Tyre` seats from LDraw geometry.
fn infer_gears_and_wheels(
    description: &str,
    tris: &[Triangle],
    teeth: &[Vec3],
    conns: &mut Vec<Connector>,
) {
    if tris.is_empty() {
        return;
    }

    // 1. Gear pitch circle from `tooth*.dat` primitives (deduplicated within 1.5 LDU so
    //    parts that assemble each tooth from two half-tooth primitives do not double-count!)
    let mut unique_teeth: Vec<Vec3> = Vec::with_capacity(teeth.len());
    for &t in teeth {
        if !unique_teeth.iter().any(|&u| u.distance_squared(t) < 2.25) {
            unique_teeth.push(t);
        }
    }
    let mut emitted_gear = false;
    if unique_teeth.len() >= 6 {
        let teeth = &unique_teeth;
        let n = teeth.len() as f32;
        let center = teeth.iter().copied().sum::<Vec3>() / n;
        let mut best_axis = Vec3::ZERO;
        let mut best_len2 = 0.0f32;
        let v0 = teeth[0] - center;
        for &p in &teeth[1..] {
            let cross = v0.cross(p - center);
            let l2 = cross.length_squared();
            if l2 > best_len2 {
                best_len2 = l2;
                best_axis = cross;
            }
        }
        if best_len2 > 1e-4 {
            let axis = best_axis.normalize();
            let max_plane_err = teeth
                .iter()
                .map(|&p| (p - center).dot(axis).abs())
                .fold(0.0f32, f32::max);
            let radii: Vec<f32> = teeth
                .iter()
                .map(|&p| {
                    let d = p - center;
                    (d - d.dot(axis) * axis).length()
                })
                .collect();
            let r_mean = radii.iter().sum::<f32>() / n;
            let r_spread = radii
                .iter()
                .map(|&r| (r - r_mean).abs())
                .fold(0.0f32, f32::max);
            if max_plane_err <= 6.0 && r_mean >= 4.0 && r_spread <= 3.0 {
                // Standard LEGO Technic gear module: pitch_radius = teeth * 1.25 LDU
                let r_mod = n * 1.25;
                let pitch_r = if (r_mod - r_mean).abs() <= 6.5 {
                    r_mod
                } else {
                    r_mean + 3.0
                };
                conns.push(Connector {
                    pos: center,
                    axis,
                    kind: ConnectorKind::Gear,
                    half_len: 5.0,
                    arm: perp_with_len(axis, pitch_r),
                });
                emitted_gear = true;
            }
        }
    }

    let desc_lc = description.to_ascii_lowercase();

    // 1b. Gears without `tooth*.dat` (e.g. reinforced/bevel gears like `94925`, `6589`)
    if !emitted_gear && desc_lc.contains("gear") && desc_lc.contains("tooth") {
        if let Some(n_teeth) = parse_tooth_count(&desc_lc) {
            let mut bmin = Vec3::splat(f32::INFINITY);
            let mut bmax = Vec3::splat(f32::NEG_INFINITY);
            for t in tris {
                bmin = bmin.min(t.v0).min(t.v1).min(t.v2);
                bmax = bmax.max(t.v0).max(t.v1).max(t.v2);
            }
            let bcenter = 0.5 * (bmin + bmax);
            // Pick the hub axle/pin hole closest to the part's geometric center
            if let Some(hub) = conns
                .iter()
                .filter(|c| matches!(c.kind, ConnectorKind::AxleHole | ConnectorKind::PinHole))
                .min_by(|a, b| {
                    a.pos
                        .distance_squared(bcenter)
                        .total_cmp(&b.pos.distance_squared(bcenter))
                })
                .copied()
            {
                let pitch_r = (n_teeth as f32) * 1.25;
                conns.push(Connector {
                    pos: hub.pos,
                    axis: hub.axis,
                    kind: ConnectorKind::Gear,
                    half_len: hub.half_len.clamp(3.0, 10.0),
                    arm: perp_with_len(hub.axis, pitch_r),
                });
            }
        }
    }

    // 2. Giant 2.25-stud Unimog ball (`92910`) drawn as raw triangles around origin
    if desc_lc.contains("ball joint")
        && desc_lc.contains("2.25")
        && !desc_lc.contains("socket")
        && !conns.iter().any(|c| c.kind == ConnectorKind::BallLarge)
    {
        conns.push(Connector {
            pos: Vec3::ZERO,
            axis: Vec3::Z,
            kind: ConnectorKind::BallLarge,
            half_len: 0.0,
            arm: perp_with_len(Vec3::Z, 22.9),
        });
    }

    // 3. Coaxial WheelRim and Tyre bead seats
    let is_tyre = desc_lc.starts_with("tyre")
        || desc_lc.starts_with("tire")
        || desc_lc.contains(" tyre ")
        || desc_lc.contains(" tire ");
    let is_wheel_rim = !is_tyre
        && (desc_lc.starts_with("wheel ") || desc_lc.contains("wheel rim"))
        && !desc_lc.contains("steering wheel")
        && !desc_lc.contains("wheel arch")
        && !desc_lc.contains("wheel holder")
        && !desc_lc.contains("wheel hub")
        && !desc_lc.contains("wheelbarrow");

    if is_tyre || is_wheel_rim {
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        for t in tris {
            bmin = bmin.min(t.v0).min(t.v1).min(t.v2);
            bmax = bmax.max(t.v0).max(t.v1).max(t.v2);
        }
        let ext = bmax - bmin;
        let center = 0.5 * (bmin + bmax);
        // Pick symmetry axis where the other two bounding-box extents are nearly equal
        let sym_axis = |k: usize| -> Option<(Vec3, f32, f32)> {
            let a = (k + 1) % 3;
            let b = (k + 2) % 3;
            let d = ext[a].max(ext[b]);
            if d < 16.0 || (ext[a] - ext[b]).abs() > 0.08 * d {
                return None;
            }
            let mut ax = Vec3::ZERO;
            ax[k] = 1.0;
            Some((ax, 0.5 * ext[k], 0.5 * d))
        };
        let hub_axis = conns
            .iter()
            .find(|c| matches!(c.kind, ConnectorKind::AxleHole | ConnectorKind::PinHole))
            .map(|c| c.axis);
        let chosen = (0..3)
            .filter_map(sym_axis)
            .max_by(|(ax1, _, r1), (ax2, _, r2)| {
                let b1 = hub_axis.is_some_and(|h| h.dot(*ax1).abs() > 0.95) as u8;
                let b2 = hub_axis.is_some_and(|h| h.dot(*ax2).abs() > 0.95) as u8;
                b1.cmp(&b2).then_with(|| r1.total_cmp(r2))
            });
        if let Some((axis, half_len, outer_r)) = chosen {
            if is_wheel_rim {
                conns.push(Connector {
                    pos: center,
                    axis,
                    kind: ConnectorKind::WheelRim,
                    half_len: half_len.max(2.0),
                    arm: perp_with_len(axis, outer_r),
                });
            } else {
                // Inner bead radius of the tyre: minimum radial distance of bore vertices
                let mut r_in = outer_r;
                for t in tris {
                    for v in [t.v0, t.v1, t.v2] {
                        let d = v - center;
                        let along = d.dot(axis).abs();
                        if along <= half_len + 0.5 {
                            let rad = (d - d.dot(axis) * axis).length();
                            if rad >= 4.0 && rad < r_in {
                                r_in = rad;
                            }
                        }
                    }
                }
                if r_in < outer_r - 1.5 {
                    conns.push(Connector {
                        pos: center,
                        axis,
                        kind: ConnectorKind::Tyre,
                        half_len: half_len.max(2.0),
                        arm: perp_with_len(axis, r_in),
                    });
                }
            }
        }
    }
}

fn parse_tooth_count(desc_lc: &str) -> Option<u32> {
    let idx = desc_lc.find("tooth")?;
    let before = desc_lc[..idx].trim_end();
    let tok = before.split_whitespace().last()?;
    let n: u32 = tok.parse().ok()?;
    (4..=160).contains(&n).then_some(n)
}

/// Is there a surface of the part (studs aside) above the point `p`?
fn covered_from_above(p: Vec3, tris: &[Triangle]) -> bool {
    // Off the middle, where the edges of a symmetric part meet
    let (x, z) = (p.x + 0.13, p.z + 0.07);
    tris.iter().filter(|t| !t.is_stud).any(|t| {
        let edge = |a: Vec3, b: Vec3| (b.x - a.x) * (z - a.z) - (b.z - a.z) * (x - a.x);
        let (e0, e1, e2) = (edge(t.v1, t.v2), edge(t.v2, t.v0), edge(t.v0, t.v1));
        let area = e0 + e1 + e2;
        let inside = (e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0) || (e0 <= 0.0 && e1 <= 0.0 && e2 <= 0.0);
        inside && area.abs() > 1e-3 && (e0 * t.v0.y + e1 * t.v1.y + e2 * t.v2.y) / area < p.y - 1.0
    })
}

/// Derive physical underside AntiStud receptors on the 20-LDU stud lattice from tube primitives
/// (`stud4`/`stud4a` -> 4 surrounding ±10 LDU corners; `stud3` -> 2 adjacent ±10 LDU sites along
/// the 1xN brick axis) at the open end of the tube, which need not be the lowest point of the part,
/// with outward axis `+Y` (antiparallel to a lower brick's `-Y` stud!).
fn infer_antistud_receptors(
    tris: &[Triangle],
    tubes: &[(Vec3, Vec3, bool)],
    conns: &mut Vec<Connector>,
) {
    if tris.is_empty() {
        return;
    }
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for t in tris {
        if !t.is_stud {
            bmin = bmin.min(t.v0).min(t.v1).min(t.v2);
            bmax = bmax.max(t.v0).max(t.v1).max(t.v2);
        }
    }
    if !bmax.y.is_finite() {
        return;
    }
    let bottom_y = bmax.y;
    let margin = 1.5f32;
    let first = conns.len();

    for &(tpos, taxis, is_post) in tubes {
        // Only infer standard vertical underside clutch sites (axis roughly +Y/-Y)
        if taxis.y.abs() < 0.95 {
            continue;
        }
        // Under a slope, a tube is drawn in pieces on top of each other
        if tubes.iter().any(|&(p, ..)| p.y > tpos.y && p.xz().distance_squared(tpos.xz()) < 1.0) {
            continue;
        }
        // Some tubes stop just short of the rim that rests on the plate below
        let y = if bottom_y - tpos.y < 1.1 { bottom_y } else { tpos.y };
        if !is_post {
            // 2-wide hollow tube: sits at the center of 4 stud grid cells at (+/-10, +/-10)
            for dx in [-10.0f32, 10.0] {
                for dz in [-10.0f32, 10.0] {
                    let p = Vec3::new(tpos.x + dx, y, tpos.z + dz);
                    if p.x >= bmin.x + margin
                        && p.x <= bmax.x - margin
                        && p.z >= bmin.z + margin
                        && p.z <= bmax.z - margin
                    {
                        conns.push(Connector {
                            pos: p,
                            axis: Vec3::Y,
                            kind: ConnectorKind::AntiStud,
                            half_len: 0.0,
                            arm: Vec3::ZERO,
                        });
                    }
                }
            }
        } else {
            // 1-wide solid post (`stud3`): sits between two adjacent studs along the longer horizontal
            // axis, or in one leg of a corner part along the other
            let ext_x = bmax.x - bmin.x;
            let ext_z = bmax.z - bmin.z;
            let along_x = [(-10.0f32, 0.0f32), (10.0, 0.0)];
            let along_z = [(0.0f32, -10.0f32), (0.0, 10.0)];
            let fits = |sites: &[(f32, f32); 2]| {
                sites.iter().all(|&(dx, dz)| {
                    let p = Vec3::new(tpos.x + dx, y, tpos.z + dz);
                    p.x > bmin.x + margin
                        && p.x < bmax.x - margin
                        && p.z > bmin.z + margin
                        && p.z < bmax.z - margin
                        && covered_from_above(p, tris)
                })
            };
            let (long, short) = if ext_x >= ext_z { (along_x, along_z) } else { (along_z, along_x) };
            let offsets = if !fits(&long) && fits(&short) { short } else { long };
            for (dx, dz) in offsets {
                let p = Vec3::new(tpos.x + dx, y, tpos.z + dz);
                if p.x >= bmin.x + margin
                    && p.x <= bmax.x - margin
                    && p.z >= bmin.z + margin
                    && p.z <= bmax.z - margin
                {
                    conns.push(Connector {
                        pos: p,
                        axis: Vec3::Y,
                        kind: ConnectorKind::AntiStud,
                        half_len: 0.0,
                        arm: Vec3::ZERO,
                    });
                }
            }
        }
    }

    // A corner part (2420, 27925) has a tube in the middle but no plastic over all four sites. Under an
    // open stud (35480) there is a hole all the way up.
    let studs: Vec<Vec3> = conns
        .iter()
        .filter(|c| c.kind == ConnectorKind::Stud && c.axis.y < -0.95)
        .map(|c| c.pos)
        .collect();
    let under_stud = |p: Vec3| studs.iter().any(|s| s.y < p.y && s.xz().distance_squared(p.xz()) < 1.0);
    let mut i = 0;
    conns.retain(|c| {
        i += 1;
        i <= first
            || c.kind != ConnectorKind::AntiStud
            || under_stud(c.pos)
            || covered_from_above(c.pos, tris)
    });

    // 1x1 bricks/plates have no tube between two sites: if footprint is ~20x20 and height >= 8 LDU
    // with a top stud at (sx, 0, sz), infer a single underside AntiStud at (sx, bottom_y, sz).
    if !conns.iter().any(|c| c.kind == ConnectorKind::AntiStud) {
        let ext_x = bmax.x - bmin.x;
        let ext_z = bmax.z - bmin.z;
        let ext_y = bmax.y - bmin.y;
        if (18.0..=22.0).contains(&ext_x) && (18.0..=22.0).contains(&ext_z) && ext_y >= 7.5 {
            let studs: Vec<Vec3> = conns
                .iter()
                .filter(|c| c.kind == ConnectorKind::Stud && c.axis.y < -0.95)
                .map(|c| c.pos)
                .collect();
            for s in studs {
                conns.push(Connector {
                    pos: Vec3::new(s.x, bottom_y, s.z),
                    axis: Vec3::Y,
                    kind: ConnectorKind::AntiStud,
                    half_len: 0.0,
                    arm: Vec3::ZERO,
                });
            }
        }
    }
}

/// Do the arms of two crosses on one axis line up? True without arms. Some axle holes (4158) are turned
/// by 45 degrees halfway.
fn same_cross(a: Vec3, b: Vec3) -> bool {
    let cos = a.dot(b).abs();
    !(0.1..=0.99).contains(&cos)
}

/// Drops repeated points and joins segments of one kind on the same line, over gaps of up to 4 LDU
/// (the collar of a pin), so a hole drawn as two ends and a bore, or a pin drawn as two halves, is
/// one connector.
fn dedup_connectors(conns: &mut Vec<Connector>) {
    let mut kept: Vec<Connector> = Vec::with_capacity(conns.len());
    for mut c in conns.drain(..) {
        if c.half_len == 0.0 {
            let same = |k: &Connector| {
                let d = k.axis.dot(c.axis);
                let signed = matches!(c.kind, ConnectorKind::Stud | ConnectorKind::AntiStud);
                let same_radius = match c.kind {
                    ConnectorKind::BallLarge | ConnectorKind::BallLargeSocket => {
                        (k.arm.length() - c.arm.length()).abs() < 1.0
                    }
                    _ => true,
                };
                k.kind == c.kind
                    && same_radius
                    && k.pos.distance_squared(c.pos) < 2.25
                    && if signed {
                        d > 0.96
                    } else if matches!(
                        c.kind,
                        ConnectorKind::Ball | ConnectorKind::BallLarge | ConnectorKind::BallLargeSocket
                    ) {
                        true
                    } else {
                        d.abs() > 0.96
                    }
            };
            if !kept.iter().any(same) {
                kept.push(c);
            }
            continue;
        }
        if matches!(c.kind, ConnectorKind::Gear | ConnectorKind::WheelRim | ConnectorKind::Tyre) {
            let same = |k: &Connector| {
                k.kind == c.kind
                    && k.pos.distance_squared(c.pos) < 4.0
                    && k.axis.dot(c.axis).abs() > 0.96
                    && (k.arm.length() - c.arm.length()).abs() < 2.0
            };
            if !kept.iter().any(same) {
                kept.push(c);
            }
            continue;
        }
        // Each join can bring the segment within reach of another one
        while let Some(i) = kept.iter().position(|k| {
            let d = k.pos - c.pos;
            let along = d.dot(c.axis);
            k.kind == c.kind
                && k.half_len > 0.0
                && k.axis.dot(c.axis).abs() > 0.999
                && same_cross(k.arm, c.arm)
                && (d - along * c.axis).length() < 0.5
                && along.abs() <= k.half_len + c.half_len + 4.1
        }) {
            let k = kept.swap_remove(i);
            let along = (k.pos - c.pos).dot(c.axis);
            let lo = (-c.half_len).min(along - k.half_len);
            let hi = c.half_len.max(along + k.half_len);
            c.pos += c.axis * (0.5 * (lo + hi));
            c.half_len = 0.5 * (hi - lo);
        }
        kept.push(c);
    }
    *conns = kept;
}

fn index_dir(
    dir: &Path,
    prefix: &str,
    record_top_parts: bool,
    files: &mut FxHashMap<String, PathBuf>,
    top_parts: &mut FxHashSet<String>,
) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(fname) = entry.file_name().to_str().map(|s| s.to_ascii_lowercase()) else {
            continue;
        };
        if !fname.ends_with(".dat") {
            continue;
        }
        let key = format!("{prefix}{fname}");
        files.entry(key).or_insert(path);
        if record_top_parts {
            let id = fname.trim_end_matches(".dat").to_string();
            top_parts.insert(id);
        }
    }
    Ok(())
}

fn parse_vec3(s: &[&str]) -> Option<Vec3> {
    Some(Vec3::new(
        s[0].parse::<f32>().ok()?,
        s[1].parse::<f32>().ok()?,
        s[2].parse::<f32>().ok()?,
    ))
}

fn parse_color(s: &str) -> i32 {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i32::from_str_radix(hex, 16).unwrap_or(16)
    } else {
        s.parse::<i32>().unwrap_or(16)
    }
}

fn parse_ldconfig(path: &Path, out: &mut FxHashMap<i32, [u8; 3]>) -> Result<()> {
    let text = fs::read_to_string(path)?;
    let re = regex::Regex::new(r"!COLOUR\s+\S+\s+CODE\s+(\d+)\s+VALUE\s+#([0-9A-Fa-f]{6})")?;
    for line in text.lines() {
        if let Some(cap) = re.captures(line) {
            if let Ok(code) = cap[1].parse::<i32>() {
                let hex = &cap[2];
                if let (Ok(r), Ok(g), Ok(b)) = (
                    u8::from_str_radix(&hex[0..2], 16),
                    u8::from_str_radix(&hex[2..4], 16),
                    u8::from_str_radix(&hex[4..6], 16),
                ) {
                    out.insert(code, [r, g, b]);
                }
            }
        }
    }
    Ok(())
}

/// Rebrickable part->color availability map loaded from `elements.csv.gz` or `elements.csv`.
#[derive(Debug, Default)]
pub struct RebrickableColors {
    map: FxHashMap<String, Vec<u16>>,
}

impl RebrickableColors {
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let reader: Box<dyn BufRead> = if path.extension().is_some_and(|e| e == "gz") {
            Box::new(BufReader::new(GzDecoder::new(file)))
        } else {
            Box::new(BufReader::new(file))
        };

        let mut lines = reader.lines();
        let header = lines
            .next()
            .context("empty elements.csv")??
            .to_ascii_lowercase();
        let cols: Vec<&str> = header.split(',').map(|s| s.trim()).collect();
        let part_col = cols
            .iter()
            .position(|&c| c == "part_num")
            .context("missing part_num column")?;
        let color_col = cols
            .iter()
            .position(|&c| c == "color_id")
            .context("missing color_id column")?;

        let mut sets: FxHashMap<String, FxHashSet<u16>> = FxHashMap::default();
        for line in lines {
            let line = line?;
            let fields: Vec<&str> = line.split(',').collect();
            if fields.len() <= part_col.max(color_col) {
                continue;
            }
            let part = fields[part_col].trim().to_ascii_lowercase();
            if let Ok(cid) = fields[color_col].trim().parse::<u16>() {
                sets.entry(part).or_default().insert(cid);
            }
        }

        let map = sets
            .into_iter()
            .map(|(k, v)| {
                let mut vec: Vec<u16> = v.into_iter().collect();
                vec.sort_unstable();
                (k, vec)
            })
            .collect();

        Ok(Self { map })
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn colors_for(&self, part_id: &str) -> Vec<u16> {
        let low = part_id.to_ascii_lowercase();
        let stripped = low.trim_end_matches(['a', 'b']);
        let mut out = FxHashSet::default();
        if let Some(v) = self.map.get(&low) {
            out.extend(v.iter().copied());
        }
        if stripped != low {
            if let Some(v) = self.map.get(stripped) {
                out.extend(v.iter().copied());
            }
        }
        let mut v: Vec<u16> = out.into_iter().collect();
        v.sort_unstable();
        v
    }
}

/// Load a flat or multi-file `.ldr` / `.mpd` assembly into world-space `PlacedPart`s.
/// Honors LDraw MPD preamble discard before the first `0 FILE` and stops blocks at `0 NOFILE`.
pub fn load_model(path: &Path) -> Result<Vec<PlacedPart>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    load_model_str(&text)
}

const MAX_MODEL_PARTS: usize = 250_000;

/// Parse an `.ldr` / `.mpd` model from text.
pub fn load_model_str(text: &str) -> Result<Vec<PlacedPart>> {
    let parsed = parse_ldraw_text(text);
    let mut out = Vec::new();
    let mut stack = Vec::new();
    walk_model_parsed(
        &parsed,
        &parsed.root,
        Mat3::IDENTITY,
        Vec3::ZERO,
        16,
        &mut stack,
        &mut out,
    )?;
    Ok(out)
}

fn walk_model_parsed(
    parsed: &ParsedFile,
    block_name: &str,
    parent_rot: Mat3,
    parent_pos: Vec3,
    parent_col: i32,
    stack: &mut Vec<String>,
    out: &mut Vec<PlacedPart>,
) -> Result<()> {
    if stack.len() >= 18 {
        return Ok(());
    }
    let Some(block) = parsed.blocks.get(block_name) else {
        return Ok(());
    };
    for cmd in &block.cmds {
        let ParsedCmd::Subfile {
            color,
            pos,
            rot,
            name,
        } = cmd
        else {
            continue;
        };
        let col = if *color == 16 { parent_col } else { *color };
        let world_rot = parent_rot * *rot;
        let world_pos = parent_rot * *pos + parent_pos;

        // Expand embedded submodels, also ones called `.dat`, but not embedded parts
        let block = parsed.blocks.get(name);
        let embedded_part = name.ends_with(".dat") && block.is_some_and(|b| b.is_part);
        if block.is_some() && !embedded_part {
            // Skip cyclic submodel self-references cleanly rather than emitting a bogus part
            if stack.iter().any(|s| s == name) {
                continue;
            }
            stack.push(name.clone());
            walk_model_parsed(parsed, name, world_rot, world_pos, col, stack, out)?;
            stack.pop();
        } else {
            if out.len() >= MAX_MODEL_PARTS {
                bail!("model expansion exceeded safety limit of {MAX_MODEL_PARTS} placed parts");
            }
            let mut part_id = name.rsplit('/').next().unwrap_or(name).trim_end_matches(".dat");
            // Official models call the parts they carry `42130 - 60483.dat`
            if let Some((set, id)) = part_id.split_once(" - ")
                && embedded_part
                && set.bytes().all(|c| c.is_ascii_digit() || c == b'-')
            {
                part_id = id;
            }
            let c0 = world_rot.x_axis;
            let c1 = world_rot.y_axis;
            let c2 = world_rot.z_axis;
            out.push(PlacedPart {
                part_id: part_id.to_string(),
                color: col,
                rot: [[c0.x, c1.x, c2.x], [c0.y, c1.y, c2.y], [c0.z, c1.z, c2.z]],
                pos: world_pos.to_array(),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mpd_preamble_and_nofile() {
        let with_comment = "0 comment before file\n0 FILE main.ldr\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n1 16 0 -24 0 1 0 0 0 1 0 0 0 1 3001.dat\n";
        assert_eq!(load_model_str(with_comment).unwrap().len(), 2);

        let with_nofile = "0 FILE main.ldr\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n0 NOFILE\n1 16 0 -24 0 1 0 0 0 1 0 0 0 1 3001.dat\n";
        assert_eq!(load_model_str(with_nofile).unwrap().len(), 1);

        // Multi-byte UTF-8 characters inside `0 ...` comments must never panic on byte-index slicing
        let utf8_comment = "0 a\u{FFFD}b\n0\tFile main.ldr\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat\n";
        assert_eq!(load_model_str(utf8_comment).unwrap().len(), 1);
    }

    #[test]
    fn test_mpd_embedded_dat_submodel() {
        let mpd = "\
0 FILE main.ldr
1 4 0 0 0 1 0 0 0 1 0 0 0 1 custom.dat
0 NOFILE
0 FILE custom.dat
1 16 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat
1 16 0 -24 0 1 0 0 0 1 0 0 0 1 3001.dat
0 NOFILE
";
        let m = load_model_str(mpd).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m[0].color, 4);
    }

    #[test]
    fn test_mpd_embedded_part_is_one_part() {
        let mpd = "\
0 FILE 42130 - main.ldr
1 4 0 0 0 1 0 0 0 1 0 0 0 1 42130 - 60483.dat
1 4 0 0 20 1 0 0 0 1 0 0 0 1 hose.dat
0 FILE 42130 - 60483.dat
0 Technic Beam
0 !LDRAW_ORG Unofficial_Part
1 16 0 0 0 1 0 0 0 1 0 0 0 1 s/60483s01.dat
1 16 0 0 0 1 0 0 0 1 0 0 0 1 4-4cyli.dat
0 FILE hose.dat
4 16 0 0 0 1 0 0 1 1 0 0 1 0
4 16 0 0 1 1 0 1 1 1 1 0 1 1
";
        let ids: Vec<String> =
            load_model_str(mpd).unwrap().into_iter().map(|p| p.part_id).collect();
        assert_eq!(ids, ["60483", "hose"]);
    }

    #[test]
    fn test_antistuds_at_open_end_of_tube() {
        // Tubes in a part of 60 x 40 LDU whose lowest point is at `bottom`, with a flat top over z > `back`
        // and over all of the left half
        let tri = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
            Triangle { v0: a.into(), v1: b.into(), v2: c.into(), color: 16, is_stud: false }
        };
        let antistuds_under = |back: f32, bottom: f32, tubes: &[(&str, f32, f32)]| {
            let top = |x0: f32, x1: f32, z0: f32| {
                [
                    tri([x0, 0.0, z0], [x1, 0.0, z0], [x1, 0.0, 20.0]),
                    tri([x0, 0.0, z0], [x1, 0.0, 20.0], [x0, 0.0, 20.0]),
                ]
            };
            let (lo, hi) = ([-30.0, 0.0, -20.0], [30.0, bottom, 20.0]);
            let solid = [&top(-30.0, 0.0, -20.0)[..], &top(0.0, 30.0, back), &[tri(lo, hi, lo)]].concat();
            let (mut conns, mut found, mut teeth) = (Vec::new(), Vec::new(), Vec::new());
            for &(base, y, scale) in tubes {
                let rot = Mat3::from_diagonal(Vec3::new(1.0, scale, 1.0));
                observe_primitive(base, "", rot, Vec3::Y * y, false, &mut conns, &mut found, &mut teeth);
            }
            infer_antistud_receptors(&solid, &found, &mut conns);
            dedup_connectors(&mut conns);
            conns.iter().map(|c| c.pos.to_array()).collect::<Vec<_>>()
        };
        let antistuds = |bottom, tubes: &[_]| antistuds_under(-20.0, bottom, tubes);
        let four = |y: f32| [[-10.0, y, -10.0], [-10.0, y, 10.0], [10.0, y, -10.0], [10.0, y, 10.0]];

        assert_eq!(antistuds(24.0, &[("stud4.dat", 4.0, -5.0)]), four(24.0), "brick");
        assert_eq!(antistuds(24.0, &[("stud4a.dat", 24.0, 5.0)]), four(24.0), "drawn from below");
        assert_eq!(antistuds(99.0, &[("stud4.dat", 4.0, -1.0)]), four(8.0), "plate on a panel");
        assert_eq!(antistuds(25.0, &[("stud4.dat", 4.0, -5.0)]), four(25.0), "just above the rim");
        let pieces = [("stud4s.dat", 2.0, -2.5), ("stud4a.dat", 24.0, 3.0)];
        assert_eq!(antistuds(24.0, &pieces), four(24.0), "tube in two pieces");
        let post = [[-10.0, 8.0, 0.0], [10.0, 8.0, 0.0]];
        assert_eq!(antistuds(99.0, &[("stud3a.dat", 4.0, -1.0)]), post, "post");
        let mut three = four(8.0).to_vec();
        three.remove(2);
        assert_eq!(antistuds_under(0.0, 8.0, &[("stud4.dat", 4.0, -1.0)]), three, "corner plate");
        let leg = {
            let part = [
                tri([-20.0, 0.0, -20.0], [0.0, 0.0, -20.0], [0.0, 0.0, 20.0]),
                tri([-20.0, 0.0, -20.0], [0.0, 0.0, 20.0], [-20.0, 0.0, 20.0]),
                tri([0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [20.0, 8.0, 20.0]),
                tri([0.0, 0.0, 0.0], [20.0, 8.0, 20.0], [0.0, 0.0, 20.0]),
            ];
            let mut conns = Vec::new();
            infer_antistud_receptors(&part, &[(Vec3::new(-10.0, 8.0, 0.0), Vec3::Y, true)], &mut conns);
            conns.iter().map(|c| c.pos.to_array()).collect::<Vec<_>>()
        };
        assert_eq!(leg, [[-10.0, 8.0, -10.0], [-10.0, 8.0, 10.0]], "post in the other leg");
    }
}
