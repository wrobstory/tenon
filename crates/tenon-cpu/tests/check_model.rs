//! `check_model` on a tiny library written by the test itself: a square tube, a bar that fits it, and
//! the tube's old part number.

use glam::{Mat3, Vec3};
use std::fs;
use tenon_atlas::builder::{BuildConfig, build_atlas};
use tenon_atlas::Atlas;
use tenon_core::{Anchor, ComputeBackend, StudGrid, SurfaceMatch, SurfaceQuery, filter_candidates, mirror_parts};
use tenon_core::{PoseQuery, mat3_to_row_major, row_major_to_mat3, score_poses};
use tenon_cpu::CpuBackend;
use tenon_cpu::verify::{check_model, overlap_depths};
use tenon_ldraw::{LDrawLibrary, PlacedPart};

/// Four side walls of a square prism with half width `r` and height 40, along Y.
fn walls(r: f32) -> String {
    let c = [(-r, -r), (r, -r), (r, r), (-r, r)];
    (0..4)
        .map(|i| {
            let ((ax, az), (bx, bz)) = (c[i], c[(i + 1) % 4]);
            format!("4 16 {ax} 0 {az} {bx} 0 {bz} {bx} 40 {bz} {ax} 40 {az}\n")
        })
        .collect()
}

/// Flat frame between two squares at height `y`.
fn frame(ro: f32, ri: f32, y: f32) -> String {
    let c = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    (0..4)
        .map(|i| {
            let ((ax, az), (bx, bz)) = (c[i], c[(i + 1) % 4]);
            format!(
                "4 16 {} {y} {} {} {y} {} {} {y} {} {} {y} {}\n",
                ax * ro, az * ro, bx * ro, bz * ro, bx * ri, bz * ri, ax * ri, az * ri
            )
        })
        .collect()
}

fn at(id: &str, x: f32) -> PlacedPart {
    PlacedPart {
        part_id: id.into(),
        color: 0,
        rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        pos: [x, 0.0, 0.0],
    }
}

#[test]
fn test_overlaps_renamed_parts_and_missing_parts() {
    let dir = std::env::temp_dir().join(format!("tenon-check-{}", std::process::id()));
    fs::create_dir_all(dir.join("parts")).unwrap();
    let write = |id: &str, text: String| fs::write(dir.join(format!("parts/{id}.dat")), text).unwrap();
    let ends = |ro, ri| frame(ro, ri, 0.0) + &frame(ro, ri, 40.0);
    write("9000", format!("0 Tube\n{}{}{}", walls(12.0), walls(8.0), ends(12.0, 8.0)));
    write("9001", format!("0 Bar\n{}{}", walls(8.0), ends(8.0, 0.0)));
    // The same with the cylinders that mark a pin and a pin hole
    let cyl = "1 16 0 0 0 6 0 0 0 40 0 0 0 6 4-4cyli.dat\n";
    let hole = format!("0 BFC INVERTNEXT\n{cyl}");
    write("9003", format!("0 Holder\n0 BFC CERTIFY CCW\n{}{}{hole}", walls(12.0), ends(12.0, 8.0)));
    write("9004", format!("0 Pin\n0 BFC CERTIFY CCW\n{}{}{cyl}", walls(8.0), ends(8.0, 0.0)));
    write("9002", "0 ~Moved to 9000\n1 16 0 0 0 1 0 0 0 1 0 0 0 1 9000.dat\n".into());
    let tube = fs::read_to_string(dir.join("parts/9000.dat")).unwrap();
    write("9005", tube.replace("0 Tube", "0 ~Tube (Obsolete)"));
    write("9006-f1", tube.replace("0 Tube", "0 Tube (Extended)"));
    write("9008", format!("0 ~Cloth\n{}", frame(12.0, 0.0, 0.0)));
    write("9007", format!("0 Slab\n{}{}", walls(400.0), frame(400.0, 0.0, 0.0) + &frame(400.0, 0.0, 40.0)));
    let path = dir.join("test.atlas");
    build_atlas(&LDrawLibrary::open(&[&dir]).unwrap(), None, &path, &BuildConfig::default()).unwrap();
    let atlas = Atlas::open(&path).unwrap();

    // The bar fills the tube's hole exactly: touching, not overlapping
    assert_eq!(check_model(&atlas, &[at("9000", 0.0), at("9001", 0.0)], 0.35).collision_count, 0);
    // Pushed 3 LDU into the wall, under the tube's other numbers as well: renamed, printed, obsolete,
    // and one position of a moving part
    for tube in ["9000", "9002", "9000p01", "9000d01", "9005", "9006-f1", "9006p01-f1"] {
        let r = check_model(&atlas, &[at(tube, 0.0), at("9001", 3.0)], 0.35);
        assert_eq!((r.collision_count, r.missing_from_atlas), (1, 0));
        let d = r.collisions[0].min_overlap_ldu;
        assert!((1.5..=3.0).contains(&d), "{d}");
    }
    // Many placements at once: beside the tube, in its wall, and in each other
    let bar = |x| vec![at("9001", x)];
    let both = vec![at("9001", 100.0), at("9001", 103.0)];
    let r = overlap_depths(&atlas, &[bar(50.0), bar(3.0), both, vec![]], &[at("9000", 0.0), at("777", 0.0)], 0.35);
    let one = check_model(&atlas, &[at("9000", 0.0), at("9001", 3.0)], 0.35).collisions[0].min_overlap_ldu;
    assert_eq!((r.depths[0], r.depths[3]), (0.0, 0.0));
    assert!((r.depths[1] - one).abs() < 1e-4 && r.depths[2] > 5.0, "{:?}", r.depths);
    assert_eq!(r.missing_parts, ["777"]);
    // Parts that cannot be checked are named
    let r = check_model(&atlas, &[at("9000", 0.0), at("777", 0.0), at("777", 9.0)], 0.35);
    assert_eq!((r.parts_checked, r.missing_from_atlas), (1, 2));
    assert_eq!(r.missing_parts, ["777"]);
    let r = check_model(&atlas, &[at("9000", 0.0), at("9008", 0.0)], 0.35);
    assert_eq!((r.parts_checked, r.missing_parts), (1, vec!["9008".to_string()]));
    // Pin in hole, and next to it
    let joints = |x| check_model(&atlas, &[at("9003", 0.0), at("9004", x)], 0.35).joints;
    assert_eq!((joints(0.0), joints(30.0)), (vec![(0, 1)], vec![]));
    // Parts too large for searches are checked as well
    let r = check_model(&atlas, &[at("9007", 0.0), at("9001", 397.0)], 0.35);
    assert_eq!((r.collision_count, r.missing_from_atlas), (1, 0));
    // Searches see each part once
    let q = SurfaceQuery { min_extent: 0.0, max_extent: 1e4, min_coarse_good: 0.0, ..Default::default() };
    let ids = |q: &SurfaceQuery| -> Vec<&str> {
        filter_candidates(&atlas, q).unwrap().iter().map(|&i| atlas.part_id(i as usize)).collect()
    };
    assert_eq!(ids(&q), ["9000", "9001", "9003", "9004"]);
    // Chosen by description, in any case, also from a list of parts
    let q = SurfaceQuery { desc: "tube|^b|PIN".into(), exclude_desc: "ube".into(), ..q };
    assert_eq!(ids(&q), ["9001", "9004"]);
    assert_eq!(ids(&SurfaceQuery { part_ids: vec!["9004".into(), "9003".into()], ..q.clone() }), ["9004"]);
    assert!(filter_candidates(&atlas, &SurfaceQuery { desc: "(".into(), ..q }).is_err());
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn test_search_keeps_clear_of_obstacles() {
    let dir = std::env::temp_dir().join(format!("tenon-obstacles-{}", std::process::id()));
    fs::create_dir_all(dir.join("parts")).unwrap();
    // A 60 x 60 x 40 block, open to nothing
    let text = format!("0 Block\n{}{}", walls(30.0), frame(30.0, 0.0, 0.0) + &frame(30.0, 0.0, 40.0));
    fs::write(dir.join("parts/9000.dat"), text).unwrap();
    let path = dir.join("test.atlas");
    build_atlas(&LDrawLibrary::open(&[&dir]).unwrap(), None, &path, &BuildConfig::default()).unwrap();
    let atlas = Atlas::open(&path).unwrap();

    // Target: a flat 60 x 60 face looking up (-Y), which the top of the block fits exactly
    let points: Vec<[f32; 3]> =
        (0..441).map(|i| [(i % 21) as f32 * 3.0 - 30.0, 0.0, (i / 21) as f32 * 3.0 - 30.0]).collect();
    let backend = CpuBackend::new();
    let surface = backend.prepare_surface(&points, &vec![[0.0, -1.0, 0.0]; 441], 4.0, 48.0).unwrap();
    let search_within = |obstacle_x: f32, max_shift: f32, x_max: Option<f32>| {
        let query = SurfaceQuery {
            within: [[None; 3], [x_max, None, None]],
            anchors: vec![Anchor::from_normal([0.0; 3], [0.0, -1.0, 0.0]).unwrap()],
            obstacles: vec![at("9000", obstacle_x), at("777", 0.0)],
            max_shift,
            ..Default::default()
        };
        backend.search_surface(&atlas, surface.as_ref(), &query).unwrap()
    };
    let search = |obstacle_x: f32, max_shift: f32| search_within(obstacle_x, max_shift, None);
    let overlaps = |m: &SurfaceMatch, x: f32| {
        let hit = PlacedPart { part_id: m.part_id.clone(), color: 0, rot: m.rot, pos: m.pos };
        check_model(&atlas, &[hit, at("9000", x)], 0.35).collision_count
    };

    let free = search(500.0, 15.0);
    assert_eq!(free.missing_obstacles, ["777"]);
    // 12 LDU inside the best pose: moved clear, for a lower score; or left out if it may not move
    let moved = search(48.0, 15.0);
    assert_eq!((overlaps(&free.matches[0], 48.0), overlaps(&moved.matches[0], 48.0)), (1, 0));
    assert!(moved.matches[0].score > 0.7 * free.matches[0].score);
    assert!(moved.matches[0].score < free.matches[0].score);
    assert!(search(48.0, 0.0).matches.iter().all(|m| overlaps(m, 48.0) == 0));
    // The best pose reaches x = 30: moved to stay below 20, or left out if it may not move that far
    let bounded = search_within(500.0, 15.0, Some(20.0));
    assert!(bounded.matches[0].pos[0] <= -9.9, "{:?}", bounded.matches[0].pos);
    assert!(search_within(500.0, 5.0, Some(20.0)).matches.is_empty());
    // In the way everywhere
    assert!(search(0.0, 15.0).matches.is_empty());
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn test_search_on_a_stud_grid() {
    let dir = std::env::temp_dir().join(format!("tenon-grid-{}", std::process::id()));
    fs::create_dir_all(dir.join("parts")).unwrap();
    // A 60 x 60 x 40 block, its origin in the middle of the top
    let text = format!("0 Block\n{}{}", walls(30.0), frame(30.0, 0.0, 0.0) + &frame(30.0, 0.0, 40.0));
    fs::write(dir.join("parts/9000.dat"), text).unwrap();
    let path = dir.join("test.atlas");
    build_atlas(&LDrawLibrary::open(&[&dir]).unwrap(), None, &path, &BuildConfig::default()).unwrap();
    let atlas = Atlas::open(&path).unwrap();

    // Target: the top of a block on a tilted grid, moved by `off` from one of the grid's places
    let tilt = Mat3::from_rotation_z(0.3) * Mat3::from_rotation_x(-0.5);
    let origin = Vec3::new(5.0, 3.0, -7.0);
    let backend = CpuBackend::new();
    let search = |off: Vec3, query: SurfaceQuery| {
        let place = Vec3::new(20.0, -24.0, 10.0) + off;
        let points: Vec<[f32; 3]> = (0..441)
            .map(|i| Vec3::new((i % 21) as f32 * 3.0 - 30.0, 0.0, (i / 21) as f32 * 3.0 - 30.0))
            .map(|p| (tilt * (p + place) + origin).to_array())
            .collect();
        let surface =
            backend.prepare_surface(&points, &vec![(tilt * -Vec3::Y).to_array(); 441], 4.0, 48.0).unwrap();
        backend.search_surface(&atlas, surface.as_ref(), &query)
    };
    let grid = StudGrid { rot: mat3_to_row_major(tilt), origin: origin.to_array(), step: [10.0, 8.0, 10.0] };
    let query = SurfaceQuery { grid: Some(grid), ..Default::default() };
    // Middle of the hit's solid in the grid's frame; the block may be upside down
    let middle = |m: &SurfaceMatch| {
        let turn = tilt.transpose() * row_major_to_mat3(m.rot);
        assert!(turn.to_cols_array().iter().all(|v| v.abs() < 1e-4 || (v.abs() - 1.0).abs() < 1e-4));
        let on = tilt.transpose() * (Vec3::from_array(m.pos) - origin) / Vec3::new(10.0, 8.0, 10.0);
        assert!((on - on.round()).abs().max_element() < 1e-3, "{on}");
        tilt.transpose() * (row_major_to_mat3(m.rot) * Vec3::new(0.0, 20.0, 0.0) + Vec3::from_array(m.pos) - origin)
    };
    let exact = search(Vec3::ZERO, query.clone()).unwrap();
    let at_place = middle(&exact.matches[0]);
    assert!(at_place.abs_diff_eq(Vec3::new(20.0, -4.0, 10.0), 0.01), "{at_place}");
    // A target between two places: the nearest one, not the best fit
    let near = search(Vec3::new(4.0, 3.0, -4.0), query.clone()).unwrap();
    assert!(middle(&near.matches[0]).abs_diff_eq(at_place, 0.01));
    // A part in the way: another place on the grid, clear of it
    let best = &exact.matches[0];
    let pos = (Vec3::from_array(best.pos) + tilt * Vec3::new(50.0, 0.0, 0.0)).to_array();
    let taken = PlacedPart { part_id: "9000".into(), color: 0, rot: best.rot, pos };
    let beside = search(Vec3::ZERO, SurfaceQuery { obstacles: vec![taken.clone()], ..query.clone() }).unwrap();
    let hit = &beside.matches[0];
    middle(hit);
    let hit = PlacedPart { part_id: "9000".into(), color: 0, rot: hit.rot, pos: hit.pos };
    assert_eq!(check_model(&atlas, &[hit, taken], 0.35).collision_count, 0);
    // Kept 5 LDU further left than the best place reaches
    let right_end = |m: &SurfaceMatch| {
        let skin = atlas.part_fine(0).iter().map(|p| row_major_to_mat3(m.rot) * Vec3::from_array(p.pos));
        skin.map(|p| p.x + m.pos[0]).fold(f32::MIN, f32::max)
    };
    let x_max = right_end(best) - 5.0;
    let within = [[None; 3], [Some(x_max), None, None]];
    let bounded = search(Vec3::ZERO, SurfaceQuery { within, ..query.clone() }).unwrap();
    middle(&bounded.matches[0]);
    assert!(right_end(&bounded.matches[0]) <= x_max);
    // Not with mirror symmetry, and not with a matrix that is no rotation
    assert!(search(Vec3::ZERO, SurfaceQuery { symmetric: true, ..query.clone() }).is_err());
    let flat = StudGrid { rot: [[0.0; 3]; 3], ..grid };
    assert!(search(Vec3::ZERO, SurfaceQuery { grid: Some(flat), ..query }).is_err());
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn test_mirror_image_of_a_part_without_a_mirror_plane() {
    let dir = std::env::temp_dir().join(format!("tenon-mirror-{}", std::process::id()));
    fs::create_dir_all(dir.join("parts")).unwrap();
    // Prism on a triangle with three different sides, off-center, with a slanted top: no mirror plane.
    // 9001 is its mirror image, turned a quarter; 9002 the same without a partner of its size.
    let prism = |f: &dyn Fn([f32; 3]) -> [f32; 3]| {
        let c = [[7.0, 0.0, 3.0], [87.0, 0.0, 3.0], [27.0, 0.0, 53.0]];
        let top = [[7.0, 30.0, 3.0], [87.0, 50.0, 3.0], [27.0, 20.0, 53.0]];
        let tri = |a, b, c| [a, b, c].map(|p| f(p).map(|v| v.to_string()).join(" ")).join(" ");
        let mut t = format!("3 16 {}\n3 16 {}\n", tri(c[0], c[1], c[2]), tri(top[0], top[1], top[2]));
        for i in 0..3 {
            let j = (i + 1) % 3;
            t += &format!("3 16 {}\n3 16 {}\n", tri(c[i], c[j], top[j]), tri(c[i], top[j], top[i]));
        }
        t
    };
    let left = prism(&|p| p);
    let right = prism(&|[x, y, z]| [z, y, x]);
    let alone = prism(&|[x, y, z]| [2.0 * x, y, z]);
    // A bar along X with a small knob at one end: nearly the same from both ends, but not quite
    let lying = |text: String| -> String {
        let swap = |l: &str| {
            let mut w: Vec<&str> = l.split(' ').collect();
            for k in (2..w.len()).step_by(3) {
                w.swap(k, k + 1);
            }
            w.join(" ") + "\n"
        };
        text.lines().map(swap).collect()
    };
    let bar = lying(walls(12.0) + &frame(12.0, 3.0, 0.0) + &frame(12.0, 0.0, 40.0) + &frame(3.0, 0.0, -1.5));
    for (id, text) in [("9000", left), ("9001", right), ("9002", alone), ("9003", bar)] {
        fs::write(dir.join(format!("parts/{id}.dat")), format!("0 Prism\n{text}")).unwrap();
    }
    let path = dir.join("test.atlas");
    build_atlas(&LDrawLibrary::open(&[&dir]).unwrap(), None, &path, &BuildConfig::default()).unwrap();
    let atlas = Atlas::open(&path).unwrap();

    let (s, c) = 0.6f32.sin_cos();
    let rot = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
    let part = |id: &str| PlacedPart { part_id: id.into(), color: 4, rot, pos: [40.0, 5.0, -9.0] };
    let mirrored = mirror_parts(&atlas, &[part("9000"), part("9001"), part("9002")]).unwrap();
    assert!(mirrored[2].is_none());
    for (from, to, expect) in [("9000", mirrored[0].as_ref().unwrap(), "9001"), ("9001", mirrored[1].as_ref().unwrap(), "9000")] {
        assert_eq!((to.part_id.as_str(), to.color), (expect, 4));
        assert!((row_major_to_mat3(to.rot).determinant() - 1.0).abs() < 1e-4);
        // Every box corner of the original, mirrored, must be where the sister has its corners
        let corners = |p: &PlacedPart, flip: f32| {
            let b = atlas.parts()[atlas.part_index(&p.part_id).unwrap()];
            let r = row_major_to_mat3(p.rot);
            let mut v: Vec<[i32; 3]> = (0..8)
                .map(|i| {
                    let pick = |k: usize| if i >> k & 1 == 1 { b.bbox_max[k] } else { b.bbox_min[k] };
                    let w = r * glam::Vec3::new(pick(0), pick(1), pick(2)) + glam::Vec3::from_array(p.pos);
                    [w.x * flip, w.y, w.z].map(|v| (v * 10.0).round() as i32)
                })
                .collect();
            v.sort_unstable();
            v
        };
        assert_eq!(corners(&part(from), -1.0), corners(to, 1.0));
        // and back again
        let back = mirror_parts(&atlas, std::slice::from_ref(to)).unwrap().remove(0).unwrap();
        assert_eq!(back.part_id, from);
        assert!(back.pos.iter().zip(part(from).pos).all(|(a, b)| (a - b).abs() < 0.01), "{:?}", back.pos);
    }
    // The knob, at the low end, points to the other side in the mirror
    let knob = PlacedPart { pos: [50.0, 0.0, 0.0], rot: at("9003", 0.0).rot, ..part("9003") };
    assert!(atlas.parts()[atlas.part_index("9003").unwrap()].is_symmetric_axis(0));
    let m = mirror_parts(&atlas, &[knob]).unwrap().remove(0).unwrap();
    assert!(m.rot[0][0] < -0.99 && (m.pos[0] + 50.0).abs() < 0.01, "{m:?}");
    let query = SurfaceQuery { min_extent: 0.0, min_coarse_good: 0.0, mirrorable: true, ..Default::default() };
    assert_eq!(filter_candidates(&atlas, &query).unwrap().len(), 3);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn test_bars_balls_hinges_and_connected_groups() {
    let dir = std::env::temp_dir().join(format!("tenon-joints-{}", std::process::id()));
    fs::create_dir_all(dir.join("parts")).unwrap();
    let ends = |r| frame(r, 0.0, 0.0) + &frame(r, 0.0, 40.0);
    let block = format!("0 Block\n0 BFC CERTIFY CCW\n{}{}", walls(10.0), ends(10.0));
    // A block with one primitive that holds something, 30 LDU beside it
    for (id, primitive) in [
        ("9000", ""),
        ("9001", "1 16 30 0 0 4 0 0 0 40 0 0 0 4 4-4cyli.dat"),
        ("9002", "0 BFC INVERTNEXT\n1 16 30 0 0 4 0 0 0 8 0 0 0 4 5-16cylo.dat"),
        ("9003", "1 16 30 0 0 8 0 0 0 8 0 0 0 8 8-8sphe.dat"),
        ("9004", "1 16 30 0 0 1 0 0 0 1 0 0 0 1 joint8socket1.dat"),
        ("9005", "1 16 30 0 0 1 0 0 0 1 0 0 0 1 clh3.dat"),
        ("9006", "1 16 30 0 0 1 0 0 0 1 0 0 0 1 clh10.dat"),
        ("9007", "1 16 0 0 0 1 0 0 0 1 0 0 0 1 stud.dat"),
        // Its underside has a step: 8 LDU higher at x = 20
        ("9008", "1 16 20 -8 0 1 0 0 0 1 0 0 0 1 9000.dat"),
    ] {
        fs::write(dir.join(format!("parts/{id}.dat")), format!("{block}{primitive}\n")).unwrap();
    }
    let path = dir.join("test.atlas");
    build_atlas(&LDrawLibrary::open(&[&dir]).unwrap(), None, &path, &BuildConfig::default()).unwrap();
    let atlas = Atlas::open(&path).unwrap();

    // Turned half around Y, so that the two blocks end up on both sides of the joint
    let facing = |id: &str, pos: [f32; 3]| PlacedPart {
        rot: [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
        pos,
        ..at(id, 0.0)
    };
    for (a, b, pos, joined) in [
        ("9001", "9002", [60.0, 20.0, 0.0], true), // bar in clip
        ("9001", "9002", [60.0, 60.0, 0.0], false), // past its end
        ("9001", "9002", [60.0, 20.0, 3.0], false), // beside it
        ("9003", "9004", [60.0, 0.0, 0.0], true),
        ("9003", "9004", [60.0, 0.0, 4.0], false),
        ("9005", "9006", [60.0, 0.0, -6.0], true), // axes at z = -10 and at -6 - 4
        ("9005", "9006", [60.0, 0.0, 0.0], false),
        ("9008", "9007", [20.0, 32.0, 0.0], true), // stud under the step
        ("9008", "9007", [20.0, 36.0, 0.0], false),
    ] {
        let r = check_model(&atlas, &[at("9000", -200.0), at(a, 0.0), facing(b, pos)], 0.35);
        let groups = if joined { vec![vec![1, 2], vec![0]] } else { vec![vec![0], vec![1], vec![2]] };
        assert_eq!((r.joints.len(), r.groups), (joined as usize, groups), "{a} {b} {pos:?}");
    }
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn test_score_poses() {
    let dir = std::env::temp_dir().join(format!("tenon-poses-{}", std::process::id()));
    fs::create_dir_all(dir.join("parts")).unwrap();
    // A sheet of 60 x 60, 1 LDU thick, its top at y = 0
    let text = format!("0 Sheet\n{}{}", frame(30.0, 0.0, 0.0), frame(30.0, 0.0, 1.0));
    fs::write(dir.join("parts/9000.dat"), text).unwrap();
    let path = dir.join("test.atlas");
    build_atlas(&LDrawLibrary::open(&[&dir]).unwrap(), None, &path, &BuildConfig::default()).unwrap();
    let atlas = Atlas::open(&path).unwrap();

    // Surface: a flat square around it, facing up
    let points: Vec<[f32; 3]> =
        (0..1681).map(|i| [(i % 41) as f32 * 3.0 - 60.0, 0.0, (i / 41) as f32 * 3.0 - 60.0]).collect();
    let surface =
        CpuBackend::new().prepare_surface(&points, &vec![[0.0, -1.0, 0.0]; 1681], 4.0, 48.0).unwrap();
    let up = |y: f32| PlacedPart { pos: [0.0, -y, 0.0], ..at("9000", 0.0) };
    let poses = vec![up(0.0), up(10.0), up(-10.0), up(200.0), at("777", 0.0)];
    let s = score_poses(&atlas, surface.grid(), &PoseQuery { poses, ..Default::default() }).unwrap();
    let close = |list: &[f32], want: [f32; 5]| {
        assert!(list.iter().zip(want).all(|(a, b)| (a - b).abs() < 0.6), "{list:?}, not {want:?}");
    };
    close(&s.mean, [-0.5, 9.5, -10.5, 30.0, 30.0]);
    close(&s.rms, [0.5, 9.5, 10.5, 30.0, 30.0]);
    close(&s.max, [0.0, 10.0, -10.0, 30.0, 30.0]);
    close(&s.near, [1.0, 1.0, 1.0, 0.0, 0.0]);
    assert!(s.good[0] > 3000.0 && s.out[0] == 0.0 && s.good[1] == 0.0 && s.out[1] > 3000.0);
    assert_eq!(s.missing_parts, ["777"]);
    // The sheet covers a quarter of the square and a little around it, at 10 LDU nearly nothing
    assert!((0.28..0.38).contains(&s.covered[0]), "{:?}", s.covered);
    assert!(s.covered[1..].iter().all(|&c| c < 0.02), "{:?}", s.covered);
    // Turned by 30 degrees it covers less, and the angle shows
    let (sin, cos) = 30f32.to_radians().sin_cos();
    let turned = PlacedPart { rot: [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]], ..up(0.0) };
    let t = score_poses(&atlas, surface.grid(), &PoseQuery { poses: vec![up(0.0), turned], ..Default::default() }).unwrap();
    assert!(t.covered[1] < 0.6 * t.covered[0] && t.covered[1] > 0.05, "{:?}", t.covered);
    assert!(t.tilt[0] < 1.0 && (t.tilt[1] - 30.0).abs() < 1.0, "{:?}", t.tilt);
}

#[test]
fn test_turned_axles() {
    let dir = std::env::temp_dir().join(format!("tenon-axles-{}", std::process::id()));
    fs::create_dir_all(dir.join("parts")).unwrap();
    fs::create_dir_all(dir.join("p")).unwrap();
    let write = |name: &str, text: String| fs::write(dir.join(name), text).unwrap();
    for name in ["axle", "axlehole"] {
        write(&format!("p/{name}.dat"), format!("0 Cross\n{}", frame(2.0, 0.0, 0.0)));
    }
    let ends = |ro, ri| frame(ro, ri, 0.0) + &frame(ro, ri, 40.0);
    let tube = format!("{}{}{}", walls(12.0), walls(8.0), ends(12.0, 8.0));
    let axle = "1 16 0 0 0 1 0 0 0 40 0 0 0 1 axle.dat";
    write("parts/9000.dat", format!("0 Axle\n{}{}{axle}\n", walls(4.0), ends(4.0, 0.0)));
    write("parts/9001.dat", format!("0 Hole\n{tube}{axle}\n").replace("axle.dat", "axlehole.dat"));
    // Two holes in line, one of them turned by 45 degrees
    let two = "1 16 0 0 0 1 0 0 0 20 0 0 0 1 axlehole.dat\n\
               1 16 0 20 0 .7071 0 -.7071 0 20 0 .7071 0 .7071 axlehole.dat\n";
    write("parts/9002.dat", format!("0 Two holes\n{tube}{two}"));
    let path = dir.join("test.atlas");
    build_atlas(&LDrawLibrary::open(&[&dir]).unwrap(), None, &path, &BuildConfig::default()).unwrap();
    let atlas = Atlas::open(&path).unwrap();

    let turned = |id: &str, degrees: f32, y: f32| {
        let (sin, cos) = degrees.to_radians().sin_cos();
        PlacedPart { rot: [[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]], pos: [0.0, y, 0.0], ..at(id, 0.0) }
    };
    let check = |hole: &str, degrees: f32| {
        let r = check_model(&atlas, &[at(hole, 0.0), turned("9000", degrees, 0.0)], 0.35);
        assert_eq!(r.joints, [(0, 1)]);
        let apart = if hole == "9002" { 45.0 } else { 0.0 };
        assert!(r.turned_axles.iter().all(|t| (t.holes_apart - apart).abs() < 0.1), "{:?}", r.turned_axles);
        r.turned_axles.iter().map(|t| (t.axle, t.hole, t.degrees.round())).collect::<Vec<_>>()
    };
    assert_eq!((check("9001", 0.0), check("9001", 90.0), check("9001", -5.0)), (vec![], vec![], vec![]));
    assert_eq!((check("9001", 30.0), check("9001", 110.0)), (vec![(1, 0, 30.0)], vec![(1, 0, 20.0)]));
    // Whichever way the axle is turned, it fits one of the two holes at most: `holes_apart`
    assert_eq!((check("9002", 0.0), check("9002", 45.0)), (vec![(1, 0, 45.0)], vec![(1, 0, 45.0)]));
    // Halfway between two holes the axle is close to both, but they are too far apart
    let between = |degrees: f32| {
        let parts = [turned("9001", 0.0, -20.0), turned("9001", degrees, 20.0), turned("9000", degrees / 2.0, 0.0)];
        let r = check_model(&atlas, &parts, 0.35);
        assert_eq!(r.joints, [(0, 2), (1, 2)]);
        r.turned_axles.iter().map(|t| (t.hole, t.degrees.round(), t.holes_apart.round())).collect::<Vec<_>>()
    };
    assert_eq!((between(8.0), between(16.0)), (vec![], vec![(0, 8.0, 16.0), (1, 8.0, 16.0)]));
}
