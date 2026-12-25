//! Comprehensive v0.2 integration tests covering hard real-world geometry, bug fixes,
//! new LEGO connector/joint types, clear-mouth connector queries, mounting solvers,
//! swept-motion clearance, and infinitesimal kinematic rigidity / DOF analysis.

use glam::{Mat3, Vec3};
use std::fs;
use std::path::PathBuf;
use tenon_atlas::Atlas;
use tenon_atlas::builder::{BuildConfig, build_atlas};
use tenon_core::{
    ComputeBackend, PartSkinCache, PoseQuery, mat3_to_row_major, mirror_parts, score_poses,
    score_poses_cached,
};
use tenon_cpu::CpuBackend;
use tenon_cpu::kinematics::{
    BallMountQuery, FrameBallSocket, FreeConnectorsQuery, MobilityQuery, PanelBallAnchor,
    PinAndLinkQuery, SweepQuery, TwoPinsQuery, check_mobility, check_sweep, free_connectors,
    solve_ball_mount, solve_pin_and_link, solve_two_pins,
};
use tenon_cpu::verify::check_model;
use tenon_ldraw::{ConnectorKind, LDrawLibrary, PlacedPart};

const EYE: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tenon-v02-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("parts/s")).unwrap();
    fs::create_dir_all(dir.join("p")).unwrap();
    dir
}

/// Closed axis-aligned box spanning `[x0, x1] x [y0, y1] x [z0, z1]`.
fn closed_box(x0: f32, x1: f32, y0: f32, y1: f32, z0: f32, z1: f32) -> String {
    format!(
        "4 16 {x0} {y0} {z0} {x1} {y0} {z0} {x1} {y0} {z1} {x0} {y0} {z1}\n\
         4 16 {x0} {y1} {z1} {x1} {y1} {z1} {x1} {y1} {z0} {x0} {y1} {z0}\n\
         4 16 {x0} {y0} {z0} {x1} {y0} {z0} {x1} {y1} {z0} {x0} {y1} {z0}\n\
         4 16 {x1} {y0} {z1} {x0} {y0} {z1} {x0} {y1} {z1} {x1} {y1} {z1}\n\
         4 16 {x0} {y0} {z1} {x0} {y0} {z0} {x0} {y1} {z0} {x0} {y1} {z1}\n\
         4 16 {x1} {y0} {z0} {x1} {y0} {z1} {x1} {y1} {z1} {x1} {y1} {z0}\n"
    )
}

fn placed(id: &str, rot: [[f32; 3]; 3], pos: [f32; 3]) -> PlacedPart {
    PlacedPart {
        part_id: id.into(),
        color: 16,
        rot,
        pos,
    }
}

fn at_pos(id: &str, pos: [f32; 3]) -> PlacedPart {
    placed(id, EYE, pos)
}

#[test]
fn test_bugfixes_large_part_pose_cache_mirror_axles_and_overhang() {
    let dir = temp_dir("bugfixes");
    let write_part = |id: &str, text: String| {
        fs::write(dir.join(format!("parts/{id}.dat")), text).unwrap();
    };
    // Minimal axle & axlehole primitives so tenon-ldraw extracts exact arm vectors
    fs::write(
        dir.join("p/axle.dat"),
        "0 Axle\n3 16 6 0 0 -6 0 0 0 1 0\n3 16 0 0 6 0 0 -6 0 1 0\n",
    )
    .unwrap();
    fs::write(
        dir.join("p/axlehol8.dat"),
        "0 Axle Hole\n3 16 6 0 0 -6 0 0 0 1 0\n3 16 0 0 6 0 0 -6 0 1 0\n",
    )
    .unwrap();

    // 1. Huge 1400-LDU aircraft wing spar (exceeds old 1/32 i16 limit of 1024 LDU!)
    write_part("9500", format!("0 Long Wing Spar\n{}", closed_box(0.0, 1400.0, -5.0, 5.0, -5.0, 5.0)));
    write_part("9501", format!("0 Probe Block\n{}", closed_box(-10.0, 10.0, -10.0, 10.0, -10.0, 10.0)));

    // 2. Dual parallel axles on ONE part (separated 40 LDU in X, both pointing along Y):
    //    axle #1 at x = 0 rotated 0 deg; axle #2 at x = 40 rotated 45 deg.
    let c45 = std::f32::consts::FRAC_1_SQRT_2;
    write_part(
        "9502",
        format!(
            "0 Dual Parallel Axle Carrier\n{}\
             1 16 0 0 0 1 0 0 0 40 0 0 0 1 axle.dat\n\
             1 16 40 0 0 {c45} 0 -{c45} 0 40 0 {c45} 0 {c45} axle.dat\n",
            closed_box(-5.0, 45.0, -20.0, -10.0, -5.0, 5.0)
        ),
    );
    // Axle hole brick at 0 deg rotation (BFC INVERTNEXT turns axlehol8 into an AxleHole)
    write_part(
        "9503",
        format!(
            "0 Axle Hole Brick\n0 BFC CERTIFY CCW\n{}\
             0 BFC INVERTNEXT\n1 16 0 0 0 1 0 0 0 20 0 0 0 1 axlehol8.dat\n",
            closed_box(12.0, 22.0, 0.0, 20.0, -5.0, 5.0)
        ),
    );

    // 3. Stepped overhang brick with a lower vertical skirt 6 LDU beside the stepped recess
    //    Recess ceiling at y = 0 (box from y = -10..0, x = -20..20); lower skirt from y = 0..20 at x = 8..20.
    //    Stud placed at (0, 0, 0) sits right under the step (y=0) clear of the lower skirt!
    write_part(
        "9504",
        format!(
            "0 Stepped Overhang\n{}{}",
            closed_box(-20.0, 20.0, -10.0, 0.0, -10.0, 10.0),
            closed_box(8.0, 20.0, 0.0, 20.0, -10.0, 10.0),
        ),
    );
    write_part(
        "9505",
        format!(
            "0 Stud Plate\n{}\
             1 16 0 0 0 1 0 0 0 1 0 0 0 1 stud.dat\n",
            closed_box(-8.0, 8.0, 0.0, 8.0, -8.0, 8.0)
        ),
    );

    // 4. A solid stud, with two parts side by side: one covers its middle, the other only touches it
    let stud_ref = "1 16 0 0 0 1 0 0 0 1 0 0 0 1 stud.dat\n";
    let (plate, core) = (closed_box(-8.0, 8.0, 0.0, 8.0, -8.0, 8.0), closed_box(-4.0, 4.0, -4.0, 0.0, -4.0, 4.0));
    write_part("9508", format!("0 Solid Stud Plate\n{plate}{core}{stud_ref}"));
    write_part("9506", format!("0 Cap\n{}", closed_box(-4.9, 20.0, -8.0, 0.0, -10.0, 10.0)));
    write_part("9507", format!("0 Wall\n{}", closed_box(-20.0, -5.0, -8.0, 0.0, -10.0, 10.0)));

    let atlas_path = dir.join("test.atlas");
    build_atlas(
        &LDrawLibrary::open(&[&dir]).unwrap(),
        None,
        &atlas_path,
        &BuildConfig::default(),
    )
    .unwrap();
    let atlas = Atlas::open(&atlas_path).unwrap();

    // Verify collision detection works accurately at x = 1350 LDU (> 1024!)
    let hit_far = check_model(&atlas, &[at_pos("9500", [0.0, 0.0, 0.0]), at_pos("9501", [1350.0, 0.0, 0.0])], 0.35);
    assert_eq!(hit_far.collision_count, 1, "expected collision at x=1350 LDU");
    let clear_far = check_model(&atlas, &[at_pos("9500", [0.0, 0.0, 0.0]), at_pos("9501", [1430.0, 0.0, 0.0])], 0.35);
    assert_eq!(clear_far.collision_count, 0);

    // Verify PoseQuery validation + PartSkinCache matches uncached identically
    let pts: Vec<[f32; 3]> = (0..121)
        .map(|i| [(i % 11) as f32 * 4.0 - 20.0, -10.0, (i / 11) as f32 * 4.0 - 20.0])
        .collect();
    let surf = CpuBackend::new()
        .prepare_surface(&pts, &vec![[0.0, -1.0, 0.0]; pts.len()], 4.0, 32.0)
        .unwrap();
    let bad_q = PoseQuery {
        poses: vec![at_pos("9501", [0.0, 0.0, 0.0])],
        cover: 0.0,
        ..Default::default()
    };
    assert!(score_poses(&atlas, surf.grid(), &bad_q).is_err());
    let good_q = PoseQuery {
        poses: vec![at_pos("9501", [0.0, 0.0, 0.0]), at_pos("9501", [10.0, 0.0, 0.0])],
        ..Default::default()
    };
    let cache = PartSkinCache::new();
    let uncached = score_poses(&atlas, surf.grid(), &good_q).unwrap();
    let cached1 = score_poses_cached(&atlas, surf.grid(), &good_q, &cache).unwrap();
    let cached2 = score_poses_cached(&atlas, surf.grid(), &good_q, &cache).unwrap();
    assert_eq!(uncached.rms, cached1.rms);
    assert_eq!(cached1.covered, cached2.covered);

    // Verify mirror_parts returns Ok([Some, None]) for unknown custom part mixed with known part
    let mir = mirror_parts(&atlas, &[at_pos("9501", [30.0, 0.0, 0.0]), at_pos("custom_unknown", [10.0, 0.0, 0.0])]).unwrap();
    assert!(mir[0].is_some());
    assert!(mir[1].is_none());

    // Verify dual parallel axles do NOT cross-contaminate `holes_apart`:
    // Hole #1 sits on aligned axle #1 (x=0), Hole #2 sits on 45-deg axle #2 (x=40).
    // Only Hole #2 should report a turned axle, and its `holes_apart` must be ~0 (not polluted by Hole #1!).
    let ax_rep = check_model(
        &atlas,
        &[
            at_pos("9502", [0.0, 0.0, 0.0]),
            at_pos("9503", [0.0, 10.0, 0.0]),
            at_pos("9503", [40.0, 10.0, 0.0]),
        ],
        0.35,
    );
    assert_eq!(ax_rep.turned_axles.len(), 1, "expected exactly 1 turned axle, got {:?}", ax_rep.turned_axles);
    assert_eq!(ax_rep.turned_axles[0].hole, 2);
    assert!((ax_rep.turned_axles[0].degrees - 45.0).abs() < 1.0);
    assert!(
        ax_rep.turned_axles[0].holes_apart < 1.0,
        "holes_apart polluted by parallel non-collinear axle: {}",
        ax_rep.turned_axles[0].holes_apart
    );

    // Verify stepped overhang stud_under_part catches stud seated under the step (y=0)
    // and rejects a stud jammed deeply inside the solid body (y=-6)
    let ov_ok = check_model(&atlas, &[at_pos("9504", [0.0, 0.0, 0.0]), at_pos("9505", [-2.0, 0.0, 0.0])], 0.35);
    assert_eq!(ov_ok.joints, vec![(0, 1)], "stud under stepped overhang should mate");
    assert_eq!(ov_ok.collision_count, 0);
    let ov_jam = check_model(&atlas, &[at_pos("9504", [0.0, 0.0, 0.0]), at_pos("9505", [-2.0, -6.0, 0.0])], 0.35);
    assert_eq!(ov_jam.collision_count, 1);

    // A stud holds the part above it and not the one whose wall it touches, listed in either order
    let (stud, cap, wall) = (at_pos("9508", [0.0; 3]), at_pos("9506", [0.0; 3]), at_pos("9507", [0.0; 3]));
    for model in [[stud.clone(), cap.clone(), wall.clone()], [wall, cap, stud]] {
        let at = |id: &str| model.iter().position(|p| p.part_id == id).unwrap();
        let held = (at("9508").min(at("9506")), at("9508").max(at("9506")));
        assert_eq!(check_model(&atlas, &model, 0.35).joints, vec![held], "stud beside a wall");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_v02_connectors_big_ball_hinges_gears_chain_and_tyre() {
    let dir = temp_dir("v02-joints");
    let write_part = |id: &str, text: String| {
        fs::write(dir.join(format!("parts/{id}.dat")), text).unwrap();
    };
    let write_sub = |rel: &str, text: &str| {
        fs::write(dir.join(rel), text).unwrap();
    };
    // Minimal subparts/primitives recognized by tenon-ldraw v0.2
    write_sub("p/4-8sphe.dat", "0 Half sphere\n3 16 1 0 0 0 1 0 0 0 1\n");
    write_sub("parts/s/32174s01.dat", "0 Big Ball Socket 12.8\n3 16 12 0 0 0 12 0 0 0 12\n");
    write_sub("parts/s/92911s01.dat", "0 Unimog Socket 22.9\n3 16 22 0 0 0 22 0 0 0 22\n");
    write_sub("p/h1.dat", "0 Finger Hinge 1\n3 16 0 0 0 10 0 0 0 10 0\n");
    write_sub("p/h2.dat", "0 Finger Hinge 2\n3 16 0 0 0 10 0 0 0 10 0\n");
    write_sub("p/tooth08.dat", "0 Gear Tooth\n3 16 0 0 0 3 0 0 0 4 0\n");

    let base_blk = closed_box(-30.0, -15.0, -8.0, 8.0, -8.0, 8.0);
    // Big ball r=12.8 vs r=22.9 and matching sockets at origin
    write_part("9600", format!("0 Big Ball 12.8\n{base_blk}1 16 0 0 0 12.8 0 0 0 12.8 0 0 0 12.8 4-8sphe.dat\n"));
    write_part("9601", format!("0 Big Socket 12.8\n{base_blk}1 16 0 0 0 1 0 0 0 1 0 0 0 1 s/32174s01.dat\n"));
    write_part("9602", format!("0 Big Socket 22.9\n{base_blk}1 16 0 0 0 1 0 0 0 1 0 0 0 1 s/92911s01.dat\n"));

    // Finger hinge h1 <-> h2
    write_part("9603", format!("0 Finger Hinge A\n{base_blk}1 16 0 0 0 1 0 0 0 1 0 0 0 1 h1.dat\n"));
    write_part("9604", format!("0 Finger Hinge B\n{base_blk}1 16 0 0 0 1 0 0 0 1 0 0 0 1 h2.dat\n"));

    // Spur gears: 8-tooth (pitch_r = 10) and 24-tooth (pitch_r = 30), axis along Z, face width 8
    // Solid gear body extends to pitch_r + 1.0 (teeth graze by ~1.3 LDU when meshed at 40 LDU!)
    let mut g8 = format!("0 Gear 8 Tooth\n{}", closed_box(-11.0, 11.0, -11.0, 11.0, -4.0, 4.0));
    for k in 0..8 {
        let a = (k as f32) * std::f32::consts::TAU / 8.0;
        let (s, c) = a.sin_cos();
        let ns = -s;
        g8.push_str(&format!("1 16 {} {} 0 {c} {ns} 0 {s} {c} 0 0 0 1 tooth08.dat\n", 10.0 * c, 10.0 * s));
    }
    write_part("9610", g8);

    let mut g24 = format!("0 Gear 24 Tooth\n{}", closed_box(-31.0, 31.0, -31.0, 31.0, -4.0, 4.0));
    for k in 0..24 {
        let a = (k as f32) * std::f32::consts::TAU / 24.0;
        let (s, c) = a.sin_cos();
        let ns = -s;
        g24.push_str(&format!("1 16 {} {} 0 {c} {ns} 0 {s} {c} 0 0 0 1 tooth08.dat\n", 30.0 * c, 30.0 * s));
    }
    write_part("9611", g24);

    // Technic Chain Link (3711): rear pin (r=1.5 along X at z=-5), front open clip (r=1.5 along X at z=+10)
    write_part(
        "3711",
        format!(
            "0 Technic Chain Link\n0 BFC CERTIFY CCW\n{}\
             1 16 -4 0 -5 0 8 0 -1.5 0 0 0 0 1.5 4-4cyli.dat\n\
             0 BFC INVERTNEXT\n1 16 -4 0 10 0 8 0 -1.5 0 0 0 0 1.5 4-4cyli.dat\n",
            closed_box(-5.0, 5.0, -2.0, 2.0, -6.0, 11.0)
        ),
    );
    // Plain bar (NOT a chain link) to prove non-chain bars don't falsely mate onto gear sprockets
    write_part(
        "9615",
        format!(
            "0 Plain Bar\n0 BFC CERTIFY CCW\n{}\
             1 16 0 0 0 4 0 0 0 12 0 0 0 4 4-4cyli.dat\n",
            closed_box(-4.0, 4.0, 0.0, 12.0, -4.0, 4.0)
        ),
    );

    // Wheel rim (outer radius 19.5, width 20 along X) & symmetric 4-wall Tyre ring
    write_part(
        "9620",
        format!(
            "0 Wheel 20 x 20\n{}",
            closed_box(-10.0, 10.0, -19.5, 19.5, -19.5, 19.5)
        ),
    );
    let tyre_ring = |ri: f32, ro: f32| {
        let mut s = String::new();
        let n = 16usize;
        for k in 0..n {
            let a0 = (k as f32) * std::f32::consts::TAU / (n as f32);
            let a1 = ((k + 1) as f32) * std::f32::consts::TAU / (n as f32);
            let (y0i, z0i) = (ri * a0.cos(), ri * a0.sin());
            let (y1i, z1i) = (ri * a1.cos(), ri * a1.sin());
            let (y0o, z0o) = (ro * a0.cos(), ro * a0.sin());
            let (y1o, z1o) = (ro * a1.cos(), ro * a1.sin());
            // Inner bore wall, outer tread wall, and both sidewalls
            s.push_str(&format!("4 16 -10 {y0i} {z0i} -10 {y1i} {z1i} 10 {y1i} {z1i} 10 {y0i} {z0i}\n"));
            s.push_str(&format!("4 16 -10 {y0o} {z0o} 10 {y0o} {z0o} 10 {y1o} {z1o} -10 {y1o} {z1o}\n"));
            s.push_str(&format!("4 16 -10 {y0i} {z0i} -10 {y0o} {z0o} -10 {y1o} {z1o} -10 {y1i} {z1i}\n"));
            s.push_str(&format!("4 16 10 {y0i} {z0i} 10 {y1i} {z1i} 10 {y1o} {z1o} 10 {y0o} {z0o}\n"));
        }
        s
    };
    write_part("9621", format!("0 Tyre 32 x 20\n{}", tyre_ring(20.5, 32.0)));
    // Oversized tyre (inner bore 35.5) that should NOT mate with radius-19.5 rim
    write_part("9622", format!("0 Tyre 48 x 20\n{}", tyre_ring(35.5, 48.0)));

    let atlas_path = dir.join("test.atlas");
    build_atlas(
        &LDrawLibrary::open(&[&dir]).unwrap(),
        None,
        &atlas_path,
        &BuildConfig::default(),
    )
    .unwrap();
    let atlas = Atlas::open(&atlas_path).unwrap();

    let flip_y = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]];

    // 1. Big ball 12.8 <-> 12.8 socket mates; 12.8 ball <-> 22.9 socket rejected
    let r_ok = check_model(&atlas, &[at_pos("9600", [0.0, 0.0, 0.0]), placed("9601", flip_y, [0.0, 0.0, 0.0])], 0.35);
    assert_eq!(r_ok.joints, vec![(0, 1)], "12.8 big ball should mate 12.8 socket");
    let r_bad = check_model(&atlas, &[at_pos("9600", [0.0, 0.0, 0.0]), placed("9602", flip_y, [0.0, 0.0, 0.0])], 0.35);
    assert!(r_bad.joints.is_empty(), "12.8 ball must not mate 22.9 socket");

    // 2. Finger hinge h1 <-> h2
    let r_fh = check_model(&atlas, &[at_pos("9603", [0.0, 0.0, 0.0]), placed("9604", flip_y, [0.0, 0.0, 0.0])], 0.35);
    assert_eq!(r_fh.joints, vec![(0, 1)], "h1 <-> h2 finger hinge should mate");

    // 3. Spur gear mesh (8T + 24T at 40 LDU): mates AND suppresses shallow (~1.3 LDU) tooth graze!
    let r_spur = check_model(&atlas, &[at_pos("9610", [0.0, 0.0, 0.0]), at_pos("9611", [40.0, 0.0, 0.0])], 0.35);
    assert_eq!(r_spur.joints, vec![(0, 1)], "8T + 24T gears at 40 LDU should mesh");
    assert_eq!(r_spur.collision_count, 0, "shallow tooth-interlock graze should be suppressed on meshed gears");
    // Deep gear crash (center dist 35 LDU -> >5 LDU overlap) must still be caught!
    let r_crash = check_model(&atlas, &[at_pos("9610", [0.0, 0.0, 0.0]), at_pos("9611", [35.0, 0.0, 0.0])], 0.35);
    assert_eq!(r_crash.collision_count, 1, "deep gear collision must NOT be suppressed");

    // 4. 90-degree bevel gear mesh: 8T (axis Z at (0,0,0)) + 24T (axis X, rotated 90 around Y, at (10, 0, 30))
    let rot_y90 = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]];
    let r_bevel = check_model(&atlas, &[at_pos("9610", [0.0, 0.0, 0.0]), placed("9611", rot_y90, [10.0, 0.0, 30.0])], 0.35);
    assert_eq!(r_bevel.joints, vec![(0, 1)], "90-degree bevel gear mesh should mate");

    // 5. Chain links 3711 link-to-link (pitch 15 LDU in Z) + chain link on 24T sprocket (pitch_r = 30)
    let r_chain_links = check_model(&atlas, &[at_pos("3711", [0.0, 0.0, 0.0]), at_pos("3711", [0.0, 0.0, 15.0])], 0.35);
    assert_eq!(r_chain_links.joints, vec![(0, 1)], "consecutive 3711 chain links should mate");
    // Place chain link's pin (local z=-5, axis X) rotated to axis Z at y = 30.0 on the 24T sprocket (axis Z)
    // Link local X -> world Z, local Y -> world Y, local Z -> world -X (rot_y90)
    // Pin local (0, 0, -5) -> world (+5, 0, 0) + pos -> put pos = [-5, 30, 0] so pin is at (0, 30, 0)!
    let r_chain_gear = check_model(&atlas, &[at_pos("9611", [0.0, 0.0, 0.0]), placed("3711", rot_y90, [-5.0, 30.0, 0.0])], 0.35);
    assert_eq!(r_chain_gear.joints, vec![(0, 1)], "3711 chain link should engage 24T sprocket");
    assert_eq!(r_chain_gear.collision_count, 0, "shallow chain-on-sprocket graze should be suppressed");
    // Plain bar (no ChainSocket) sitting at y = 30 must NOT falsely join to the gear!
    let rot_x90 = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]];
    let r_bar_gear = check_model(&atlas, &[at_pos("9611", [0.0, 0.0, 0.0]), placed("9615", rot_x90, [0.0, 30.0, -6.0])], 0.35);
    assert!(r_bar_gear.joints.is_empty(), "plain bar must not falsely mate onto gear");

    // 6. Coaxial WheelRim <-> Tyre
    let r_wheel_ok = check_model(&atlas, &[at_pos("9620", [0.0, 0.0, 0.0]), at_pos("9621", [0.0, 0.0, 0.0])], 0.35);
    assert_eq!(r_wheel_ok.joints, vec![(0, 1)], "matching tyre should mate onto wheel rim");
    let r_wheel_bad = check_model(&atlas, &[at_pos("9620", [0.0, 0.0, 0.0]), at_pos("9622", [0.0, 0.0, 0.0])], 0.35);
    assert!(r_wheel_bad.joints.is_empty(), "oversized tyre bore must not mate smaller rim");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_free_connectors_corridor_and_filters() {
    let dir = temp_dir("free-conn");
    // A vertical wall (x in [-4, 4]) with a through PinHole along X centered at (0, 0, 0), half_len=4
    // (using inverted 4-4cyli.dat of radius 6 along X from x=-4 to x=+4)
    let beam = format!(
        "0 Beam With Hole\n0 BFC CERTIFY CCW\n{}\
         0 BFC INVERTNEXT\n1 16 -4 0 0 0 -8 0 6 0 0 0 0 6 4-4cyli.dat\n",
        closed_box(-4.0, 4.0, 8.0, 20.0, -8.0, 8.0)
    );
    let blocker = format!("0 Blocker\n{}", closed_box(-5.0, 5.0, -10.0, 10.0, -10.0, 10.0));
    fs::write(dir.join("parts/9700.dat"), beam).unwrap();
    fs::write(dir.join("parts/9701.dat"), blocker).unwrap();

    let atlas_path = dir.join("test.atlas");
    build_atlas(&LDrawLibrary::open(&[&dir]).unwrap(), None, &atlas_path, &BuildConfig::default()).unwrap();
    let atlas = Atlas::open(&atlas_path).unwrap();

    // Unblocked beam: both +X and -X mouths are clear
    let rep_both = free_connectors(
        &atlas,
        &[at_pos("9700", [0.0, 0.0, 0.0])],
        &FreeConnectorsQuery {
            kinds: vec![ConnectorKind::PinHole],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep_both.clear_count, 1);
    assert_eq!(rep_both.connectors[0].clear_dirs.len(), 2);

    // Block +X mouth with blocker centered at x = 14 (covers [9, 19]) -> only -X mouth stays clear!
    let rep_one = free_connectors(
        &atlas,
        &[at_pos("9700", [0.0, 0.0, 0.0]), at_pos("9701", [14.0, 0.0, 0.0])],
        &FreeConnectorsQuery {
            kinds: vec![ConnectorKind::PinHole],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep_one.clear_count, 1);
    assert_eq!(rep_one.connectors[0].clear_dirs.len(), 1);
    assert!(rep_one.connectors[0].clear_dirs[0][0] < -0.9);

    // Block BOTH mouths (+14 and -14) -> zero clear PinHoles!
    let rep_none = free_connectors(
        &atlas,
        &[
            at_pos("9700", [0.0, 0.0, 0.0]),
            at_pos("9701", [14.0, 0.0, 0.0]),
            at_pos("9701", [-14.0, 0.0, 0.0]),
        ],
        &FreeConnectorsQuery {
            kinds: vec![ConnectorKind::PinHole],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep_none.clear_count, 0);

    // Region filter excludes the connector at (0, 0, 0)
    let rep_reg = free_connectors(
        &atlas,
        &[at_pos("9700", [0.0, 0.0, 0.0])],
        &FreeConnectorsQuery {
            region: [[Some(50.0), None, None], [None, None, None]],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep_reg.clear_count, 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_solve_two_pins_and_pin_and_link_pythagorean() {
    // 3-4-5 Pythagorean beam triangle: 100 LDU beam from (0,0,0) to (60,80,0) -> angle = atan2(80,60) = 53.1301 deg
    let sols = solve_two_pins(&TwoPinsQuery {
        local_a: [0.0, 0.0, 0.0],
        local_b: [100.0, 0.0, 0.0],
        frame_a: [0.0, 0.0, 0.0],
        frame_b: [60.0, 80.0, 0.0],
        plane_normal: [0.0, 0.0, 1.0],
        base_rot: None,
        allow_swap: true,
        max_mismatch_ldu: 1.0,
    })
    .unwrap();
    assert_eq!(sols.len(), 2);
    assert!((sols[0].angle_deg - 53.1301).abs() < 0.01);
    assert!(sols[0].error_a_ldu < 1e-3 && sols[0].error_b_ldu < 1e-3);

    // Reject spacing mismatch > tolerance
    let none = solve_two_pins(&TwoPinsQuery {
        local_a: [0.0, 0.0, 0.0],
        local_b: [100.0, 0.0, 0.0],
        frame_a: [0.0, 0.0, 0.0],
        frame_b: [90.0, 0.0, 0.0],
        plane_normal: [0.0, 0.0, 1.0],
        base_rot: None,
        allow_swap: false,
        max_mismatch_ldu: 2.0,
    })
    .unwrap();
    assert!(none.is_empty());

    // Pin-and-link: pivot at (0,0,0), attach arm 60 LDU along +X, frame anchor at (80, 0, 0).
    // With a 6L beam (100 LDU), triangle (60, 80, 100) has 90 deg at pivot -> sin(attach angle) = 80/100 = 0.8!
    let links = solve_pin_and_link(&PinAndLinkQuery {
        local_pivot: [0.0, 0.0, 0.0],
        local_attach: [60.0, 0.0, 0.0],
        frame_pivot: [0.0, 0.0, 0.0],
        frame_anchors: vec![[80.0, 0.0, 0.0]],
        plane_normal: [0.0, 0.0, 1.0],
        base_rot: None,
        target_angle_deg: Some(90.0),
        angle_range_deg: Some([0.0, 180.0]),
        link_lengths_ldu: Vec::new(),
        max_mismatch_ldu: 0.5,
        top: 10,
    })
    .unwrap();
    assert!(!links.is_empty());
    let best = &links[0];
    assert!((best.angle_deg - 90.0).abs() < 0.05, "expected 90 deg, got {}", best.angle_deg);
    assert!((best.link_length_ldu - 100.0).abs() < 0.05);
    assert!((best.stiffness - 0.8).abs() < 0.01, "expected sin(attach)=0.8, got {}", best.stiffness);
    assert!(best.mismatch_ldu < 1e-4);

    // And when the 90-degree angle is AT the attach joint (arm=60, link=80, anchor at 100), stiffness == 1.0!
    let ortho = solve_pin_and_link(&PinAndLinkQuery {
        local_pivot: [0.0, 0.0, 0.0],
        local_attach: [60.0, 0.0, 0.0],
        frame_pivot: [0.0, 0.0, 0.0],
        frame_anchors: vec![[100.0, 0.0, 0.0]],
        plane_normal: [0.0, 0.0, 1.0],
        base_rot: None,
        target_angle_deg: Some(53.13),
        angle_range_deg: Some([0.0, 90.0]),
        link_lengths_ldu: vec![80.0],
        max_mismatch_ldu: 0.5,
        top: 5,
    })
    .unwrap();
    assert!(!ortho.is_empty() && (ortho[0].stiffness - 1.0).abs() < 0.01);
}

#[test]
fn test_solve_ball_mount_tripod_two_ball_cone_and_obstacles() {
    let dir = temp_dir("ball-mount");
    // Panel block extending to y = +20..+35 (so at roll=0 it sits at y = +20..+35)
    let panel_block = format!("0 Panel\n{}", closed_box(-10.0, 10.0, 18.0, 34.0, -10.0, 10.0));
    let obstacle = format!("0 Chassis\n{}", closed_box(-12.0, 12.0, 20.0, 36.0, -12.0, 12.0));
    fs::write(dir.join("parts/9800.dat"), panel_block).unwrap();
    fs::write(dir.join("parts/9801.dat"), obstacle).unwrap();
    let atlas_path = dir.join("test.atlas");
    build_atlas(&LDrawLibrary::open(&[&dir]).unwrap(), None, &atlas_path, &BuildConfig::default()).unwrap();
    let atlas = Atlas::open(&atlas_path).unwrap();

    // 1. 3-ball rigid tripod exact pose recovery
    let true_rot = Mat3::from_rotation_y(0.45) * Mat3::from_rotation_x(-0.3) * Mat3::from_rotation_z(0.2);
    let true_pos = Vec3::new(35.0, -120.0, 80.0);
    let local_pts = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(40.0, 0.0, 0.0),
        Vec3::new(15.0, 30.0, 10.0),
    ];
    let frame_sockets: Vec<FrameBallSocket> = local_pts
        .iter()
        .map(|&p| FrameBallSocket {
            pos: (true_rot * p + true_pos).to_array(),
            opening: [0.0; 3],
            side_axis: [0.0; 3],
        })
        .collect();
    let panel_anchors: Vec<PanelBallAnchor> = local_pts
        .iter()
        .map(|&p| PanelBallAnchor {
            pos: p.to_array(),
            neck_dir: [0.0; 3],
        })
        .collect();
    let tri_sols = solve_ball_mount(
        &atlas,
        &BallMountQuery {
            target_rot: mat3_to_row_major(true_rot),
            target_pos: true_pos.to_array(),
            panel_anchors,
            frame_sockets,
            panel_parts: Vec::new(),
            obstacles: Vec::new(),
            mode: "three_ball".into(),
            max_side_angle_deg: 38.0,
            max_pair_error_ldu: 1.0,
            roll_step_deg: 5.0,
            tolerance_ldu: 0.35,
            max_overlap_ldu: 0.0,
            top: 5,
        },
    )
    .unwrap();
    assert!(!tri_sols.is_empty());
    assert_eq!(tri_sols[0].kind, "three_ball");
    assert!(tri_sols[0].max_ball_error_ldu < 1e-3);
    assert!(tri_sols[0].pose_shift_ldu < 1e-2 && tri_sols[0].pose_tilt_deg < 0.05);

    // 2. 38-degree sideways socket-plate jaw cone enforcement
    let cone_test = |angle_deg: f32| {
        let (s, c) = angle_deg.to_radians().sin_cos();
        // Neck tilts toward +X (`side_axis`) from opening `-Z`
        let neck = [s, 0.0, -c];
        solve_ball_mount(
            &atlas,
            &BallMountQuery {
                target_rot: EYE,
                target_pos: [0.0; 3],
                panel_anchors: vec![
                    PanelBallAnchor { pos: [0.0, 0.0, 0.0], neck_dir: neck },
                    PanelBallAnchor { pos: [0.0, 40.0, 0.0], neck_dir: neck },
                ],
                frame_sockets: vec![
                    FrameBallSocket { pos: [0.0, 0.0, 0.0], opening: [0.0, 0.0, -1.0], side_axis: [1.0, 0.0, 0.0] },
                    FrameBallSocket { pos: [0.0, 40.0, 0.0], opening: [0.0, 0.0, -1.0], side_axis: [1.0, 0.0, 0.0] },
                ],
                panel_parts: Vec::new(),
                obstacles: Vec::new(),
                mode: "two_ball".into(),
                max_side_angle_deg: 38.0,
                max_pair_error_ldu: 1.0,
                roll_step_deg: 5.0,
                tolerance_ldu: 0.35,
                max_overlap_ldu: 0.0,
                top: 5,
            },
        )
        .unwrap()
    };
    let ok30 = cone_test(30.0);
    assert!(!ok30.is_empty(), "30 deg sideways tilt must pass 38-deg socket cone");
    assert!((ok30[0].max_side_angle_deg - 30.0).abs() < 1.0);
    // 3-ball control: 30-deg sideways tilt passes, 45-deg sideways tilt is rejected by 38-deg cone!
    let (s30, c30) = 30f32.to_radians().sin_cos();
    let ok30_tri = solve_ball_mount(
        &atlas,
        &BallMountQuery {
            target_rot: EYE,
            target_pos: [0.0; 3],
            panel_anchors: vec![
                PanelBallAnchor { pos: [0.0, 0.0, 0.0], neck_dir: [s30, 0.0, -c30] },
                PanelBallAnchor { pos: [40.0, 0.0, 0.0], neck_dir: [0.0, 0.0, -1.0] },
                PanelBallAnchor { pos: [0.0, 40.0, 0.0], neck_dir: [0.0, 0.0, -1.0] },
            ],
            frame_sockets: vec![
                FrameBallSocket { pos: [0.0, 0.0, 0.0], opening: [0.0, 0.0, -1.0], side_axis: [1.0, 0.0, 0.0] },
                FrameBallSocket { pos: [40.0, 0.0, 0.0], opening: [0.0, 0.0, -1.0], side_axis: [1.0, 0.0, 0.0] },
                FrameBallSocket { pos: [0.0, 40.0, 0.0], opening: [0.0, 0.0, -1.0], side_axis: [1.0, 0.0, 0.0] },
            ],
            panel_parts: Vec::new(),
            obstacles: Vec::new(),
            mode: "three_ball".into(),
            max_side_angle_deg: 38.0,
            max_pair_error_ldu: 1.0,
            roll_step_deg: 5.0,
            tolerance_ldu: 0.35,
            max_overlap_ldu: 0.0,
            top: 5,
        },
    )
    .unwrap();
    assert!(!ok30_tri.is_empty(), "30-deg sideways tilt must pass 3-ball 38-deg cone");

    let (s45, c45) = 45f32.to_radians().sin_cos();
    let rej45 = solve_ball_mount(
        &atlas,
        &BallMountQuery {
            target_rot: EYE,
            target_pos: [0.0; 3],
            panel_anchors: vec![
                PanelBallAnchor { pos: [0.0, 0.0, 0.0], neck_dir: [s45, 0.0, -c45] },
                PanelBallAnchor { pos: [40.0, 0.0, 0.0], neck_dir: [0.0, 0.0, -1.0] },
                PanelBallAnchor { pos: [0.0, 40.0, 0.0], neck_dir: [0.0, 0.0, -1.0] },
            ],
            frame_sockets: vec![
                FrameBallSocket { pos: [0.0, 0.0, 0.0], opening: [0.0, 0.0, -1.0], side_axis: [1.0, 0.0, 0.0] },
                FrameBallSocket { pos: [40.0, 0.0, 0.0], opening: [0.0, 0.0, -1.0], side_axis: [1.0, 0.0, 0.0] },
                FrameBallSocket { pos: [0.0, 40.0, 0.0], opening: [0.0, 0.0, -1.0], side_axis: [1.0, 0.0, 0.0] },
            ],
            panel_parts: Vec::new(),
            obstacles: Vec::new(),
            mode: "three_ball".into(),
            max_side_angle_deg: 38.0,
            max_pair_error_ldu: 1.0,
            roll_step_deg: 5.0,
            tolerance_ldu: 0.35,
            max_overlap_ldu: 0.0,
            top: 5,
        },
    )
    .unwrap();
    assert!(rej45.is_empty(), "45-deg sideways neck tilt must be rejected by 38-deg cone");

    // 3. 2-ball + 1-DOF roll sweep avoiding an obstacle blocking roll = 0!
    // Balls lie along X at (-20, 0, 0) and (+20, 0, 0); panel block sits at y = 18..34,
    // which collides directly with obstacle 9801 at (0, 0, 0) (y = 20..36) at roll = 0.
    // Rolling around X swings the panel block clear!
    let roll_sols = solve_ball_mount(
        &atlas,
        &BallMountQuery {
            target_rot: EYE,
            target_pos: [0.0; 3],
            panel_anchors: vec![
                PanelBallAnchor { pos: [-20.0, 0.0, 0.0], neck_dir: [0.0; 3] },
                PanelBallAnchor { pos: [20.0, 0.0, 0.0], neck_dir: [0.0; 3] },
            ],
            frame_sockets: vec![
                FrameBallSocket { pos: [-20.0, 0.0, 0.0], opening: [0.0; 3], side_axis: [0.0; 3] },
                FrameBallSocket { pos: [20.0, 0.0, 0.0], opening: [0.0; 3], side_axis: [0.0; 3] },
            ],
            panel_parts: vec![at_pos("9800", [0.0, 0.0, 0.0])],
            obstacles: vec![at_pos("9801", [0.0, 0.0, 0.0])],
            mode: "two_ball".into(),
            max_side_angle_deg: 38.0,
            max_pair_error_ldu: 1.0,
            roll_step_deg: 5.0,
            tolerance_ldu: 0.35,
            max_overlap_ldu: 0.0,
            top: 5,
        },
    )
    .unwrap();
    assert!(!roll_sols.is_empty(), "2-ball roll sweep should roll clear of obstacle");
    assert_eq!(roll_sols[0].max_overlap_ldu, 0.0);
    assert!(roll_sols[0].pose_tilt_deg > 20.0, "expected non-zero roll around X, got {}", roll_sols[0].pose_tilt_deg);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_check_sweep_steering_fork_clearance() {
    let dir = temp_dir("sweep");
    // Steering fork arm extending along -Z from (0, 0, 0) to (0, 0, -60), half-width 5 in X
    fs::write(dir.join("parts/9850.dat"), format!("0 Fork Arm\n{}", closed_box(-5.0, 5.0, -5.0, 5.0, -60.0, 0.0))).unwrap();
    // Side fairing wall at x in [24, 34], z in [-65, -45]:
    // At 0 deg: fork is at x in [-5, 5] -> clear!
    // At 15 deg: tip x = 60 * sin(15) = 15.5 (+5 = 20.5 < 24) -> clear!
    // At 25 deg: tip x = 60 * sin(25) = 25.4 (+5 = 30.4 > 24) -> hits fairing wall!
    fs::write(dir.join("parts/9851.dat"), format!("0 Fairing Wall\n{}", closed_box(24.0, 34.0, -10.0, 10.0, -65.0, -45.0))).unwrap();
    let atlas_path = dir.join("test.atlas");
    build_atlas(&LDrawLibrary::open(&[&dir]).unwrap(), None, &atlas_path, &BuildConfig::default()).unwrap();
    let atlas = Atlas::open(&atlas_path).unwrap();

    let model = vec![at_pos("9850", [0.0, 0.0, 0.0]), at_pos("9851", [0.0, 0.0, 0.0])];
    let rep = check_sweep(
        &atlas,
        &model,
        &SweepQuery {
            moving_indices: vec![0],
            pivot: [0.0, 0.0, 0.0],
            axis: [0.0, 1.0, 0.0],
            angle_min_deg: -30.0,
            angle_max_deg: 30.0,
            steps: 25, // 2.5 deg steps
            tolerance_ldu: 0.35,
        },
    )
    .unwrap();
    assert!(!rep.clear);
    assert!(rep.safe_min_deg <= -15.0 && rep.safe_max_deg >= 15.0, "safe=[{}, {}]", rep.safe_min_deg, rep.safe_max_deg);
    assert!(rep.safe_min_deg > -25.0 || rep.safe_max_deg < 25.0, "should hit before +/-25 deg: safe=[{}, {}]", rep.safe_min_deg, rep.safe_max_deg);
    assert!(rep.worst_overlap_ldu > 2.0);
    assert_eq!(rep.hits.len(), 1);
    assert_eq!((rep.hits[0].moving_idx, rep.hits[0].static_idx), (0, 1));

    // Move fairing out of reach -> full sweep clear
    let clear_model = vec![at_pos("9850", [0.0, 0.0, 0.0]), at_pos("9851", [30.0, 0.0, 0.0])];
    let rep_ok = check_sweep(
        &atlas,
        &clear_model,
        &SweepQuery {
            moving_indices: vec![0],
            pivot: [0.0, 0.0, 0.0],
            axis: [0.0, 1.0, 0.0],
            angle_min_deg: -30.0,
            angle_max_deg: 30.0,
            steps: 25,
            tolerance_ldu: 0.35,
        },
    )
    .unwrap();
    assert!(rep_ok.clear);
    assert_eq!((rep_ok.safe_min_deg, rep_ok.safe_max_deg), (-30.0, 30.0));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_check_mobility_mechanism_dofs() {
    let dir = temp_dir("mobility");
    let write_part = |id: &str, text: String| {
        fs::write(dir.join(format!("parts/{id}.dat")), text).unwrap();
    };
    fs::write(dir.join("p/axle.dat"), "0 Axle\n3 16 6 0 0 -6 0 0 0 1 0\n3 16 0 0 6 0 0 -6 0 1 0\n").unwrap();
    fs::write(dir.join("p/axlehol8.dat"), "0 Axle Hole\n3 16 6 0 0 -6 0 0 0 1 0\n3 16 0 0 6 0 0 -6 0 1 0\n").unwrap();

    // Helper: pin hole cylinder along Z (length 10, z in [-5, 5], det > 0) at (x, y)
    let hole_z = |x: f32, y: f32| {
        format!("0 BFC INVERTNEXT\n1 16 {x} {y} -5 6 0 0 0 0 -6 0 10 0 4-4cyli.dat\n")
    };
    // Helper: pin cylinder along Z (length 20, z in [-10, 10], det > 0) at (x, y)
    let pin_z = |x: f32, y: f32| {
        format!("1 16 {x} {y} -10 6 0 0 0 0 -6 0 20 0 4-4cyli.dat\n")
    };

    // Beams with holes at (0, 0) and (L, 0) along X (numeric canonical IDs so default atlas bakes them!)
    // 9900 = b60, 9901 = b80, 9902 = b100, 9903 = pin, 9904 = ball, 9905 = sock, 9906 = ax, 9907 = axh
    write_part(
        "9900",
        format!("0 Beam 60\n0 BFC CERTIFY CCW\n{}{}{}", closed_box(-5.0, 65.0, -5.0, 5.0, -4.0, 4.0), hole_z(0.0, 0.0), hole_z(60.0, 0.0)),
    );
    write_part(
        "9901",
        format!("0 Beam 80\n0 BFC CERTIFY CCW\n{}{}{}", closed_box(-5.0, 85.0, -5.0, 5.0, -4.0, 4.0), hole_z(0.0, 0.0), hole_z(80.0, 0.0)),
    );
    write_part(
        "9902",
        format!("0 Beam 100\n0 BFC CERTIFY CCW\n{}{}{}", closed_box(-5.0, 105.0, -5.0, 5.0, -4.0, 4.0), hole_z(0.0, 0.0), hole_z(100.0, 0.0)),
    );
    write_part(
        "9903",
        format!("0 Pin\n0 BFC CERTIFY CCW\n{}{}", closed_box(-4.0, 4.0, -4.0, 4.0, -2.0, 2.0), pin_z(0.0, 0.0)),
    );
    // Tow ball + socket
    write_part(
        "9904",
        format!("0 Ball\n0 BFC CERTIFY CCW\n{}1 16 0 0 0 8 0 0 0 8 0 0 0 8 8-8sphe.dat\n", closed_box(-20.0, -10.0, -5.0, 5.0, -5.0, 5.0)),
    );
    write_part(
        "9905",
        format!("0 Socket\n0 BFC CERTIFY CCW\n{}1 16 0 0 0 1 0 0 0 1 0 0 0 1 joint8socket1.dat\n", closed_box(10.0, 20.0, -5.0, 5.0, -5.0, 5.0)),
    );
    // Axle + axle-hole sliding collar
    write_part(
        "9906",
        format!("0 Axle\n0 BFC CERTIFY CCW\n{}1 16 0 0 0 1 0 0 0 60 0 0 0 1 axle.dat\n", closed_box(-3.0, 3.0, 0.0, 60.0, -3.0, 3.0)),
    );
    write_part(
        "9907",
        format!("0 Axle Hole\n0 BFC CERTIFY CCW\n{}0 BFC INVERTNEXT\n1 16 0 0 0 1 0 0 0 16 0 0 0 1 axlehol8.dat\n", closed_box(10.0, 20.0, 0.0, 16.0, -5.0, 5.0)),
    );

    let atlas_path = dir.join("test.atlas");
    build_atlas(&LDrawLibrary::open(&[&dir]).unwrap(), None, &atlas_path, &BuildConfig::default()).unwrap();
    let atlas = Atlas::open(&atlas_path).unwrap();

    // 1. Single pinned swingarm: ground 9901 + pin 9903 + arm 9900
    let rot_z90 = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let single_arm = vec![
        at_pos("9901", [0.0, 0.0, 0.0]),           // 0: ground
        at_pos("9903", [0.0, 0.0, 5.0]),           // 1: pivot pin (bridges z=0 and z=10)
        placed("9900", rot_z90, [0.0, 0.0, 10.0]), // 2: swinging arm
    ];
    let mob_arm = check_mobility(
        &atlas,
        &single_arm,
        &MobilityQuery {
            ground_indices: vec![0],
            friction_pins_rigid: false,
            ..Default::default()
        },
    )
    .unwrap();
    // Arm has 1 hinge DOF + pin has 1 free self-spin DOF = 2 DOFs total; with friction_pins_rigid -> 0 DOFs!
    assert_eq!(mob_arm.free_dofs, 2, "single pinned arm + spinning pin = 2 DOFs, got {:?}", mob_arm);
    let mob_arm_rigid = check_mobility(
        &atlas,
        &single_arm,
        &MobilityQuery {
            ground_indices: vec![0],
            friction_pins_rigid: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(mob_arm_rigid.free_dofs, 0, "friction_pins_rigid should lock pinned arm to 0 DOFs");

    // 2. 4-bar parallelogram linkage + 3-4-5 diagonal brace triangulation
    let four_bar = vec![
        at_pos("9901", [0.0, 0.0, 0.0]),            // 0: ground (0,0)-(80,0)
        placed("9900", rot_z90, [0.0, 0.0, 10.0]),  // 1: left rocker (0,0)-(0,60)
        placed("9900", rot_z90, [80.0, 0.0, 10.0]), // 2: right rocker (80,0)-(80,60)
        at_pos("9901", [0.0, 60.0, 20.0]),          // 3: top coupler (0,60)-(80,60)
        at_pos("9903", [0.0, 0.0, 5.0]),            // 4
        at_pos("9903", [80.0, 0.0, 5.0]),           // 5
        at_pos("9903", [0.0, 60.0, 15.0]),          // 6
        at_pos("9903", [80.0, 60.0, 15.0]),         // 7
    ];
    let mob_4bar = check_mobility(
        &atlas,
        &four_bar,
        &MobilityQuery {
            ground_indices: vec![0],
            friction_pins_rigid: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(mob_4bar.free_dofs, 5, "4-bar + 4 pins should have 5 DOFs, got {:?}", mob_4bar);
    assert!(mob_4bar.movable_parts.contains(&3));

    // Add 3-4-5 diagonal brace 9902 from (80, 0, 20) to (0, 60, 20)
    let mut truss = four_bar.clone();
    let (s, c) = 60f32.atan2(-80.0).sin_cos();
    let rot_diag = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
    truss.push(placed("9902", rot_diag, [80.0, 0.0, 20.0])); // 8: diagonal brace at z=20
    truss.push(at_pos("9903", [80.0, 0.0, 15.0]));           // 9
    let mob_truss = check_mobility(
        &atlas,
        &truss,
        &MobilityQuery {
            ground_indices: vec![0],
            friction_pins_rigid: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(mob_truss.free_dofs, 5, "triangulated truss should only have 5 pin self-spin DOFs, got {:?}", mob_truss);
    assert!(
        !mob_truss.movable_parts.contains(&3) && !mob_truss.movable_parts.contains(&1),
        "triangulated truss beams must be locked to ground! movable={:?}",
        mob_truss.movable_parts
    );

    // 3. Tow ball joint = exactly 3 spherical rotation DOFs!
    let mob_ball = check_mobility(
        &atlas,
        &[at_pos("9904", [0.0, 0.0, 0.0]), at_pos("9905", [0.0, 0.0, 0.0])],
        &MobilityQuery {
            ground_indices: vec![0],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(mob_ball.free_dofs, 3, "ball joint must have 3 DOFs, got {:?}", mob_ball);

    // 4. Axle in axle-hole = exactly 1 axial translation DOF!
    let mob_ax = check_mobility(
        &atlas,
        &[at_pos("9906", [0.0, 0.0, 0.0]), at_pos("9907", [0.0, 20.0, 0.0])],
        &MobilityQuery {
            ground_indices: vec![0],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(mob_ax.free_dofs, 1, "axle in axle-hole must have 1 sliding DOF, got {:?}", mob_ax);
    assert_eq!(mob_ax.modes[0].kind, "translation");

    // 5. Ground + completely disconnected part = 6 rigid-body DOFs (and floating_bodies == 1)!
    let mob_free = check_mobility(
        &atlas,
        &[at_pos("9901", [0.0, 0.0, 0.0]), at_pos("9900", [200.0, 0.0, 0.0])],
        &MobilityQuery {
            ground_indices: vec![0],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(mob_free.free_dofs, 6, "disconnected part must have 6 DOFs, got {:?}", mob_free);
    assert_eq!(mob_free.floating_bodies, 1);

    // 6. H1 regression: adjacent pin-joiner-pin chain (beam Z - pin X - joiner Y - pin V - beam W)
    //    Build a coaxial 1-hole sleeve/joiner `9908` bridging two collinear pins along Z, PLUS a
    //    second direct pin at x = 80 so beam Z and beam W form a rigid pair!
    //    Previously eliminating pin X, joiner Y, pin V in one pass dropped all constraints at x = 0!
    write_part(
        "9908",
        format!(
            "0 Coaxial Pin Joiner\n0 BFC CERTIFY CCW\n{}{}",
            closed_box(-4.0, 4.0, -4.0, 4.0, -8.0, 8.0),
            format!("0 BFC INVERTNEXT\n1 16 0 0 -10 6 0 0 0 0 -6 0 20 0 4-4cyli.dat\n")
        ),
    );
    let atlas_path2 = dir.join("test2.atlas");
    build_atlas(&LDrawLibrary::open(&[&dir]).unwrap(), None, &atlas_path2, &BuildConfig::default()).unwrap();
    let atlas2 = Atlas::open(&atlas_path2).unwrap();

    let joiner_chain = vec![
        at_pos("9901", [0.0, 0.0, 0.0]),   // 0: beam Z (ground, holes at x=0 and x=80, z=0)
        at_pos("9903", [0.0, 0.0, 5.0]),   // 1: pin X (bridges z=0..10 at x=0)
        at_pos("9908", [0.0, 0.0, 15.0]),  // 2: coaxial pin joiner Y (hole z=5..25 at x=0)
        at_pos("9903", [0.0, 0.0, 25.0]),  // 3: pin V (bridges z=15..35 at x=0)
        at_pos("9901", [0.0, 0.0, 30.0]),  // 4: beam W (holes at x=0 and x=80, z=30)
        at_pos("9903", [80.0, 0.0, 5.0]),  // 5: second column pin at x=80
        at_pos("9908", [80.0, 0.0, 15.0]), // 6: second joiner at x=80
        at_pos("9903", [80.0, 0.0, 25.0]), // 7: second column pin at x=80
    ];
    let mob_chain = check_mobility(
        &atlas2,
        &joiner_chain,
        &MobilityQuery {
            ground_indices: vec![0],
            friction_pins_rigid: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        !mob_chain.movable_parts.contains(&4),
        "H1 regression: beam W must stay rigidly locked to beam Z through pin-joiner-pin chain! movable={:?}",
        mob_chain.movable_parts
    );
    // Only the 6 coaxial connectors (1,2,3,5,6,7) spin around their own Z axes -> 6 DOFs total!
    assert_eq!(mob_chain.free_dofs, 6, "expected 6 local connector spin DOFs, got {:?}", mob_chain);

    // 7. M11 regression: translation invariance far from world origin (+5000, -3000, +4000 LDU)
    let shift = [5000.0, -3000.0, 4000.0];
    let far_frame: Vec<PlacedPart> = joiner_chain
        .iter()
        .map(|p| PlacedPart {
            pos: [p.pos[0] + shift[0], p.pos[1] + shift[1], p.pos[2] + shift[2]],
            ..p.clone()
        })
        .collect();
    let mob_far = check_mobility(
        &atlas2,
        &far_frame,
        &MobilityQuery {
            ground_indices: vec![0],
            friction_pins_rigid: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(mob_far.free_dofs, mob_chain.free_dofs);
    assert!(!mob_far.movable_parts.contains(&4));

    let _ = fs::remove_dir_all(&dir);
}
