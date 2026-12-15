"""Unified 120-episode Real-to-Sim Preparation & Parallel MuJoCo Replay Pipeline.

Handles BOTH:
  - OpenYAM-teleop-idm (6 episodes with joints.json + frames/)
  - OpenYAM-recordings (114 recordings with states.jsonl + recording.mp4 + task.json)

For every episode (successes AND failures):
  1. Extracts 36 synced keyframes from recording.mp4 (or frames/).
  2. Builds a per-episode clean real office background plate from frame 0.
  3. Automatically detects target object type from instruction and its true (x, y)
     tabletop position via calibrated cam_chest HSV color-blob ray-plane projection
     (refining to FK grasp point only if the arm actually closes within 7 cm, so
     failed/missed episodes faithfully reproduce the miss in MuJoCo!).
  4. Replays the exact measured 14-DoF joint trajectory in MuJoCo 4.0.1 (16-way parallel)
     and exports synced body/geom/camera states + physical lift diagnostics.
"""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageFilter
from scipy.spatial.transform import Rotation

from batch_replay_episodes import EPISODE_CONFIGS, map_gripper_cmd, snapshot_frame
from build_openyam_scene import ROOT, build_spec


REC_ROOT = ROOT / "all_recordings"
TELEOP_ROOT = ROOT / "real_episodes"
BATCH_OUT = ROOT / "all_reconstructions"
TARGET_FRAMES = 32  # 32 evenly spaced frames per episode (4s @ 8fps summary video)


# Exact hand-verified configs for the 2 newly discovered teleop-idm episodes
EXTRA_TELEOP_CONFIGS: dict[str, dict] = {
    "3333333_dino_chain": {
        "cam_chest_pos": [0.04, 0.0, 0.56],
        "cam_chest_pitch_deg": 46.0,
        "grommets_x": [0.42, 0.60],
        "arm_gravcomp": True,
        "arm_kp_scale": 3.0,
        "exclude_lr_fingers": True,
        "objects": {
            "itoen_bottle": {"kind": "itoen_bottle", "pos": [0.515, -0.055, 0.001], "mat": "itoen"},
            "peach_bowl": {"kind": "bowl", "pos": [0.62, -0.23, 0.001], "mat": "peach_bowl"},
            "blue_bowl": {"kind": "bowl", "pos": [0.60, -0.38, 0.001], "mat": "blue_bowl"},
            "coke_can_1": {"kind": "coke_can", "pos": [0.78, -0.15, 0.001], "mat": "coke_red"},
            "sprite_can": {"kind": "sprite_can", "pos": [0.76, -0.31, 0.001], "mat": "sprite_green"},
            "coke_can_2": {"kind": "coke_can", "pos": [0.82, -0.33, 0.001], "mat": "coke_red"},
        },
        "static_props": {
            "white_mouse": [0.73, 0.02, 0.015],
            "black_mouse": [0.75, -0.10, 0.015],
            "paper_stack": [0.68, -0.34, 0.001],
        },
    },
    "444444444": {
        "cam_chest_pos": [0.04, 0.0, 0.56],
        "cam_chest_pitch_deg": 46.0,
        "grommets_x": [0.42, 0.60],
        "objects": {
            "white_mouse": {"kind": "mouse", "pos": [0.474, -0.201, 0.001], "mat": "white_mouse", "euler_z_deg": 13.5},
            "coke_can_1": {"kind": "coke_can", "pos": [0.50, 0.16, 0.001], "mat": "coke_red"},
            "coke_can_2": {"kind": "coke_can", "pos": [0.72, -0.01, 0.001], "mat": "coke_red"},
            "sprite_can": {"kind": "sprite_can", "pos": [0.78, 0.13, 0.001], "mat": "sprite_green"},
            "yellow_bowl": {"kind": "bowl", "pos": [0.69, -0.20, 0.001], "mat": "yellow_bowl"},
            "gray_box": {"kind": "gray_box", "pos": [0.57, -0.37, 0.001], "mat": "gray_box"},
            "blue_bowl": {"kind": "bowl", "pos": [0.56, 0.34, 0.001], "mat": "blue_bowl"},
        },
        "static_props": {"white_mouse": None, "black_mouse": None, "paper_stack": [0.70, -0.30, 0.001]},
    },
}


def parse_target_objects(instruction: str) -> list[tuple[str, str, str]]:
    """Parse (obj_name, kind, mat_key) list from natural language instruction."""
    s = instruction.lower()
    objs: list[tuple[str, str, str]] = []
    if "open the lid" in s or "green bottle" in s or "tea" in s:
        objs.append(("itoen_bottle", "itoen_bottle", "itoen"))
    if "white mouse" in s:
        objs.append(("white_mouse", "mouse", "white_mouse"))
    if "black mouse" in s:
        objs.append(("black_mouse", "mouse", "black_mouse"))
    if "red can" in s or "cola" in s or "coke" in s:
        objs.append(("coke_can", "coke_can", "coke_red"))
    if "green can" in s or "sprite" in s:
        objs.append(("sprite_can", "sprite_can", "sprite_green"))
    if "yellow cup" in s or "tan cup" in s or "beige cup" in s:
        objs.append(("tan_cup", "cup", "tan_cup"))
    if "green cup" in s:
        objs.append(("green_cup", "cup", "green_cup"))
    if "pink cup" in s or "red cup" in s:
        objs.append(("coral_cup", "cup", "coral_cup"))
    if "egg" in s:
        objs.append(("brown_egg", "egg", "brown_egg"))
    if "stack the bowls" in s:
        objs.append(("peach_bowl", "bowl", "peach_bowl"))
        objs.append(("blue_bowl", "bowl", "blue_bowl"))
    else:
        if "blue bowl" in s:
            objs.append(("blue_bowl", "bowl", "blue_bowl"))
        if "yellow bowl" in s:
            objs.append(("yellow_bowl", "bowl", "yellow_bowl"))
        if "orange bowl" in s or "peach bowl" in s or "coral bowl" in s or "pink bowl" in s:
            objs.append(("peach_bowl", "bowl", "peach_bowl"))
    if "pink plate" in s or "plate" in s:
        objs.append(("pink_plate", "plate", "pink_plate"))
    if "shirt" in s or "hoodie" in s or "fold" in s or "cloth" in s:
        objs.append(("grey_cloth", "cloth", "grey_cloth"))
    if "nai loong" in s or "nailoong" in s or "loong" in s or "doll" in s or "dino" in s or "plush" in s:
        objs.append(("yellow_doll", "plush_dino", "yellow_dino"))
    if not objs:
        objs.append(("target_obj", "coke_can", "coke_red"))
    return objs


def cam_chest_ray_to_z(u: float, v: float, W: int, H: int, z_plane: float = 0.04, pitch_deg: float = 46.0) -> tuple[float, float] | None:
    """Back-project pixel (u, v) from cam_chest onto horizontal plane z = z_plane."""
    cam_pos = np.array([0.04, 0.0, 0.56])
    p = math.radians(pitch_deg)
    sp, cp = math.sin(p), math.cos(p)
    # cam_x = [0, -1, 0], cam_y = [sp, 0, cp], cam_z = [-cp, 0, sp]
    R = np.array([[0.0, sp, -cp], [-1.0, 0.0, 0.0], [0.0, cp, sp]])
    fovy = 65.88
    fy = (H / 2.0) / math.tan(math.radians(fovy) / 2.0)
    d_cam = np.array([(u - W / 2.0) / fy, -(v - H / 2.0) / fy, -1.0])
    d_world = R @ d_cam
    if abs(d_world[2]) < 1e-6:
        return None
    t = (z_plane - cam_pos[2]) / d_world[2]
    if t <= 0:
        return None
    pt = cam_pos + t * d_world
    return (float(pt[0]), float(pt[1]))


def detect_object_xy_from_image(img_rgb: np.ndarray, kind: str, mat_key: str) -> tuple[float, float] | None:
    """Fast HSV color-blob centroid detection + ray-plane projection onto tabletop z=0.04."""
    H, W, _ = img_rgb.shape
    arr = img_rgb.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    df = mx - mn
    sat = np.where(mx > 1e-5, df / np.maximum(mx, 1e-5), 0.0)
    # Hue in [0, 360)
    hue = np.zeros_like(mx)
    m_r = (mx == r) & (df > 1e-5)
    m_g = (mx == g) & (df > 1e-5)
    m_b = (mx == b) & (df > 1e-5)
    hue[m_r] = (60.0 * ((g[m_r] - b[m_r]) / df[m_r])) % 360.0
    hue[m_g] = (60.0 * ((b[m_g] - r[m_g]) / df[m_g]) + 120.0) % 360.0
    hue[m_b] = (60.0 * ((r[m_b] - g[m_b]) / df[m_b]) + 240.0) % 360.0

    # Restrict search to tabletop ROI (avoiding top background & bottom arm bases)
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    roi = (yy >= int(H * 0.30)) & (yy <= int(H * 0.92)) & (xx >= int(W * 0.14)) & (xx <= int(W * 0.86))

    if mat_key in ("itoen", "sprite_green", "green_cup"):
        mask = roi & (hue >= 70) & (hue <= 165) & (sat > 0.28) & (mx > 0.25)
    elif mat_key in ("coke_red", "coral_cup", "peach_bowl"):
        mask = roi & ((hue <= 22) | (hue >= 340)) & (sat > 0.38) & (mx > 0.32)
    elif mat_key == "blue_bowl":
        mask = roi & (hue >= 185) & (hue <= 245) & (sat > 0.32) & (mx > 0.18)
    elif mat_key == "yellow_bowl":
        mask = roi & (hue >= 35) & (hue <= 65) & (sat > 0.35) & (mx > 0.45)
    elif mat_key == "pink_plate":
        mask = roi & (hue >= 285) & (hue <= 345) & (sat > 0.22) & (mx > 0.45)
    elif mat_key == "white_mouse":
        mask = roi & (sat < 0.12) & (mx > 0.78) & (yy >= int(H * 0.38)) & (yy <= int(H * 0.82))
    elif mat_key == "tan_cup":
        mask = roi & (hue >= 14) & (hue <= 34) & (sat > 0.34) & (mx > 0.45) & (mx < 0.88)
    elif mat_key == "grey_cloth":
        mask = roi & (sat < 0.15) & (mx > 0.28) & (mx < 0.58)
    else:
        return None

    ys, xs = np.where(mask)
    if len(xs) < 25:
        return None
    u_med, v_med = float(np.median(xs)), float(np.median(ys))
    z_h = 0.08 if kind == "itoen_bottle" else (0.04 if kind in ("coke_can", "sprite_can", "cup") else 0.025)
    xy = cam_chest_ray_to_z(u_med, v_med, W, H, z_plane=z_h)
    if xy is None:
        return None
    x, y = xy
    if 0.20 <= x <= 0.72 and -0.38 <= y <= 0.38:
        return (round(x, 3), round(y, 3))
    return None


def make_clean_plate_from_frame0(frame0_rgb: np.ndarray, out_path: Path) -> None:
    """Build a per-episode clean real office background plate from this recording's own frame 0."""
    W, H = 480, 270
    im = Image.fromarray(frame0_rgb).resize((W, H), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32)

    # Sample clean birch wood color from upper-center-left desk band (between left clutter and center mouse)
    patch = arr[72:105, 165:220]
    # Filter to wood-like pixels in the patch so even if an object is there we get clean warm wood
    wood_ref = np.array([218.0, 195.0, 154.0], dtype=np.float32)
    d = np.linalg.norm(patch - wood_ref[None, None, :], axis=-1)
    good = patch[d < 70.0]
    base_wood = np.median(good, axis=0) if len(good) > 30 else wood_ref

    # Generate subtle wood-grain surface matching base_wood
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    grain = (
        np.sin(yy * 0.45) * 2.5
        + np.sin(yy * 1.15 + xx * 0.01) * 1.5
        + np.sin(xx * 0.04) * 1.0
    )[..., None]
    grad = (1.0 + 0.04 * ((yy - 150.0) / 120.0) - 0.05 * (((xx - 240.0) / 240.0) ** 2))[..., None]
    wood_full = np.clip(base_wood[None, None, :] * grad + grain, 0, 255)

    # Foreground active tabletop mask (y >= 112 inside desk trapezoid)
    mask = np.zeros((H, W), dtype=np.float32)
    for y in range(112, H):
        t = (y - 66) / float(H - 66)
        xl = int(78 * (1 - t) + 5 * t)
        xr = int(362 * (1 - t) + 475 * t)
        mask[y, xl:xr] = 1.0

    # Preserve the 2 real black desk grommets + wooden cable slots
    grom_mask = np.zeros((H, W), dtype=np.float32)
    for (cx, cy, rx, ry) in [(233, 172, 12, 10), (233, 134, 10, 8)]:
        grom_mask[((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0] = 1.0
    grom_mask[(np.abs(yy - 172) <= 2) & (xx >= 190) & (xx <= 288)] = 1.0
    grom_mask[(np.abs(yy - 134) <= 2) & (xx >= 190) & (xx <= 282)] = 1.0

    # Check if grommets in frame 0 are clean (dark in center) before preserving
    m_soft = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=3)), dtype=np.float32)[..., None] / 255.0
    plate = arr * (1.0 - m_soft) + wood_full * m_soft

    # Draw crisp dark grommets & subtle cable slots directly so they are never occluded by frame-0 objects
    for (cx, cy, rx, ry) in [(233, 172, 11, 8), (233, 134, 9, 7)]:
        g_ell = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0)
        plate[g_ell] = np.array([28.0, 26.0, 24.0], dtype=np.float32)
    slot1 = (np.abs(yy - 172) <= 1) & (xx >= 182) & (xx <= 284) & (np.abs(xx - 233) > 11)
    slot2 = (np.abs(yy - 134) <= 1) & (xx >= 190) & (xx <= 276) & (np.abs(xx - 233) > 9)
    plate[slot1 | slot2] = plate[slot1 | slot2] * 0.65

    Image.fromarray(np.clip(plate, 0, 255).astype(np.uint8)).save(out_path)


def _mouse_model() -> str:
    """OPENYAM_MOUSE: v2 (default since 2026-12-08, real plan-view shape + slab-hull collision) | gpro (before: the
    ellipse shell drawn, box + two cylinder caps colliding). The renderer (blender_worker_all.py) reads the same."""
    v = os.environ.get("OPENYAM_MOUSE", "v2").strip().lower()
    if v not in ("v2", "gpro"):
        raise SystemExit(f"OPENYAM_MOUSE={v!r}: only 'v2' or 'gpro'")
    return v


def build_dynamic_spec(cfg: dict) -> mujoco.MjSpec:
    """Build dual-arm OpenYAM MjSpec with all supported dynamic tabletop object kinds."""
    spec = build_spec()
    default_props = {
        "itoen_bottle", "sprite_can_mid_left", "pink_plate", "coke_can_center",
        "coke_can_back_right", "coke_can_front_left", "yellow_bowl", "gray_box",
        "choco_milk_carton", "brown_egg",
    }
    for b in list(spec.bodies):
        if b.name in default_props:
            spec.delete(b)

    pitch_rad = math.radians(cfg.get("cam_chest_pitch_deg", 46.0))
    c_p, s_p = math.cos(pitch_rad), math.sin(pitch_rad)
    cam_rot = np.array([[0.0, s_p, -c_p], [-1.0, 0.0, 0.0], [0.0, c_p, s_p]])
    q_xyzw = Rotation.from_matrix(cam_rot).as_quat()
    wrist_calib = cfg.get("wrist_cam_calib") or {}
    for cam in spec.cameras:
        if cam.name == "cam_chest":
            cam.pos = cfg.get("cam_chest_pos", [0.04, 0.0, 0.56])
            if cfg.get("cam_chest_quat_wxyz") is not None:
                cam.quat = [float(x) for x in cfg["cam_chest_quat_wxyz"]]
                # The base scene defines cam_chest with xyaxes (pitch 46 deg) and MjSpec compiles the xyaxes, not quat, so the
                # calibrated rotation (pitch 42.0, roll 2.1, yaw -0.9 deg) was silently ignored (found 2026-12-07).
                # OPENYAM_HEAD_CAM=calib applies it; default pitch46 = the behaviour every earlier sim eval had.
                if os.environ.get("OPENYAM_HEAD_CAM", "pitch46").strip().lower() == "calib":
                    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
            else:
                cam.quat = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
            if cfg.get("cam_chest_fovy") is not None:
                cam.fovy = float(cfg["cam_chest_fovy"])
        elif cam.name in wrist_calib:
            wc = wrist_calib[cam.name]
            cam.pos = [float(x) for x in wc["pos"]]
            r_opt = Rotation.from_quat(wc["quat_xyzw"]).as_matrix()
            r_mj = r_opt @ np.diag([1.0, -1.0, -1.0])
            qw = Rotation.from_matrix(r_mj).as_quat()
            cam.quat = [float(qw[3]), float(qw[0]), float(qw[1]), float(qw[2])]
            cam.fovy = float(wc["fovy_deg"])

    for name, ocfg in cfg["objects"].items():
        kind = ocfg["kind"]
        body = spec.worldbody.add_body(name=name, pos=ocfg["pos"])
        ez = float(ocfg.get("euler_z_deg", 0.0))
        if abs(ez) > 1e-3:
            qz = Rotation.from_euler("z", ez, degrees=True).as_quat()
            body.quat = [float(qz[3]), float(qz[0]), float(qz[1]), float(qz[2])]
        body.add_freejoint(name=f"{name}_free")

        if kind == "itoen_bottle":
            # Exact 19.8 cm visual-matched Ito En 500ml PET bottle (body 0..17.8cm, cap 17.8..19.8cm)
            # with realistic tapered shoulder so left gripper closes cleanly onto the 3.16cm cap!
            body.add_geom(name=f"{name}_col_body", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                          size=[0.0315, 0.068, 0.0], pos=[0.0, 0.0, 0.068],
                          mass=0.14, condim=6, friction=[1.8, 0.18, 0.03], solref=[0.004, 1.0])
            body.add_geom(name=f"{name}_col_shoulder", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                          size=[0.019, 0.020, 0.0], pos=[0.0, 0.0, 0.156],
                          mass=0.02, condim=6, friction=[1.8, 0.18, 0.03], solref=[0.004, 1.0])
            cap = body.add_body(name=f"{name}_cap", pos=[0.0, 0.0, 0.178])
            cap.add_joint(name=f"{name}_cap_spin", type=mujoco.mjtJoint.mjJNT_HINGE,
                          axis=[0.0, 0.0, 1.0], damping=[0.008, 0.0, 0.0], frictionloss=0.02, armature=1e-4)
            cap.add_joint(name=f"{name}_cap_lift", type=mujoco.mjtJoint.mjJNT_SLIDE,
                          axis=[0.0, 0.0, 1.0], range=[0.0, 0.018], damping=[0.12, 0.0, 0.0], frictionloss=1.2, armature=1e-4)
            cap.add_geom(name=f"{name}_cap_col", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                         size=[0.0158, 0.010, 0.0], pos=[0.0, 0.0, 0.010],
                         mass=0.012, condim=6, friction=[1.8, 0.18, 0.03], solref=[0.004, 1.0])
            spec.add_exclude(name=f"excl_{name}_cap", bodyname1=name, bodyname2=f"{name}_cap")
        elif kind in ("sprite_can", "coke_can"):
            body.add_geom(name=f"{name}_col", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                          size=[0.033, 0.061, 0.0], pos=[0.0, 0.0, 0.061],
                          mass=float(ocfg.get("mass", 0.39 if kind == "coke_can" else 0.14)),
                          # OPENYAM_CAN_FRICTION: 0.100 since 2026-11-29 (tuned so sim cans fail like the real runs);
                          # 0.5 = realistic aluminium-on-wood / pad-on-can value, the DEFAULT since 2026-12-01. priority=1 -> all can contacts.
                          priority=1, condim=4, friction=[float(os.environ.get("OPENYAM_CAN_FRICTION", "0.5")), 0.002, 0.0005],
                          solref=[0.004, 1.0])
        elif kind == "cup":
            # Thin-walled hollow tapered IKEA KALAS cup matching kalas_cup_vis.obj:
            # z=[0.0, 0.098], r_bot=0.0290, r_mid=0.0326, r_top=0.0376 (inner 0.0362 / outer 0.0390)
            body.add_geom(name=f"{name}_base", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                          size=[0.0285, 0.0025, 0.0], pos=[0.0, 0.0, 0.0025], mass=0.019,
                          condim=6, friction=[1.2, 0.08, 0.015], solref=[0.004, 1.0])
            r_mid, z_mid, h_wall = 0.0328, 0.05025, 0.0950
            tilt = 0.1012  # ~5.80 deg outward slope
            for k in range(12):
                ang = 2.0 * math.pi * k / 12
                rot_z = Rotation.from_euler("z", ang)
                rot_tilt = Rotation.from_euler("y", tilt)
                q_xyzw = (rot_z * rot_tilt).as_quat()
                body.add_geom(
                    name=f"{name}_rim_{k}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.0015, 0.0102, h_wall * 0.5],
                    pos=[r_mid * math.cos(ang), r_mid * math.sin(ang), z_mid],
                    quat=[float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])],
                    mass=0.003,
                    condim=6,
                    friction=[2.0, 0.20, 0.04],
                    solref=[0.004, 1.0],
                )
        elif kind == "mouse" and _mouse_model() == "v2":
            # OPENYAM_MOUSE=v2 (default since 2026-12-08): the drawn mouse has the real mouse's
            # boxier plan view (object_builders/build_mouse_v2.py); it collides as the convex hulls of 6 slabs of
            # that shell, same total mass 0.075 kg (one density, so each slab gets its share by volume).
            mdir = ROOT / "blender_assets" / "meshes"
            info = json.loads((mdir / "mouse_v2_build.json").read_text())
            for k, sl in enumerate(info["slabs"]):
                mname = f"gpro_mouse_v2_col_{k}"
                if not any(m.name == mname for m in spec.meshes):
                    spec.add_mesh(name=mname, uservert=[float(x) for line in (mdir / sl["file"]).read_text().splitlines()
                                                        if line.startswith("v ") for x in line.split()[1:4]])
                body.add_geom(name=f"{name}_col_v2_{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname,
                              density=float(info["density_kg_m3"]), condim=6, friction=[2.0, 0.20, 0.04], solref=[0.004, 1.0])
        elif kind == "mouse":
            # Logitech G Pro X Superlight collider (half-width 29.0mm so visual 64mm flanks sit flush with 0 air gap!)
            body.add_geom(name=f"{name}_col_mid", type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=[0.030, 0.0290, 0.017], pos=[0.0, 0.0, 0.017],
                          mass=0.045, condim=6, friction=[2.0, 0.20, 0.04], solref=[0.004, 1.0])
            for sx in (-0.031, 0.031):
                body.add_geom(name=f"{name}_col_cap_{'f' if sx > 0 else 'b'}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                              size=[0.0290, 0.016, 0.0], pos=[sx, 0.0, 0.016],
                              mass=0.015, condim=6, friction=[2.0, 0.20, 0.04], solref=[0.004, 1.0])
        elif kind == "egg":
            body.add_geom(name=f"{name}_col", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                          size=[0.022, 0.022, 0.030], pos=[0.0, 0.0, 0.030],
                          mass=0.055, condim=6, friction=[2.0, 0.25, 0.05], solref=[0.004, 1.0])
        elif kind == "plush_dino":
            body.add_geom(name=f"{name}_col_body", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                          size=[0.036, 0.045, 0.0], pos=[0.0, 0.0, 0.045],
                          mass=0.08, condim=6, friction=[2.2, 0.25, 0.05], solref=[0.004, 1.0])
            body.add_geom(name=f"{name}_col_head", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                          size=[0.035, 0.0, 0.0], pos=[0.0, 0.0, 0.105],
                          mass=0.04, condim=6, friction=[2.2, 0.25, 0.05], solref=[0.004, 1.0])
        elif kind == "cloth":
            body.add_geom(name=f"{name}_col", type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=[0.11, 0.13, 0.010], pos=[0.0, 0.0, 0.010],
                          mass=0.10, condim=4, friction=[1.0, 0.02, 0.005], solref=[0.004, 1.0])
        elif kind == "bowl":
            # Stackable thin-walled IKEA KALAS tapered bowl matching kalas_bowl_vis.obj:
            # r_bot = 0.042, r_top = 0.062, h = 0.057, sloped walls at 19.3 deg so bowls physically NEST!
            body.add_geom(name=f"{name}_base", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                          size=[0.041, 0.002, 0.0], pos=[0.0, 0.0, 0.002], mass=0.025, condim=6, friction=[1.2, 0.08, 0.015])
            r_mid, h_wall = 0.052, 0.058
            tilt = 0.335  # ~19.2 deg outward slope
            for k in range(12):
                ang = 2.0 * math.pi * k / 12
                rot_z = Rotation.from_euler("z", ang)
                rot_tilt = Rotation.from_euler("y", tilt)
                q_xyzw = (rot_z * rot_tilt).as_quat()
                body.add_geom(
                    name=f"{name}_rim_{k}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.0018, 0.015, h_wall * 0.5],
                    pos=[r_mid * math.cos(ang), r_mid * math.sin(ang), 0.029],
                    quat=[float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])],
                    mass=0.004,
                    condim=6,
                    friction=[2.0, 0.20, 0.04],
                    solref=[0.004, 1.0],
                )
        elif kind == "plate":
            body.add_geom(name=f"{name}_col", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                          size=[0.086, 0.009, 0.0], pos=[0.0, 0.0, 0.009], mass=0.12, condim=4, friction=[0.9, 0.02, 0.005], solref=[0.004, 1.0])
        elif kind == "gray_box":
            body.add_geom(name=f"{name}_col", type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=[0.065, 0.096, 0.021], pos=[0.0, 0.0, 0.021], mass=0.22, condim=4, friction=[0.9, 0.02, 0.005], solref=[0.004, 1.0])
        elif kind == "apple":
            # GenieSim genie/apple (92 x 94 x 93 mm, docker/v23b_fruit/build/build_fruit_assets.py): collides as the hull of
            # the drawn mesh; mass of a real ~93 mm apple. Far-table distractor from the real head photo (OPENYAM_FRUIT).
            if not any(m.name == "genie_apple_hull" for m in spec.meshes):
                hull_obj = ROOT / "blender_assets" / "meshes" / "genie_apple_col_hull.obj"
                spec.add_mesh(name="genie_apple_hull", uservert=[float(x) for line in hull_obj.read_text().splitlines()
                                                                 if line.startswith("v ") for x in line.split()[1:4]])
            body.add_geom(name=f"{name}_col", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="genie_apple_hull",
                          mass=float(ocfg.get("mass", 0.25)), condim=6, friction=[0.8, 0.01, 0.002], solref=[0.004, 1.0])
        elif kind == "tomato":
            # hand-built 44 mm tomato lying with its calyx towards the head camera (tilt baked into the mesh); a sphere
            # collider has no preferred resting side, so it keeps that pose; rolling friction stops endless rolling.
            body.add_geom(name=f"{name}_col", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                          size=[0.0215, 0.0, 0.0], pos=[0.0, 0.0, 0.0215],
                          mass=float(ocfg.get("mass", 0.045)), condim=6, friction=[0.8, 0.01, 0.002], solref=[0.004, 1.0])

    tb = cfg.get("tabletop")
    if tb and tb.get("z_table_m") is not None:
        zt = float(tb["z_table_m"])
        for b in spec.bodies:
            if b.name == "workcell_table":
                b.pos = [float(b.pos[0]), float(b.pos[1]), zt]
                break

    grav_val = float(cfg["arm_gravcomp_val"]) if "arm_gravcomp_val" in cfg else (1.0 if cfg.get("arm_gravcomp", False) else 0.0)
    if grav_val > 0.0:
        for b in spec.bodies:
            if b.name and (b.name.startswith("follower_l_") or b.name.startswith("follower_r_")):
                b.gravcomp = grav_val

    kp_scales_pa = cfg.get("arm_kp_scales_per_arm")
    kp_scales = cfg.get("arm_kp_scales")
    kp_scale = float(cfg.get("arm_kp_scale", 1.0))
    kv_scale = float(cfg.get("arm_kv_scale", 1.0))
    kv_vec = cfg.get("arm_kv_nm_s_per_rad")
    for a in spec.actuators:
        if a.name and "act_joint" in a.name:
            side_k = "left" if a.name.startswith("follower_l_") else "right"
            vec = kp_scales_pa.get(side_k, kp_scales) if kp_scales_pa else kp_scales
            j_idx = int(a.name[-1]) - 1
            if vec is not None:
                ks = float(vec[j_idx])
                a.gainprm[0] *= ks
                a.biasprm[1] *= ks
                if ks > 1.0:
                    a.forcerange = [a.forcerange[0] * 2.0, a.forcerange[1] * 2.0]
            elif abs(kp_scale - 1.0) > 1e-6:
                a.gainprm[0] *= kp_scale
                a.biasprm[1] *= kp_scale
                a.forcerange = [a.forcerange[0] * 2.0, a.forcerange[1] * 2.0]
            if kv_vec is not None:
                a.biasprm[2] = -float(kv_vec[j_idx])
            elif abs(kv_scale - 1.0) > 1e-6:
                a.biasprm[2] *= kv_scale

    damp_scale = cfg.get("arm_damping_scale")
    damp_abs = cfg.get("arm_dof_damping_nm_s_per_rad")
    fric_pa = cfg.get("arm_frictionloss_nm_per_arm")
    fric_vec = cfg.get("arm_frictionloss_nm")
    arm_val = cfg.get("arm_armature")
    dof_sr = cfg.get("arm_dof_solref")
    dof_si = cfg.get("arm_dof_solimp")
    if any(v is not None for v in (damp_scale, damp_abs, fric_pa, fric_vec, arm_val, dof_sr, dof_si)):
        for j in spec.joints:
            if j.name and ("_joint" in j.name) and ("finger" not in j.name) and j.name[-1].isdigit():
                side_k = "left" if j.name.startswith("follower_l_") else "right"
                fvec = fric_pa.get(side_k, fric_vec) if fric_pa else fric_vec
                j_idx = int(j.name[-1]) - 1
                if damp_abs is not None:
                    j.damping[0] = float(damp_abs[j_idx] if isinstance(damp_abs, (list, tuple)) else damp_abs)
                elif damp_scale is not None:
                    j.damping[0] *= float(damp_scale)
                if fvec is not None:
                    j.frictionloss = float(fvec[j_idx])
                if arm_val is not None:
                    j.armature = float(arm_val[j_idx] if isinstance(arm_val, (list, tuple)) else arm_val)
                if dof_sr is not None:
                    j.solref_friction = [float(v) for v in dof_sr]
                if dof_si is not None:
                    j.solimp_friction = [float(v) for v in dof_si]

    if cfg.get("exclude_lr_fingers", False):
        for lf in ("follower_l_left_finger", "follower_l_right_finger", "follower_l_link_6"):
            for rf in ("follower_r_left_finger", "follower_r_right_finger", "follower_r_link_6"):
                spec.add_exclude(name=f"excl_{lf}_{rf}", bodyname1=lf, bodyname2=rf)

    return spec


def find_fk_grasp_candidates(left_traj: np.ndarray, right_traj: np.ndarray) -> list[tuple[str, float, float, float]]:
    """Compute grasp_site (x, y, z) at gripper-closure moments where gripper is near tabletop."""
    spec = build_spec()
    model = spec.compile()
    data = mujoco.MjData(model)
    l_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "follower_l_grasp_site")
    r_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "follower_r_grasp_site")
    l_q = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"follower_l_joint{i}")]) for i in range(1, 7)]
    r_q = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"follower_r_joint{i}")]) for i in range(1, 7)]

    cands = []
    for side, traj, qadrs, sid in [("L", left_traj, l_q, l_site), ("R", right_traj, r_q, r_site)]:
        f_vals = traj[:, 6]
        if float(np.max(f_vals) - np.min(f_vals)) < 0.007:
            continue
        thresh = min(0.036, float(np.max(f_vals)) - 0.006)
        edges = np.where((f_vals[:-1] >= thresh) & (f_vals[1:] < thresh))[0] + 1
        closed = edges if len(edges) > 0 else np.where(f_vals < thresh)[0]
        if len(closed) == 0:
            continue
        # First open->close closure event
        idx = int(closed[0])
        for k in range(6):
            data.qpos[qadrs[k]] = traj[idx, k]
        mujoco.mj_forward(model, data)
        pos = data.site_xpos[sid]
        if pos[2] < 0.24:
            cands.append((side, float(pos[0]), float(pos[1]), float(pos[2])))
    return cands


def estimate_mouse_yaw_deg(left_traj: np.ndarray, right_traj: np.ndarray, side: str) -> float:
    """Estimate mouse yaw (deg) aligning mouse +Y width with right/left gripper closing axis at closure."""
    traj = left_traj if side == "L" else right_traj
    prefix = "follower_l_" if side == "L" else "follower_r_"
    f_vals = traj[:, 6]
    thresh = min(0.036, float(np.max(f_vals)) - 0.006)
    edges = np.where((f_vals[:-1] >= thresh) & (f_vals[1:] < thresh))[0] + 1
    if len(edges) == 0:
        return 0.0
    idx = min(len(traj) - 1, int(edges[0]) + 5)
    spec = build_spec()
    model = spec.compile()
    data = mujoco.MjData(model)
    for k in range(1, 7):
        adr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}joint{k}")])
        data.qpos[adr] = traj[idx, k - 1]
    mujoco.mj_forward(model, data)
    lp = data.geom_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}left_finger_pad_col")]
    rp = data.geom_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}right_finger_pad_col")]
    v = lp - rp
    return round(float(math.degrees(math.atan2(v[1], v[0])) - 90.0), 1)


def process_one_episode(job: dict) -> dict:
    """Prepare frames, clean plate, auto-calibrated scene, and MuJoCo replay for one episode."""
    ep_id = job["id"]
    ep_out = BATCH_OUT / ep_id
    ep_out.mkdir(parents=True, exist_ok=True)
    real_frames_dir = ep_out / "real_frames"
    real_frames_dir.mkdir(exist_ok=True)

    try:
        if job["source"] == "teleop":
            ep_dir = Path(job["dir"])
            jd = json.loads((ep_dir / "joints.json").read_text(encoding="utf-8"))
            left_traj = np.asarray(jd["measured"]["left"], dtype=np.float64)
            right_traj = np.asarray(jd["measured"]["right"], dtype=np.float64)
            hz = float(jd.get("hz", 30.0))
            n_steps = len(left_traj)
            l_motion = float(np.sum(np.abs(np.diff(left_traj[:, :6], axis=0))))
            r_motion = float(np.sum(np.abs(np.diff(right_traj[:, :6], axis=0))))
            active_wrist = "cam_wrist_l" if l_motion > r_motion else "cam_wrist_r"

            chest_dir = ep_dir / "frames" / "cam_chest"
            wrist_dir = ep_dir / "frames" / active_wrist
            avail = sorted(
                int(p.stem)
                for p in chest_dir.glob("*.jpg")
                if int(p.stem) < n_steps and (wrist_dir / p.name).exists()
            )
            pick = np.linspace(0, len(avail) - 1, min(TARGET_FRAMES, len(avail))).round().astype(int)
            chosen_steps = [avail[i] for i in pick]
            chosen_times = [round(s / hz, 2) for s in chosen_steps]

            # Save resized real frames into real_frames_dir
            for i, s in enumerate(chosen_steps):
                Image.open(chest_dir / f"{s:06d}.jpg").convert("RGB").resize((480, 270), Image.Resampling.LANCZOS).save(
                    real_frames_dir / f"chest_{i:04d}.jpg", quality=90
                )
                Image.open(wrist_dir / f"{s:06d}.jpg").convert("RGB").resize((480, 270), Image.Resampling.LANCZOS).save(
                    real_frames_dir / f"wrist_{i:04d}.jpg", quality=90
                )
            f0_rgb = np.asarray(Image.open(real_frames_dir / "chest_0000.jpg").convert("RGB"))
            make_clean_plate_from_frame0(f0_rgb, ep_out / "plate.png")
            cfg = EPISODE_CONFIGS.get(job["name"]) or EXTRA_TELEOP_CONFIGS[job["name"]]
            cfg = json.loads(json.dumps(cfg))  # deep copy
        else:
            rec_dir = Path(job["dir"])
            rows = []
            with open(rec_dir / "states.jsonl", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    if "left" in r and "right" in r and "measured" in r["left"] and "measured" in r["right"]:
                        rows.append(r)
            if len(rows) < 12:
                return {"id": ep_id, "status": "skipped_too_short", "rows": len(rows)}

            left_traj = np.asarray([r["left"]["measured"] for r in rows], dtype=np.float64)
            right_traj = np.asarray([r["right"]["measured"] for r in rows], dtype=np.float64)
            video_ss = np.asarray([float(r.get("video_s", i / 15.0)) for i, r in enumerate(rows)], dtype=np.float64)
            n_steps = len(rows)
            dur = max(0.5, float(video_ss[-1] - video_ss[0]))
            hz = float(np.clip(n_steps / dur, 10.0, 35.0))

            l_motion = float(np.sum(np.abs(np.diff(left_traj[:, :6], axis=0))))
            r_motion = float(np.sum(np.abs(np.diff(right_traj[:, :6], axis=0))))
            active_wrist = "cam_wrist_l" if l_motion > r_motion else "cam_wrist_r"

            # Subsample TARGET_FRAMES evenly across rows
            pick = np.linspace(0, n_steps - 1, min(TARGET_FRAMES, n_steps)).round().astype(int)
            chosen_steps = [int(i) for i in pick]
            chosen_times = [round(float(video_ss[i]), 2) for i in chosen_steps]

            # Extract synced frames from recording.mp4 (1280x720 2x2 layout) via single ffmpeg select pass
            mp4 = rec_dir / "recording.mp4"
            frame_nums = [max(0, int(round(float(video_ss[i]) * 15.0))) for i in chosen_steps]
            # Extract all needed frames cleanly by timestamp (fast seek for 32 frames takes ~0.6s!)
            tmp_dir = ep_out / "tmp_raw"
            tmp_dir.mkdir(exist_ok=True)
            select_expr = "+".join(f"eq(n\\,{fn})" for fn in sorted(set(frame_nums)))
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(mp4), "-vf", f"select='{select_expr}'", "-vsync", "0", str(tmp_dir / "f_%04d.jpg")],
                check=False,
            )
            extracted = sorted(tmp_dir.glob("f_*.jpg"))
            if not extracted:
                # Fallback: grab fps-spaced frames
                fps_sample = max(0.05, TARGET_FRAMES / max(1.0, dur))
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(mp4), "-vf", f"fps={fps_sample:.4f}", "-vframes", str(TARGET_FRAMES), str(tmp_dir / "f_%04d.jpg")],
                    check=True,
                )
                extracted = sorted(tmp_dir.glob("f_*.jpg"))

            # Map each chosen_step to nearest extracted frame and crop HEAD + active WRIST
            for i in range(len(chosen_steps)):
                src_p = extracted[min(i, len(extracted) - 1)]
                full = Image.open(src_p).convert("RGB")
                fw, fh = full.size
                head = full.crop((0, 0, fw // 2, fh // 2)).resize((480, 270), Image.Resampling.LANCZOS)
                if active_wrist == "cam_wrist_l":
                    wrist = full.crop((0, fh // 2, fw // 2, fh)).resize((480, 270), Image.Resampling.LANCZOS)
                else:
                    wrist = full.crop((fw // 2, fh // 2, fw, fh)).resize((480, 270), Image.Resampling.LANCZOS)
                head.save(real_frames_dir / f"chest_{i:04d}.jpg", quality=90)
                wrist.save(real_frames_dir / f"wrist_{i:04d}.jpg", quality=90)
            for p_tmp in extracted:
                p_tmp.unlink(missing_ok=True)
            tmp_dir.rmdir()

            f0_rgb = np.asarray(Image.open(real_frames_dir / "chest_0000.jpg").convert("RGB"))
            make_clean_plate_from_frame0(f0_rgb, ep_out / "plate.png")

            # Auto-calibrate target objects from instruction + frame-0 HSV ray-plane + FK grasp
            targets = parse_target_objects(job["instruction"])
            fk_cands = find_fk_grasp_candidates(left_traj, right_traj)
            objects_cfg = {}
            used_pos = []
            for idx_t, (oname, kind, mat_key) in enumerate(targets):
                vis_xy = detect_object_xy_from_image(f0_rgb, kind, mat_key)
                # Prefer visual position; refine to FK grasp point ONLY if within 8 cm (preserves true misses!)
                if vis_xy is not None:
                    ox, oy = vis_xy
                    for (_, fx, fy, _) in fk_cands:
                        if math.hypot(fx - ox, fy - oy) < 0.085:
                            ox, oy = round(fx, 3), round(fy, 3)
                            break
                elif fk_cands and idx_t == 0:
                    _, fx, fy, _ = fk_cands[0]
                    ox, oy = round(fx, 3), round(fy, 3)
                else:
                    # Fallback reachable tabletop position based on left/right hand in instruction
                    oy = 0.14 if "left" in job["instruction"].lower() else -0.14
                    ox = 0.42 + idx_t * 0.08
                # Avoid exact overlap with another placed object
                for ux, uy in used_pos:
                    if math.hypot(ox - ux, oy - uy) < 0.09:
                        oy += 0.11 if oy <= 0 else -0.11
                used_pos.append((ox, oy))
                obj_entry = {"kind": kind, "pos": [ox, oy, 0.001], "mat": mat_key}
                if kind == "mouse" and fk_cands:
                    matched_side = next((s for (s, fx, fy, _) in fk_cands if math.hypot(fx - ox, fy - oy) < 0.085), None)
                    if matched_side is not None:
                        obj_entry["euler_z_deg"] = estimate_mouse_yaw_deg(left_traj, right_traj, matched_side)
                objects_cfg[oname] = obj_entry

            cfg = {
                "cam_chest_pos": [0.04, 0.0, 0.56],
                "cam_chest_pitch_deg": 46.0,
                "objects": objects_cfg,
                "static_props": {},
            }
            if "open the lid" in job["instruction"].lower():
                cfg["arm_gravcomp"] = True
                cfg["arm_kp_scale"] = 3.0
                cfg["exclude_lr_fingers"] = True
            elif any(o["kind"] == "mouse" and "euler_z_deg" in o for o in objects_cfg.values()):
                cfg["arm_gravcomp"] = True
                cfg["arm_kp_scale"] = 2.5

        # --- MuJoCo Physics Replay ---
        spec = build_dynamic_spec(cfg)
        model = spec.compile()
        data = mujoco.MjData(model)

        l_jnames = [f"follower_l_joint{i}" for i in range(1, 7)] + ["follower_l_finger_joint1", "follower_l_finger_joint2"]
        r_jnames = [f"follower_r_joint{i}" for i in range(1, 7)] + ["follower_r_finger_joint1", "follower_r_finger_joint2"]
        l_qadrs = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in l_jnames]
        r_qadrs = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in r_jnames]
        l_aids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"follower_l_act_joint{i}") for i in range(1, 7)] + [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "follower_l_act_gripper")
        ]
        r_aids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"follower_r_act_joint{i}") for i in range(1, 7)] + [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "follower_r_act_gripper")
        ]

        def set_pose(ql, qr):
            for k in range(6):
                data.qpos[l_qadrs[k]] = ql[k]
                data.qpos[r_qadrs[k]] = qr[k]
                data.ctrl[l_aids[k]] = ql[k]
                data.ctrl[r_aids[k]] = qr[k]
            fg_l, fg_r = map_gripper_cmd(ql[6]), map_gripper_cmd(qr[6])
            data.qpos[l_qadrs[6]] = data.qpos[l_qadrs[7]] = fg_l
            data.qpos[r_qadrs[6]] = data.qpos[r_qadrs[7]] = fg_r
            data.ctrl[l_aids[6]], data.ctrl[r_aids[6]] = fg_l, fg_r
            mujoco.mj_forward(model, data)

        set_pose(left_traj[0], right_traj[0])
        for _ in range(100):
            mujoco.mj_step(model, data)
        set_pose(left_traj[0], right_traj[0])

        # Step every recorded frame (stride=1) for crisp contact detection without tunneling
        stride = 1
        substeps = max(1, int(round((1.0 / hz) / model.opt.timestep)))
        substeps = min(substeps, 35)

        chosen_map = {}
        for frame_i, step_i in enumerate(chosen_steps):
            chosen_map[(step_i // stride) * stride] = frame_i

        synced_frames = [None] * len(chosen_steps)
        for t in range(0, n_steps, stride):
            ql, qr = left_traj[t], right_traj[t]
            for k in range(6):
                data.ctrl[l_aids[k]] = ql[k]
                data.ctrl[r_aids[k]] = qr[k]
            data.ctrl[l_aids[6]] = map_gripper_cmd(ql[6])
            data.ctrl[r_aids[6]] = map_gripper_cmd(qr[6])

            if t in chosen_map:
                synced_frames[chosen_map[t]] = snapshot_frame(model, data)

            for _ in range(substeps):
                mujoco.mj_step(model, data)

        # Fill any missing tail frame with final snapshot
        last_snap = snapshot_frame(model, data)
        for i in range(len(synced_frames)):
            if synced_frames[i] is None:
                synced_frames[i] = synced_frames[i - 1] if i > 0 else last_snap

        # Compute physics lift & horizontal displacement diagnostics
        max_lift_cm = 0.0
        max_move_cm = 0.0
        lifts = {}
        for oname in cfg["objects"]:
            pts = np.array([fr["bodies"][oname]["pos"] for fr in synced_frames])
            dz = float(np.max(pts[:, 2]) - pts[0, 2]) * 100.0
            dxy = float(np.max(np.linalg.norm(pts[:, :2] - pts[0, :2], axis=1))) * 100.0
            lifts[oname] = {"lift_cm": round(dz, 1), "move_cm": round(dxy, 1)}
            max_lift_cm = max(max_lift_cm, dz)
            max_move_cm = max(max_move_cm, dxy)

        sim_outcome = "lifted" if max_lift_cm >= 4.0 else ("pushed" if max_move_cm >= 3.0 else "no_contact")

        payload = {
            "id": ep_id,
            "name": job["name"],
            "source": job["source"],
            "date": job.get("date", ""),
            "model": job.get("model", ""),
            "instruction": job["instruction"],
            "real_label": job.get("real_label", ""),
            "duration_s": round(n_steps / hz, 1),
            "active_wrist": active_wrist,
            "l_motion_rad": round(l_motion, 2),
            "r_motion_rad": round(r_motion, 2),
            "sim_outcome": sim_outcome,
            "max_lift_cm": round(max_lift_cm, 1),
            "max_move_cm": round(max_move_cm, 1),
            "lifts": lifts,
            "config": cfg,
            "times_s": chosen_times,
            "frames": synced_frames,
        }
        (ep_out / "sim_data.json").write_text(json.dumps(payload), encoding="utf-8")
        return {
            "id": ep_id,
            "name": job["name"],
            "source": job["source"],
            "date": job.get("date", ""),
            "model": job.get("model", ""),
            "instruction": job["instruction"],
            "real_label": job.get("real_label", ""),
            "duration_s": payload["duration_s"],
            "active_wrist": active_wrist,
            "sim_outcome": sim_outcome,
            "max_lift_cm": payload["max_lift_cm"],
            "max_move_cm": payload["max_move_cm"],
            "status": "ok",
        }
    except Exception as e:
        return {"id": ep_id, "status": f"error: {e}"}


def discover_jobs() -> list[dict]:
    jobs = []
    # 1. All 6 teleop-idm episodes
    for name in ["111", "11111111", "22222", "3333333", "3333333_dino_chain", "444444444"]:
        d = TELEOP_ROOT / name
        if (d / "joints.json").exists():
            ep_meta = json.loads((d / "episode.json").read_text()) if (d / "episode.json").exists() else {}
            jobs.append({
                "id": f"teleop_{name}",
                "name": name,
                "source": "teleop",
                "date": "teleop-idm",
                "model": ep_meta.get("replay_label", "teleop"),
                "instruction": ep_meta.get("instruction", name),
                "real_label": "synthetic_chain" if ep_meta.get("synthetic") else "teleop_demo",
                "dir": str(d),
            })

    # 2. All OpenYAM-recordings with states.jsonl + recording.mp4
    labels_map = {}
    lcsv = REC_ROOT / "labels.csv"
    if lcsv.exists():
        for r in csv.DictReader(open(lcsv, encoding="utf-8-sig")):
            labels_map[r["folder"]] = r

    for date_dir in sorted(REC_ROOT.glob("2026-11-*")):
        if not date_dir.is_dir():
            continue
        for rec_dir in sorted(date_dir.iterdir()):
            if not rec_dir.is_dir():
                continue
            if not ((rec_dir / "states.jsonl").exists() and (rec_dir / "recording.mp4").exists()):
                continue
            rel = f"{date_dir.name}/{rec_dir.name}"
            meta = labels_map.get(rel, {})
            tj = json.loads((rec_dir / "task.json").read_text()) if (rec_dir / "task.json").exists() else {}
            safe_id = f"rec_{date_dir.name}_{rec_dir.name[:48]}"
            jobs.append({
                "id": safe_id,
                "name": rec_dir.name,
                "source": "recording",
                "date": date_dir.name,
                "model": meta.get("model") or tj.get("model", ""),
                "instruction": meta.get("instruction") or tj.get("instruction", rec_dir.name),
                "real_label": meta.get("result", "").strip() or "unlabeled",
                "dir": str(rec_dir),
            })
    return jobs


def main() -> None:
    t0 = time.monotonic()
    BATCH_OUT.mkdir(parents=True, exist_ok=True)
    jobs = discover_jobs()
    print(f"Discovered {len(jobs)} episodes with joint trajectories.")

    results = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(process_one_episode, j): j["id"] for j in jobs}
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            if done % 15 == 0 or done == len(jobs):
                print(f"  Progress: {done}/{len(jobs)} ({time.monotonic() - t0:.1f}s) | last={res['id']} -> {res['status']} ({res.get('sim_outcome', '')})")

    results.sort(key=lambda r: r["id"])
    ok_res = [r for r in results if r["status"] == "ok"]
    (BATCH_OUT / "manifest.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PREPARE_ALL_DONE: {len(ok_res)}/{len(results)} OK in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
