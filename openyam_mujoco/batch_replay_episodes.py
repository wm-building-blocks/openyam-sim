"""Batch replay all 4 real OpenYAM episodes (111, 11111111, 22222, 3333333) in MuJoCo (29 cm spacing).

Each episode uses its own calibrated tabletop object layout and camera pitch derived from:
  1. Forward kinematics of follower_l/r_grasp_site at real gripper-closure timestamps in joints.json.
  2. Metric ray-plane projection of frame-0 cam_chest pixels onto z = 0.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from build_openyam_scene import OUT_DIR, ROOT, build_spec


EP_ROOT = ROOT / "real_episodes"
EPISODES = ["111", "11111111", "22222", "3333333"]
TARGET_FRAMES = 40

# Per-episode calibrated scene config:
#   cam_chest_pitch_deg: camera downward pitch (ep 111 was recorded at ~31 deg; 11111111/22222/3333333 at 46 deg)
#   objects: dict of object_name -> {kind, pos, color}
#     kinds: itoen_bottle, sprite_can, coke_can, bowl, plate, cup, gray_box
EPISODE_CONFIGS: dict[str, dict] = {
    "111": {
        "cam_chest_pos": [0.08, 0.0, 0.56],
        "cam_chest_pitch_deg": 26.0,
        "grommets_x": [0.42, 0.60],
        "objects": {
            "tan_cup": {"kind": "cup", "pos": [0.554, -0.076, 0.001], "mat": "tan_cup"},
            "coral_cup": {"kind": "cup", "pos": [0.59, 0.34, 0.001], "mat": "coral_cup"},
            "blue_bowl": {"kind": "bowl", "pos": [0.43, 0.11, 0.001], "mat": "blue_bowl"},
            "yellow_bowl": {"kind": "bowl", "pos": [0.66, 0.15, 0.001], "mat": "yellow_bowl"},
            "peach_bowl": {"kind": "bowl", "pos": [0.72, -0.10, 0.001], "mat": "peach_bowl"},
            "sprite_can": {"kind": "sprite_can", "pos": [0.60, -0.26, 0.001], "mat": "sprite_green"},
            "gray_box": {"kind": "gray_box", "pos": [0.80, 0.27, 0.001], "mat": "gray_box"},
        },
        "static_props": {
            "white_mouse": [0.44, -0.10, 0.015],
            "black_mouse": None,
            "paper_stack": None,
        },
    },
    "11111111": {
        "cam_chest_pos": [0.04, 0.0, 0.56],
        "cam_chest_pitch_deg": 46.0,
        "grommets_x": [0.42, 0.60],
        "objects": {
            "itoen_bottle": {"kind": "itoen_bottle", "pos": [0.335, -0.326, 0.001], "mat": "itoen"},
            "sprite_can": {"kind": "sprite_can", "pos": [0.28, -0.21, 0.001], "mat": "sprite_green"},
            "blue_bowl": {"kind": "bowl", "pos": [0.26, -0.03, 0.001], "mat": "blue_bowl"},
            "pink_plate": {"kind": "plate", "pos": [0.45, -0.23, 0.001], "mat": "pink_plate"},
            "coke_can_1": {"kind": "coke_can", "pos": [0.44, -0.11, 0.001], "mat": "coke_red"},
            "coke_can_2": {"kind": "coke_can", "pos": [0.78, -0.15, 0.001], "mat": "coke_red"},
        },
        "static_props": {
            "white_mouse": [0.72, 0.02, 0.015],
            "black_mouse": [0.73, -0.10, 0.015],
            "paper_stack": [0.70, -0.32, 0.001],
        },
    },
    "22222": {
        "cam_chest_pos": [0.04, 0.0, 0.56],
        "cam_chest_pitch_deg": 46.0,
        "grommets_x": [0.42, 0.60],
        "objects": {
            "peach_bowl": {"kind": "bowl", "pos": [0.484, 0.155, 0.001], "mat": "peach_bowl"},
            "blue_bowl": {"kind": "bowl", "pos": [0.455, -0.225, 0.001], "mat": "blue_bowl"},
            "pink_plate": {"kind": "plate", "pos": [0.32, -0.31, 0.001], "mat": "pink_plate"},
            "itoen_bottle": {"kind": "itoen_bottle", "pos": [0.71, -0.16, 0.001], "mat": "itoen"},
            "coke_can_1": {"kind": "coke_can", "pos": [0.80, -0.15, 0.001], "mat": "coke_red"},
            "sprite_can": {"kind": "sprite_can", "pos": [0.76, -0.30, 0.001], "mat": "sprite_green"},
            "coke_can_2": {"kind": "coke_can", "pos": [0.82, -0.33, 0.001], "mat": "coke_red"},
        },
        "static_props": {
            "white_mouse": [0.73, 0.02, 0.015],
            "black_mouse": [0.75, -0.10, 0.015],
            "paper_stack": [0.68, -0.34, 0.001],
        },
    },
    "3333333": {
        "cam_chest_pos": [0.04, 0.0, 0.56],
        "cam_chest_pitch_deg": 46.0,
        "grommets_x": [0.42, 0.60],
        "arm_gravcomp": True,
        "arm_kp_scale": 3.0,
        "exclude_lr_fingers": True,
        "objects": {
            "itoen_bottle": {"kind": "itoen_bottle", "pos": [0.564, -0.004, 0.001], "mat": "itoen"},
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
}


def build_episode_spec(cfg: dict) -> mujoco.MjSpec:
    """Start from the base OpenYAM dual-arm spec, strip default tabletop objects, and add episode objects."""
    spec = build_spec()

    # Remove default tabletop prop bodies so each episode only has its true objects
    default_props = {
        "itoen_bottle",
        "sprite_can_mid_left",
        "pink_plate",
        "coke_can_center",
        "coke_can_back_right",
        "coke_can_front_left",
        "yellow_bowl",
        "gray_box",
        "choco_milk_carton",
        "brown_egg",
    }
    for b in list(spec.bodies):
        if b.name in default_props:
            spec.delete(b)

    # Set episode cam_chest pose
    pitch_rad = math.radians(cfg["cam_chest_pitch_deg"])
    c_p, s_p = math.cos(pitch_rad), math.sin(pitch_rad)
    # Camera looks along +X pitched downward by pitch_rad:
    #   cam_x = [0, -1, 0] (right in image = -Y world)
    #   cam_y = [sin(p), 0, cos(p)] (up in image)
    #   cam_z = cam_x x cam_y = [-cos(p), 0, sin(p)] (backward from view dir)
    cam_rot = np.array([
        [0.0, s_p, -c_p],
        [-1.0, 0.0, 0.0],
        [0.0, c_p, s_p],
    ])
    q_xyzw = Rotation.from_matrix(cam_rot).as_quat()
    for cam in spec.cameras:
        if cam.name == "cam_chest":
            cam.pos = cfg["cam_chest_pos"]
            cam.quat = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
            break

    # Add episode-specific rigid objects with realistic dimensions & friction
    for name, ocfg in cfg["objects"].items():
        kind = ocfg["kind"]
        body = spec.worldbody.add_body(name=name, pos=ocfg["pos"])
        body.add_freejoint(name=f"{name}_free")

        if kind == "itoen_bottle":
            body.add_geom(
                name=f"{name}_col",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.0315, 0.102, 0.0],
                pos=[0.0, 0.0, 0.102],
                mass=0.18,
                friction=[1.1, 0.01, 0.005],
                solref=[0.008, 1.0],
                rgba=[0.35, 0.65, 0.20, 1.0],
            )
        elif kind in ("sprite_can", "coke_can"):
            body.add_geom(
                name=f"{name}_col",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.033, 0.061, 0.0],
                pos=[0.0, 0.0, 0.061],
                mass=0.15,
                friction=[1.0, 0.01, 0.005],
                solref=[0.008, 1.0],
                rgba=[0.1, 0.6, 0.2, 1.0] if kind == "sprite_can" else [0.8, 0.1, 0.1, 1.0],
            )
        elif kind == "cup":
            body.add_geom(
                name=f"{name}_col",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.033, 0.048, 0.0],
                pos=[0.0, 0.0, 0.048],
                mass=0.06,
                friction=[1.2, 0.01, 0.005],
                solref=[0.008, 1.0],
                rgba=[0.85, 0.56, 0.38, 1.0],
            )
        elif kind == "bowl":
            # Hollow bowl approximated by a base disk + 8 rim wall segments so grippers can pinch the rim!
            r_bowl = 0.060
            h_bowl = 0.062
            body.add_geom(
                name=f"{name}_base",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.044, 0.005, 0.0],
                pos=[0.0, 0.0, 0.005],
                mass=0.04,
                friction=[1.0, 0.01, 0.005],
                rgba=[0.2, 0.4, 0.6, 1.0],
            )
            n_seg = 8
            for k in range(n_seg):
                ang = 2.0 * math.pi * k / n_seg
                cx = r_bowl * math.cos(ang)
                cy = r_bowl * math.sin(ang)
                body.add_geom(
                    name=f"{name}_rim_{k}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.006, 0.026, h_bowl * 0.5],
                    pos=[cx, cy, h_bowl * 0.5],
                    euler=[0.0, 0.0, ang],
                    mass=0.008,
                    friction=[1.2, 0.01, 0.005],
                    solref=[0.008, 1.0],
                    rgba=[0.2, 0.4, 0.6, 1.0],
                )
        elif kind == "plate":
            body.add_geom(
                name=f"{name}_col",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.088, 0.008, 0.0],
                pos=[0.0, 0.0, 0.008],
                mass=0.14,
                friction=[0.9, 0.01, 0.005],
                rgba=[0.85, 0.50, 0.75, 1.0],
            )
        elif kind == "gray_box":
            body.add_geom(
                name=f"{name}_col",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.075, 0.045, 0.025],
                pos=[0.0, 0.0, 0.025],
                mass=0.25,
                friction=[0.9, 0.01, 0.005],
                rgba=[0.65, 0.65, 0.65, 1.0],
            )

    return spec


def snapshot_frame(model: mujoco.MjModel, data: mujoco.MjData) -> dict:
    bodies = {}
    for bid in range(1, model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        bodies[bname] = {
            "pos": [round(float(x), 5) for x in data.xpos[bid]],
            "quat_wxyz": [round(float(x), 5) for x in data.xquat[bid]],
        }
    geoms = {}
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if gname and gname.endswith("_vis") and ("follower_" in gname):
            mat3 = data.geom_xmat[gid].reshape(3, 3)
            pos = data.geom_xpos[gid].copy()
            mid = int(model.geom_dataid[gid])
            if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH and mid >= 0:
                m_pos = model.mesh_pos[mid]
                m_quat = model.mesh_quat[mid]
                r_m = Rotation.from_quat([m_quat[1], m_quat[2], m_quat[3], m_quat[0]]).as_matrix()
                r_raw = mat3 @ r_m.T
                pos = pos - r_raw @ m_pos
                mat3 = r_raw
            q_xyzw = Rotation.from_matrix(mat3).as_quat()
            geoms[gname] = {
                "pos": [round(float(x), 5) for x in pos],
                "quat_wxyz": [round(float(x), 5) for x in [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]],
                "size": [round(float(x), 5) for x in model.geom_size[gid]],
            }
    cameras = {}
    for cname in ["cam_chest", "cam_wrist_l", "cam_wrist_r"]:
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cname)
        if cid >= 0:
            mat3 = data.cam_xmat[cid].reshape(3, 3)
            q_xyzw = Rotation.from_matrix(mat3).as_quat()
            cameras[cname] = {
                "pos": [round(float(x), 5) for x in data.cam_xpos[cid]],
                "quat_wxyz": [round(float(x), 5) for x in [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]],
                "fovy": round(float(model.cam_fovy[cid]), 3),
            }
    return {"bodies": bodies, "geoms": geoms, "cameras": cameras}


def map_gripper_cmd(q_real: float) -> float:
    """Apply closure squeeze offset when real gripper closes so sim jaws firmly pinch objects."""
    q = float(np.clip(q_real, 0.0, 0.0475))
    if q < 0.039:
        return max(0.0, q - 0.011)
    return q


def replay_episode(ep: str) -> None:
    cfg = EPISODE_CONFIGS[ep]
    ep_dir = EP_ROOT / ep
    jdata = json.loads((ep_dir / "joints.json").read_text(encoding="utf-8"))
    left_traj = np.asarray(jdata["measured"]["left"], dtype=np.float64)
    right_traj = np.asarray(jdata["measured"]["right"], dtype=np.float64)
    n_steps = len(left_traj)
    hz = float(jdata.get("hz", 30.0))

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
    if len(avail) > TARGET_FRAMES:
        pick_idx = np.linspace(0, len(avail) - 1, TARGET_FRAMES).round().astype(int)
        chosen = sorted(set(avail[i] for i in pick_idx))
    else:
        chosen = avail
    chosen_set = set(chosen)

    spec = build_episode_spec(cfg)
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
        fg_l = map_gripper_cmd(ql[6])
        fg_r = map_gripper_cmd(qr[6])
        data.qpos[l_qadrs[6]] = fg_l
        data.qpos[l_qadrs[7]] = fg_l
        data.qpos[r_qadrs[6]] = fg_r
        data.qpos[r_qadrs[7]] = fg_r
        data.ctrl[l_aids[6]] = fg_l
        data.ctrl[r_aids[6]] = fg_r
        mujoco.mj_forward(model, data)

    set_pose(left_traj[0], right_traj[0])
    for _ in range(150):
        mujoco.mj_step(model, data)
    set_pose(left_traj[0], right_traj[0])

    substeps = max(1, int(round((1.0 / hz) / model.opt.timestep)))
    synced_frames = []
    synced_indices = []
    for t in range(n_steps):
        ql, qr = left_traj[t], right_traj[t]
        for k in range(6):
            data.ctrl[l_aids[k]] = ql[k]
            data.ctrl[r_aids[k]] = qr[k]
        data.ctrl[l_aids[6]] = map_gripper_cmd(ql[6])
        data.ctrl[r_aids[6]] = map_gripper_cmd(qr[6])

        if t in chosen_set:
            synced_frames.append(snapshot_frame(model, data))
            synced_indices.append(t)

        for _ in range(substeps):
            mujoco.mj_step(model, data)

    # Print object max Z lift for physics diagnostics
    lift_info = []
    for oname in cfg["objects"]:
        zs = [fr["bodies"][oname]["pos"][2] for fr in synced_frames]
        dz = max(zs) - zs[0]
        if dz > 0.02:
            lift_info.append(f"{oname}:+{dz*100:.1f}cm")

    out_path = OUT_DIR / f"batch_ep_{ep}.json"
    out_path.write_text(
        json.dumps(
            {
                "ep": ep,
                "hz": hz,
                "duration_s": round(n_steps / hz, 2),
                "active_wrist": active_wrist,
                "l_motion_rad": round(l_motion, 2),
                "r_motion_rad": round(r_motion, 2),
                "config": cfg,
                "indices": synced_indices,
                "frames": synced_frames,
            }
        ),
        encoding="utf-8",
    )
    print(
        f"BATCH_REPLAY_OK ep={ep}: {len(synced_frames)} frames, active={active_wrist}, "
        f"lifts=[{', '.join(lift_info) if lift_info else 'none'}]"
    )


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ep in EPISODES:
        replay_episode(ep)
