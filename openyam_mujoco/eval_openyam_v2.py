"""Calibrated V2 closed-loop MuJoCo + pure-3D Cycles evaluator on OpenYAM.

Calibrations over V1:
  - Arm bases at OpenYAM URDF spacing y = +-0.300 m (60 cm, matching yam_geometry.py).
  - Calibrated cam_chest framing matching real Anvil OpenYAM HEAD camera.
  - Pure 3D Cycles rendering for cam_chest (removes plate.png ghost clutter & arm edges).
  - Reachable V2 tabletop layouts within active-arm workspace + real Anvil home pose.
"""

from __future__ import annotations

import argparse
import base64
import copy
import gzip
import io
import json
import math
import os
import pickle
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parent
if not (ROOT / "real_env_calibration.json").exists():
    for _cand in (Path("/data/ziqiao/openyam_mujoco"),):
        try:
            if _cand.exists():
                ROOT = _cand
                break
        except OSError:
            pass
sys.path.insert(0, str(ROOT))

# Sim-to-real settings, ON by default since 2026-12-01. Since 2026-12-07
# the fingers are the official i2rt linear_4310 tips (the real robot's part) for the render AND the collision, and the
# coke/sprite can collides as the can that is drawn. Each can be switched off:
#   OPENYAM_FINGERS      i2rt (default) | real_v4 (12-01..12-06) | original -> finger meshes (renderer reads the same variable)
#   OPENYAM_FINGER_COL   i2rt (default) | box (before 12-07)       -> finger collision (finger_col_i2rt.json, convex pieces)
#   OPENYAM_CAN_COL      vis (default) | cylinder (before 12-07)   -> coke/sprite can collision (hull of soda_can_vis.obj)
#   OPENYAM_WRIST_CALIB  wrist_cam_override_20261201.json (default) | none -> wrist-camera mounts
#   OPENYAM_START_Q      real_start_joints_20261201.json (default) | none   -> arms start at the real measured joints
#   OPENYAM_CAN_FRICTION 0.5 (default) | 0.1 (old)                          -> coke/sprite can friction
#   OPENYAM_COKE_MODEL   genie (default since 2026-12-07) | lathe (before)  -> coke can model (render + collision)
#   OPENYAM_HEAD_CAM     calib (default since 2026-12-07) | pitch46 (before) -> head camera rotation:
#                        the calibrated one (pitch 42.0 / roll 2.1 / yaw -0.9 deg) instead of the fixed 46 deg pitch that
#                        every earlier eval had by mistake (prepare_and_replay_all.py; position and fovy were always calibrated)
#   OPENYAM_BACKDROP     real (default since 2026-12-07) | none -> real lab photo beyond the table line x=0.80 m (renderer,
#                        backdrop_real.py; read by the Cycles service, set it on the container)
#   OPENYAM_FRUIT        real (default since 2026-12-08) | none (before) -> the apple and tomato that stand
#                        in front of the table line in the real head photo become 3D objects at their photo positions
#                        (FRUIT_OBJECTS; free bodies, reachable by nothing in the tasks), and the backdrop plate keeps the
#                        peach behind them (blender_assets/backdrop_fruit; read by the Cycles service too)
#   OPENYAM_MOUSE        v2 (default since 2026-12-08) | gpro (before) -> white mouse with the real
#                        mouse's boxier plan view (same 125 x 64 x 40 mm, 0.075 kg), colliding as 6 slab hulls of the drawn
#                        shell instead of a box + 2 cylinders (prepare_and_replay_all._mouse_model; renderer reads it too)
#   OPENYAM_GRIPPER_BODY i2rt (default since 2026-12-09) | yam (before) -> render only: link_6 is the
#                        official i2rt gripper body and each finger carries its rack carriage, so open fingers no longer
#                        float ~11 mm beside the old YAM housing (read by the Cycles service; set it on the container)
# 2026-12-08 fruit image (openyam-sim-v23b:fruit-20261208): OPENYAM_GRIPPER_BODY=yam
# 2026-12-07 labbg image (openyam-sim-v23b:labbg-20261207): OPENYAM_FRUIT=none OPENYAM_MOUSE=gpro
# 2026-12-07 genie-cola image (openyam-sim-v23b:genie-cola-20261207): OPENYAM_HEAD_CAM=pitch46 OPENYAM_BACKDROP=none
# 2026-12-07 i2rt image (openyam-sim-v23b:i2rt-20261207): OPENYAM_COKE_MODEL=lathe
# 2026-12-01..12-06 behaviour: OPENYAM_FINGERS=real_v4 OPENYAM_FINGER_COL=box OPENYAM_CAN_COL=cylinder
# Old (pre-2026-12-01) behaviour: OPENYAM_FINGERS=original OPENYAM_FINGER_COL=box OPENYAM_CAN_COL=cylinder
#   OPENYAM_WRIST_CALIB=none OPENYAM_START_Q=none OPENYAM_CAN_FRICTION=0.1
SIM2REAL_DEFAULTS = {
    "OPENYAM_FINGERS": "i2rt",
    "OPENYAM_FINGER_COL": "i2rt",
    "OPENYAM_CAN_COL": "vis",
    "OPENYAM_WRIST_CALIB": str(ROOT / "wrist_cam_override_20261201.json"),
    "OPENYAM_START_Q": str(ROOT / "real_start_joints_20261201.json"),
    "OPENYAM_CAN_FRICTION": "0.5",
    "OPENYAM_COKE_MODEL": "genie",
    "OPENYAM_HEAD_CAM": "calib",
    "OPENYAM_FRUIT": "real",
    "OPENYAM_MOUSE": "v2",
    "OPENYAM_GRIPPER_BODY": "i2rt",
}
for _k, _v in SIM2REAL_DEFAULTS.items():
    os.environ.setdefault(_k, _v)


def _sim2real_path(name: str) -> str | None:
    v = os.environ.get(name, "").strip()
    return None if v.lower() in ("", "none", "off", "original") else v


# OPENYAM_FINGER_COL=i2rt (default since 2026-12-07): finger collision = convex pieces of the official i2rt linear_4310
# tips at the mount fitted to the real wrist-camera frames (finger_col_i2rt.json: per finger, hull vertices in the
# finger body frame; built by bench_coke/geomcheck/build_i2rt_fingers.py). The old pad/base/diag boxes stay in the model
# (min_dist still uses the pad box position) but collide with nothing. Same code and contact values as the bench's
# BENCH_FINGER_COL=i2rt (sweep fi2rt, 2026-12-06). OPENYAM_FINGER_COL=box -> the old boxes, unchanged.
_FINGER_PIECE_KW = dict(condim=6, friction=[2.0, 0.20, 0.04], solref=[0.004, 1.0], solimp=[0.95, 0.995, 0.001, 0.5, 2.0])


def _finger_col_file() -> Path | None:
    v = os.environ.get("OPENYAM_FINGER_COL", "").strip()
    if v.lower() in ("", "none", "off", "box", "original"):
        return None
    return Path(v) if v.endswith(".json") else ROOT / f"finger_col_{v}.json"


def apply_finger_collision(spec) -> int:
    path = _finger_col_file()
    if path is None:
        return 0
    tag = path.stem.replace("finger_col_", "")
    fc = json.loads(path.read_text())
    for g in spec.geoms:
        if g.name.startswith("follower_") and g.name.endswith(("_finger_pad_col", "_finger_base_col", "_finger_diag_col")):
            g.contype = 0
            g.conaffinity = 0
            g.group = 5
    for fname, pcs in fc["pieces"].items():
        for k, pc in enumerate(pcs):
            spec.add_mesh(name=f"fingercol_{tag}_{fname}_{k}", uservert=[c for p in pc for c in p])
    added = 0
    for b in list(spec.bodies):
        for arm in "lr":
            for fname, pcs in fc["pieces"].items():
                if b.name != f"follower_{arm}_{fname}":
                    continue
                for k in range(len(pcs)):
                    b.add_geom(name=f"follower_{arm}_{fname}_{tag}_{k}_col", type=mujoco.mjtGeom.mjGEOM_MESH,
                               meshname=f"fingercol_{tag}_{fname}_{k}", group=3, contype=1, conaffinity=1,
                               rgba=[0.90, 0.80, 0.15, 0.55], **_FINGER_PIECE_KW)
                    added += 1
    want = 2 * sum(len(v) for v in fc["pieces"].values())
    if added != want:
        raise SystemExit(f"OPENYAM_FINGER_COL={tag}: added {added} finger pieces, expected {want}")
    return added


# OPENYAM_CAN_COL=vis (default since 2026-12-07): coke/sprite can collision = the convex hull of the rendered can
# (blender_assets/meshes/soda_can_vis.obj, the mesh Cycles draws at the can body's pose). The cylinder is r 33 mm to the
# top, the drawn can narrows above 107 mm to r 27 mm, and the fingers pressed on an invisible edge 1-4 mm off the drawn
# can. The cylinder stays with its mass (mass and inertia unchanged) but collides with nothing; the hull geom has no mass
# and copies the cylinder's contact values. Same as the bench's BENCH_CAN_COL=vis. OPENYAM_CAN_COL=cylinder -> unchanged.
def _can_col_mode() -> str | None:
    v = os.environ.get("OPENYAM_CAN_COL", "").strip().lower()
    if v in ("", "none", "off", "cylinder", "original"):
        return None
    if v != "vis":
        raise SystemExit(f"OPENYAM_CAN_COL={v!r}: only 'vis' or 'cylinder'")
    return v


# OPENYAM_COKE_MODEL=genie (default since 2026-12-07): coke cans are the GenieSim real_cola_can_v2
# (64.6 x 115.2 mm; the renderer draws genie_cola_{label,shell}_vis.obj, see blender_batch_render_cases.py). With
# OPENYAM_CAN_COL=vis the coke can then collides as genie_cola_col_hull.obj (hull of both drawn meshes), and its massless-
# collision-free cylinder (which only carries the mass, 0.39 kg unchanged) gets the genie size so the centre of mass and
# inertia match. sprite_can keeps the lathe can. OPENYAM_COKE_MODEL=lathe -> the old can everywhere.
def _coke_model() -> str:
    v = os.environ.get("OPENYAM_COKE_MODEL", "genie").strip().lower()
    if v not in ("genie", "lathe"):
        raise SystemExit(f"OPENYAM_COKE_MODEL={v!r}: only 'genie' or 'lathe'")
    return v


GENIE_COLA_R, GENIE_COLA_HALF_H = 0.0323, 0.0576


# OPENYAM_FRUIT=real (default since 2026-12-08): the apple and the tomato of the real head photo (head_live_0140.jpg),
# placed where they stand on the real table (sphere fits of the photo through the calibrated head camera onto the table
# plane, then moved by the pixel offsets of the first render: apple 8.5 px left / 6 px up, tomato 3.5 px left and 5 mm
# back so it just touches the apple; apple 93 mm, tomato 44 mm). Added after the task placement, so no task object is ever moved onto them: task
# object centres stay at x <= 0.62 m (narrow) / 0.58 m (wide), the fruit stands at x 0.66-0.80 m, y -0.33..-0.23 m.
FRUIT_OBJECTS = {
    "fruit_apple": {"kind": "apple", "pos": [0.7208, -0.2744, 0.001], "euler_z_deg": 0.0, "mat": "genie_apple"},
    "fruit_tomato": {"kind": "tomato", "pos": [0.781, -0.2397, 0.001], "mat": "tomato"},
}


def _fruit_mode() -> str:
    v = os.environ.get("OPENYAM_FRUIT", "none").strip().lower()
    if v in ("", "off", "0"):
        v = "none"
    if v not in ("real", "none"):
        raise SystemExit(f"OPENYAM_FRUIT={v!r}: only 'real' or 'none'")
    return v


def _obj_verts(path: Path) -> list[float]:
    return [float(x) for line in path.read_text().splitlines() if line.startswith("v ") for x in line.split()[1:4]]


def apply_can_collision(spec, objects: dict) -> int:
    if _can_col_mode() is None:
        return 0
    cans = [n for n, o in objects.items() if o.get("kind") in ("coke_can", "sprite_can")]
    if not cans:
        return 0
    genie = _coke_model() == "genie"
    hull_of = {n: ("genie_cola_hull" if genie and objects[n].get("kind") == "coke_can" else "can_vis_hull") for n in cans}
    mesh_dir = ROOT / "blender_assets" / "meshes"
    if "can_vis_hull" in hull_of.values():
        spec.add_mesh(name="can_vis_hull", uservert=_obj_verts(mesh_dir / "soda_can_vis.obj"))  # no faces -> hull
    if "genie_cola_hull" in hull_of.values():
        spec.add_mesh(name="genie_cola_hull", uservert=_obj_verts(mesh_dir / "genie_cola_col_hull.obj"))
    n = 0
    for g in list(spec.geoms):
        for name in cans:
            if g.name != f"{name}_col":
                continue
            g.contype = 0
            g.conaffinity = 0
            g.group = 5
            if hull_of[name] == "genie_cola_hull":
                g.size = [GENIE_COLA_R, GENIE_COLA_HALF_H, 0.0]
                g.pos = [0.0, 0.0, GENIE_COLA_HALF_H]
            spec.body(name).add_geom(name=f"{name}_vishull_col", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=hull_of[name],
                                     mass=0.0, group=3, contype=1, conaffinity=1, priority=g.priority, condim=g.condim,
                                     friction=list(g.friction), solref=list(g.solref), solimp=list(g.solimp),
                                     margin=g.margin, gap=g.gap, rgba=[0.9, 0.2, 0.2, 0.5])
            n += 1
    if n != len(cans):
        raise SystemExit(f"OPENYAM_CAN_COL=vis: replaced {n} of {len(cans)} can collision geoms")
    return n


import prepare_and_replay_all as pra
from yam_fk import batch_yam_fk


JOINT_LIM = np.array(
    [[-2.618, 3.054], [0.0, 3.665], [0.0, 3.665], [-1.571, 1.571], [-1.571, 1.571], [-2.094, 2.094]],
    dtype=np.float64,
)

# Exact OpenYAM-to-ABC station frame transform (from yam_geometry.py constants)
ARM_BASE_LEFT = np.array([-0.00017, 0.00015, -0.00936], dtype=np.float64)
OPENYAM_BASE_IN_WORLD = {
    "left": np.array([0.0, 0.3, 0.0], dtype=np.float64),
    "right": np.array([0.0, -0.3, 0.0], dtype=np.float64),
}
ROBOT_IN_OPENYAM_WORLD = OPENYAM_BASE_IN_WORLD["left"] - ARM_BASE_LEFT + np.array([0.0, 0.0, -0.0095])
ARM_OFFSET = {
    arm: (-ROBOT_IN_OPENYAM_WORLD) + OPENYAM_BASE_IN_WORLD[arm] + np.array([0.0, 0.0, -0.0095])
    for arm in ("left", "right")
}


def tcp_from_openyam_joints(arm: str, joints: np.ndarray) -> np.ndarray:
    local, valid = batch_yam_fk(np.asarray(joints, dtype=np.float64).reshape(1, 6))
    if not valid[0]:
        raise ValueError(f"{arm}: invalid joints")
    T = local[0].copy()
    T[:3, 3] += ARM_OFFSET[arm]
    return T


def ik_from_tcp_robot(arm: str, T_target: np.ndarray, q0: np.ndarray, iters: int = 45, lam: float = 1e-4) -> tuple[np.ndarray, float, float]:
    """3-stage box-constrained IK solving `tcp_from_openyam_joints(arm, q) == T_target`."""
    q = np.clip(np.asarray(q0, dtype=np.float64).copy(), JOINT_LIM[:, 0], JOINT_LIM[:, 1])
    pt = T_target[:3, 3] - ARM_OFFSET[arm]
    Rt = T_target[:3, :3]
    wr, h = 0.3, 1e-5

    def err(F: np.ndarray, wr_val: float = wr) -> np.ndarray:
        dpos = pt - F[..., :3, 3]
        drot = np.einsum("ij,...kj->...ik", Rt, F[..., :3, :3])
        rv = Rot.from_matrix(drot).as_rotvec()
        return np.concatenate([dpos, wr_val * rv], axis=-1)

    for _ in range(iters):
        Q = np.vstack([q, q + h * np.eye(6)])
        F = batch_yam_fk(Q)[0]
        E = err(F)
        e = E[0]
        if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) / wr < 1e-3:
            break
        J = -(E[1:] - e).T / h
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
        q = np.clip(q + np.clip(dq, -0.35, 0.35), JOINT_LIM[:, 0], JOINT_LIM[:, 1])

    def eval_sol(qv: np.ndarray) -> tuple[np.ndarray, float, float]:
        qv_c = np.clip(qv, JOINT_LIM[:, 0], JOINT_LIM[:, 1])
        F_end = batch_yam_fk(qv_c.reshape(1, 6))[0][0]
        e_end = err(F_end, wr)
        return qv_c, float(np.linalg.norm(e_end[:3])), float(np.degrees(np.linalg.norm(e_end[3:]) / wr))

    best_q, best_perr, best_rerr = eval_sol(q)
    if best_perr < 0.005:
        return best_q, best_perr, best_rerr

    def trf_res(qv: np.ndarray, wr_val: float) -> np.ndarray:
        F_one = batch_yam_fk(np.asarray(qv, dtype=np.float64).reshape(1, 6))[0][0]
        return err(F_one, wr_val)

    # Stage 2: box-constrained 6-DoF TRF (warm-start, then multi-start if >= 10 mm)
    seeds = [best_q]
    for seed_q in seeds:
        sol = least_squares(
            lambda qv: trf_res(qv, 0.3),
            seed_q,
            bounds=(JOINT_LIM[:, 0], JOINT_LIM[:, 1]),
            method="trf",
            ftol=1e-4,
            xtol=1e-4,
            max_nfev=35,
        )
        cand_q, cand_p, cand_r = eval_sol(sol.x)
        if cand_p < best_perr:
            best_q, best_perr, best_rerr = cand_q, cand_p, cand_r
    if best_perr >= 0.010:
        for alt_q in (
            np.clip(ANVIL_HOME_Q7[:6], JOINT_LIM[:, 0], JOINT_LIM[:, 1]),
            np.array([0.0, 1.2, 1.5, -0.5, 0.0, 0.0], dtype=np.float64),
        ):
            sol = least_squares(
                lambda qv: trf_res(qv, 0.3),
                alt_q,
                bounds=(JOINT_LIM[:, 0], JOINT_LIM[:, 1]),
                method="trf",
                ftol=1e-4,
                xtol=1e-4,
                max_nfev=35,
            )
            cand_q, cand_p, cand_r = eval_sol(sol.x)
            if cand_p < best_perr:
                best_q, best_perr, best_rerr = cand_q, cand_p, cand_r
            if best_perr < 0.005:
                break

    # Stage 3: position-priority box-constrained TRF when wrist limits stall 6-DoF orientation
    if best_perr >= 0.010:
        sol = least_squares(
            lambda qv: trf_res(qv, 0.03),
            best_q,
            bounds=(JOINT_LIM[:, 0], JOINT_LIM[:, 1]),
            method="trf",
            ftol=1e-4,
            xtol=1e-4,
            max_nfev=40,
        )
        cand_q, cand_p, cand_r = eval_sol(sol.x)
        if cand_p < best_perr:
            best_q, best_perr, best_rerr = cand_q, cand_p, cand_r

    return best_q, best_perr, best_rerr


def verify_fk_ik_contract() -> None:
    rng = np.random.default_rng(123)
    max_q_err = 0.0
    max_pos_mm = 0.0
    for arm in ("left", "right"):
        for _ in range(5):
            q_true = rng.uniform([-0.8, 0.3, 0.3, -0.5, -0.5, -0.8], [0.8, 1.8, 1.8, 0.5, 0.5, 0.8])
            T = tcp_from_openyam_joints(arm, q_true)
            q_init = q_true + rng.uniform(-0.08, 0.08, size=6)
            q_sol, perr, _ = ik_from_tcp_robot(arm, T, q_init)
            max_q_err = max(max_q_err, float(np.max(np.abs(q_sol - q_true))))
            max_pos_mm = max(max_pos_mm, perr * 1000.0)
    # Wrist-limit stress pose near joint4/5 limits with 20 deg orientation perturbation
    q_wrist = np.array([0.2, 1.0, 1.2, 1.52, -1.52, 0.4], dtype=np.float64)
    T_stress = tcp_from_openyam_joints("right", q_wrist)
    T_stress[:3, :3] = T_stress[:3, :3] @ Rot.from_euler("xyz", [20.0, 0.0, 0.0], degrees=True).as_matrix()
    _, stress_perr, _ = ik_from_tcp_robot("right", T_stress, ANVIL_HOME_Q7[:6])
    stress_mm = stress_perr * 1000.0
    assert max_pos_mm < 0.25, f"FK/IK roundtrip pos err too high: {max_pos_mm:.3f} mm"
    assert stress_mm < 10.0, f"FK/IK wrist-limit stress pos err too high: {stress_mm:.2f} mm"
    print(f"FK_IK_CONTRACT_OK max_pos_err={max_pos_mm:.4f}mm stress={stress_mm:.2f}mm max_dq={max_q_err:.2e}rad", flush=True)


class CyclesClient:
    def __init__(self, port: int):
        self.port = port

    def call(self, payload: dict, timeout: float = 120.0) -> dict:
        blob = pickle.dumps(payload, protocol=4)
        with socket.create_connection(("127.0.0.1", self.port), timeout=timeout) as s:
            s.sendall(struct.pack(">I", len(blob)) + blob)
            head = b""
            while len(head) < 4:
                c = s.recv(4 - len(head))
                if not c:
                    raise ConnectionError("cycles daemon closed")
                head += c
            (ln,) = struct.unpack(">I", head)
            buf = bytearray()
            while len(buf) < ln:
                c = s.recv(min(ln - len(buf), 1 << 20))
                if not c:
                    raise ConnectionError("cycles daemon truncated")
                buf.extend(c)
        rep = pickle.loads(bytes(buf))
        if not rep.get("ok"):
            raise RuntimeError(f"cycles error: {rep.get('error')}")
        return rep


def encode_b64_jpeg(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def composite_three_views(rep: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if "chest_png" in rep:
        chest = np.asarray(Image.open(io.BytesIO(rep["chest_png"])).convert("RGB").resize((480, 270), Image.Resampling.LANCZOS), dtype=np.uint8)
        wl = np.asarray(Image.open(io.BytesIO(rep["wl_png"])).convert("RGB").resize((480, 270), Image.Resampling.LANCZOS), dtype=np.uint8)
        wr = np.asarray(Image.open(io.BytesIO(rep["wr_png"])).convert("RGB").resize((480, 270), Image.Resampling.LANCZOS), dtype=np.uint8)
    else:
        chest = np.asarray(Image.open(rep["chest_path"]).convert("RGB").resize((480, 270), Image.Resampling.LANCZOS), dtype=np.uint8)
        wl = np.asarray(Image.open(rep["wl_path"]).convert("RGB").resize((480, 270), Image.Resampling.LANCZOS), dtype=np.uint8)
        wr = np.asarray(Image.open(rep["wr_path"]).convert("RGB").resize((480, 270), Image.Resampling.LANCZOS), dtype=np.uint8)
    return chest, wl, wr


def policy_gripper_cmd(g01: float, gripper_threshold: float = -1.0) -> float:
    g = float(np.clip(g01, 0.0, 1.0))
    if gripper_threshold >= 0.0:
        return 0.044 if g >= gripper_threshold else 0.0
    q = g * 0.044
    return max(0.0, q - 0.006) if g < 0.25 else q


TASKS_V2 = [
    {
        "name": "pick_white_mouse",
        "instruction": "Pick up the white mouse using right arm",
        "target_body": "white_mouse",
        "active_arm": "right",
        "deltas_xy": [
            (0.0, 0.0), (+0.025, +0.020), (-0.025, -0.020), (+0.030, -0.020),
            (-0.030, +0.020), (+0.035, 0.0), (-0.035, 0.0), (0.0, +0.028),
        ],
        "objects": {
            "white_mouse": {"kind": "mouse", "pos": [0.42, -0.22, 0.001], "mat": "white_mouse"},
            "coke_can_1": {"kind": "coke_can", "pos": [0.46, -0.05, 0.001], "mat": "coke_red"},
            "blue_bowl": {"kind": "bowl", "pos": [0.44, 0.24, 0.001], "mat": "blue_bowl"},
            "peach_bowl": {"kind": "bowl", "pos": [0.62, 0.16, 0.001], "mat": "peach_bowl"},
        },
    },
    {
        "name": "pick_green_bottle",
        "instruction": "Pick up the green bottle using right arm",
        "target_body": "itoen_bottle",
        "active_arm": "right",
        "deltas_xy": [
            (0.0, 0.0), (+0.025, -0.020), (-0.025, +0.020), (+0.030, +0.020),
            (-0.030, -0.020), (+0.035, 0.0), (-0.035, 0.0), (0.0, -0.028),
        ],
        "objects": {
            "itoen_bottle": {"kind": "itoen_bottle", "pos": [0.42, -0.24, 0.001], "mat": "itoen"},
            "coke_can_1": {"kind": "coke_can", "pos": [0.48, -0.06, 0.001], "mat": "coke_red"},
            "blue_bowl": {"kind": "bowl", "pos": [0.45, 0.22, 0.001], "mat": "blue_bowl"},
            "pink_plate": {"kind": "plate", "pos": [0.56, -0.10, 0.001], "mat": "pink_plate"},
        },
    },
    {
        "name": "pick_tan_cup",
        "instruction": "Pick up the cup using left arm",
        "target_body": "tan_cup",
        "active_arm": "left",
        "deltas_xy": [
            (0.0, 0.0), (+0.025, -0.020), (-0.025, +0.020), (+0.030, +0.020),
            (-0.030, -0.020), (+0.035, 0.0), (-0.035, 0.0), (0.0, +0.028),
        ],
        "objects": {
            "tan_cup": {"kind": "cup", "pos": [0.42, 0.22, 0.001], "mat": "tan_cup"},
            "blue_bowl": {"kind": "bowl", "pos": [0.46, 0.02, 0.001], "mat": "blue_bowl"},
            "coke_can_1": {"kind": "coke_can", "pos": [0.45, -0.22, 0.001], "mat": "coke_red"},
            "peach_bowl": {"kind": "bowl", "pos": [0.60, 0.12, 0.001], "mat": "peach_bowl"},
        },
    },
    {
        "name": "pick_peach_bowl",
        "instruction": "Pick up the orange bowl using left arm",
        "target_body": "peach_bowl",
        "active_arm": "left",
        "deltas_xy": [
            (0.0, 0.0), (+0.025, -0.020), (-0.025, +0.020), (+0.030, +0.020),
            (-0.030, -0.020), (+0.035, 0.0), (-0.035, 0.0), (0.0, +0.028),
        ],
        "objects": {
            "peach_bowl": {"kind": "bowl", "pos": [0.42, 0.22, 0.001], "mat": "peach_bowl"},
            "blue_bowl": {"kind": "bowl", "pos": [0.44, -0.22, 0.001], "mat": "blue_bowl"},
            "pink_plate": {"kind": "plate", "pos": [0.55, -0.16, 0.001], "mat": "pink_plate"},
            "coke_can_1": {"kind": "coke_can", "pos": [0.58, 0.02, 0.001], "mat": "coke_red"},
        },
    },
    {
        "name": "pick_coke_can",
        "instruction": "Pick up the red can using right arm",
        "target_body": "coke_can_1",
        "active_arm": "right",
        "deltas_xy": [
            (0.0, 0.0), (+0.025, +0.020), (-0.025, -0.020), (+0.030, -0.020),
            (-0.025, +0.020), (+0.035, 0.0), (-0.030, 0.0), (0.0, -0.028),
        ],
        "objects": {
            "coke_can_1": {"kind": "coke_can", "pos": [0.42, -0.15, 0.001], "mass": 0.39, "mat": "coke_red"},
            "white_mouse": {"kind": "mouse", "pos": [0.36, -0.02, 0.001], "mat": "white_mouse"},
            "blue_bowl": {"kind": "bowl", "pos": [0.45, 0.22, 0.001], "mat": "blue_bowl"},
            "peach_bowl": {"kind": "bowl", "pos": [0.58, 0.14, 0.001], "mat": "peach_bowl"},
        },
    },
]

ANVIL_HOME_Q7 = np.array([0.0, 0.8215, 0.6823, -0.2314, 0.0, 0.0, 0.044], dtype=np.float64)
REST_HOME_Q7 = np.array([0.0, 0.54, 0.54, 0.19, 0.0, 0.0, 0.044], dtype=np.float64)


WIDE_TARGET_ZONES = [
    (0.34, +0.20),  # s0: near-outer (100% clear)
    (0.49, +0.11),  # s1: far-active (inside gripper tip, 100% clear)
    (0.38, +0.05),  # s2: mid-inner (100% clear)
    (0.30, +0.23),  # s3: front-outer flank (in front of arm shadow)
    (0.31, +0.11),  # s4: near-inner (100% clear)
    (0.48, +0.04),  # s5: far-center (100% clear)
    (0.41, +0.14),  # s6: mid-active (inside gripper tip, 100% clear)
    (0.37, -0.02),  # s7: cross-midline (past center toward opposite side)
]
_TASK_INDEX_BY_NAME = {t["name"]: idx for idx, t in enumerate(TASKS_V2)}


def _wide_pair_clearance(kind_a: str, kind_b: str) -> float:
    wide_a = kind_a in ("bowl", "plate")
    wide_b = kind_b in ("bowl", "plate")
    if wide_a and wide_b:
        return 0.20
    if wide_a or wide_b:
        return 0.17
    return 0.15


def _in_arm_shadow(x: float, y: float) -> bool:
    return (0.35 <= x <= 0.51) and (abs(y) >= 0.20)


def apply_wide_placement(cfg: dict, task: dict, seed_idx: int) -> None:
    """Deterministically place target across unoccluded wide zones and randomize distractors without overlap."""
    task_idx = _TASK_INDEX_BY_NAME.get(task["name"], 0)
    y_sign = -1.0 if task["active_arm"] == "right" else 1.0
    base_y = y_sign * 0.1779
    rng = np.random.default_rng(700000 + task_idx * 1000 + int(seed_idx))

    tname = task["target_body"]
    tcfg = cfg["objects"][tname]
    tkind = str(tcfg["kind"])

    if 0 <= seed_idx < len(WIDE_TARGET_ZONES):
        zx, zy_signed = WIDE_TARGET_ZONES[seed_idx]
        tx = float(np.clip(zx + rng.uniform(-0.010, 0.010), 0.295, 0.50))
        ty_signed = float(np.clip(zy_signed + rng.uniform(-0.010, 0.010), -0.03, 0.24))
        ty = y_sign * ty_signed
        if tx >= 0.35 and abs(ty) > 0.175:
            ty = math.copysign(0.175, ty)
    else:
        tx, ty = 0.40, y_sign * 0.12
        for _ in range(400):
            cx = float(rng.uniform(0.295, 0.50))
            cy_s = float(rng.uniform(-0.03, 0.24))
            cy = y_sign * cy_s
            if not (cx >= 0.35 and abs(cy_s) > 0.175) and math.hypot(cx, cy - base_y) <= 0.505:
                tx, ty = cx, cy
                break

    dy_base = ty - base_y
    reach = math.hypot(tx, dy_base)
    if reach > 0.505:
        scale = 0.500 / reach
        tx = tx * scale
        ty = base_y + dy_base * scale

    tcfg["pos"][0] = round(float(tx), 4)
    tcfg["pos"][1] = round(float(ty), 4)
    if tkind == "mouse":
        tcfg["euler_z_deg"] = round(float(rng.uniform(-45.0, 45.0)), 1)
    else:
        tcfg["euler_z_deg"] = round(float(rng.uniform(-180.0, 180.0)), 1)

    placed = [(float(tcfg["pos"][0]), float(tcfg["pos"][1]), tkind)]

    distractor_names = sorted(
        (oname for oname in cfg["objects"].keys() if oname != tname),
        key=lambda n: (0 if cfg["objects"][n]["kind"] in ("bowl", "plate") else 1, n),
    )
    for oname in distractor_names:
        ocfg = cfg["objects"][oname]
        okind = str(ocfg["kind"])
        chosen = None
        for _ in range(2000):
            dx = round(float(rng.uniform(0.30, 0.58)), 4)
            dy = round(float(rng.uniform(-0.28, 0.28)), 4)
            if _in_arm_shadow(dx, dy):
                continue
            if all(math.hypot(dx - px, dy - py) >= _wide_pair_clearance(okind, pkind) for px, py, pkind in placed):
                chosen = (dx, dy)
                break
        if chosen is None:
            best_min_d = -1.0
            for gx in np.linspace(0.30, 0.58, 30):
                for gy in np.linspace(-0.28, 0.28, 29):
                    gx_r = round(float(gx), 4)
                    gy_r = round(float(gy), 4)
                    if _in_arm_shadow(gx_r, gy_r):
                        continue
                    min_d = min(
                        math.hypot(gx_r - px, gy_r - py) - _wide_pair_clearance(okind, pkind)
                        for px, py, pkind in placed
                    )
                    if min_d > best_min_d:
                        best_min_d = min_d
                        chosen = (gx_r, gy_r)
        ocfg["pos"][0] = chosen[0]
        ocfg["pos"][1] = chosen[1]
        if okind == "mouse":
            ocfg["euler_z_deg"] = round(float(rng.uniform(-45.0, 45.0)), 1)
        else:
            ocfg["euler_z_deg"] = round(float(rng.uniform(-180.0, 180.0)), 1)
        placed.append((float(ocfg["pos"][0]), float(ocfg["pos"][1]), okind))


def build_v2_spec_and_cfg(
    task: dict,
    seed_idx: int,
    cam_pos: list[float],
    cam_pitch: float,
    cam_fovy: float,
    real_calib: dict | None = None,
    placement_suite: str = "narrow",
):
    cfg = {
        "cam_chest_pos": list(cam_pos),
        "cam_chest_pitch_deg": float(cam_pitch),
        "arm_gravcomp": True,
        "arm_kp_scale": 3.0,
        "objects": copy.deepcopy(task["objects"]),
    }
    tname = task["target_body"]
    if placement_suite == "wide":
        apply_wide_placement(cfg, task, seed_idx)
    else:
        dx, dy = task["deltas_xy"][seed_idx]
        cfg["objects"][tname]["pos"][0] += dx
        cfg["objects"][tname]["pos"][1] += dy

    half_y = 0.300
    if real_calib is not None:
        cc = real_calib["cam_chest"]
        dyn = real_calib["dynamics"]
        tb = dict(real_calib.get("tabletop") or {})
        cfg["cam_chest_pos"] = list(cc["pos"])
        cfg["cam_chest_quat_wxyz"] = list(cc["quat_wxyz_mj"])
        cfg["cam_chest_fovy"] = float(cc["fovy_deg"])
        cfg["wrist_cam_calib"] = {
            "cam_wrist_l": real_calib["cam_wrist_l"],
            "cam_wrist_r": real_calib["cam_wrist_r"],
        }
        cfg["arm_kp_scale"] = 1.0
        cfg["arm_gravcomp_val"] = float(dyn["arm_gravcomp"])
        cfg["arm_kp_scales"] = list(dyn["arm_kp_scales"])
        if dyn.get("per_arm"):
            cfg["arm_kp_scales_per_arm"] = {
                "left": list(dyn["per_arm"]["left"]["kp_scales"]),
                "right": list(dyn["per_arm"]["right"]["kp_scales"]),
            }
            cfg["arm_frictionloss_nm_per_arm"] = {
                "left": list(dyn["per_arm"]["left"]["frictionloss_nm"]),
                "right": list(dyn["per_arm"]["right"]["frictionloss_nm"]),
            }
        cfg["arm_kv_scale"] = float(dyn.get("arm_kv_scale", 1.0))
        cfg["arm_damping_scale"] = float(dyn.get("arm_damping_scale", 1.0))
        if dyn.get("arm_kv_nm_s_per_rad") is not None:
            cfg["arm_kv_nm_s_per_rad"] = list(dyn["arm_kv_nm_s_per_rad"])
        if dyn.get("arm_dof_damping_nm_s_per_rad") is not None:
            v = dyn["arm_dof_damping_nm_s_per_rad"]
            cfg["arm_dof_damping_nm_s_per_rad"] = list(v) if isinstance(v, (list, tuple)) else float(v)
        cfg["arm_frictionloss_nm"] = list(dyn["arm_frictionloss_nm"])
        arm_v = dyn["arm_armature"]
        cfg["arm_armature"] = list(arm_v) if isinstance(arm_v, (list, tuple)) else float(arm_v)
        if dyn.get("arm_dof_solref") is not None:
            cfg["arm_dof_solref"] = list(dyn["arm_dof_solref"])
        if dyn.get("arm_dof_solimp") is not None:
            cfg["arm_dof_solimp"] = list(dyn["arm_dof_solimp"])
        cfg["cmd_delay_ms"] = float(dyn.get("cmd_delay_ms", 0.0))
        cfg["gripper_max_speed_m_s"] = dict((real_calib.get("gripper") or {}).get("finger_peak_speed_m_s") or {"left": 0.165, "right": 0.13})
        cfg["tabletop"] = tb
        cfg["cam_intrinsics"] = {
            k: {"cx": float(real_calib[k]["cx"]), "cy": float(real_calib[k]["cy"])}
            for k in ("cam_chest", "cam_wrist_l", "cam_wrist_r")
            if k in real_calib
        }
        half_y = float(cc["half_base_y_m"])
        if tb.get("z_table_m") is not None:
            zt = float(tb["z_table_m"])
            for ocfg in cfg["objects"].values():
                ocfg["pos"][2] = zt + 0.001

    if _fruit_mode() == "real":
        z_obj = (float(real_calib["tabletop"]["z_table_m"]) + 0.001
                 if real_calib is not None and (real_calib.get("tabletop") or {}).get("z_table_m") is not None else 0.001)
        for fname, fcfg in FRUIT_OBJECTS.items():
            if fname in cfg["objects"]:
                raise SystemExit(f"OPENYAM_FRUIT: object name {fname} already in task {task['name']}")
            fo = copy.deepcopy(fcfg)
            fo["pos"][2] = z_obj
            cfg["objects"][fname] = fo

    spec = pra.build_dynamic_spec(cfg)
    for b in spec.bodies:
        if b.name == "follower_l_base_link":
            b.pos = [0.0, half_y, 0.020]
        elif b.name == "follower_r_base_link":
            b.pos = [0.0, -half_y, 0.020]
    rail_hy = 0.38 if real_calib is None else max(0.24, half_y + 0.08)
    for g in spec.geoms:
        if g.name in ("mount_rail_vis", "mount_rail_col"):
            g.size = [0.045, rail_hy, 0.0225]
    for cam in spec.cameras:
        if cam.name == "cam_chest" and cfg.get("cam_chest_fovy") is None:
            cam.fovy = float(cam_fovy)
    apply_finger_collision(spec)
    apply_can_collision(spec, cfg["objects"])
    return spec, cfg


def run_episode(
    ckpt_tag: str,
    policy_port: int | None,
    cyc: CyclesClient,
    task: dict,
    seed_idx: int,
    max_chunks: int,
    exec_steps: int,
    init_pose: str,
    ar_window_chunks: int,
    cam_pos: list[float],
    cam_pitch: float,
    cam_fovy: float,
    out_dir: Path,
    save_video: bool,
    save_chunk0: bool,
    render_only: bool = False,
    gripper_threshold: float = -1.0,
    triview_windows: int = 0,
    omit_steps: bool = False,
    infer_pause_s: float = 0.0,
    real_calib: dict | None = None,
    save_traj: bool = False,
    traj_stride: int = 2,
    remote_render: bool = False,
    placement_suite: str = "narrow",
    praxis_ar: bool = False,
    denoise_steps: int = 10,
) -> dict:
    if ar_window_chunks > 0:
        assert exec_steps == 32, f"AR window protocol requires exec_steps==32, got {exec_steps}"
    if praxis_ar:
        assert exec_steps == 40, f"Praxis AR protocol requires exec_steps==40, got {exec_steps}"

    spec, cfg = build_v2_spec_and_cfg(
        task, seed_idx, cam_pos, cam_pitch, cam_fovy, real_calib=real_calib, placement_suite=placement_suite
    )
    model = spec.compile()
    data = mujoco.MjData(model)

    q0 = ANVIL_HOME_Q7 if init_pose == "anvil_home" else REST_HOME_Q7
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

    # OPENYAM_START_Q=<json {"left": [6], "right": [6]}>: start each arm at the real robot's measured start joints
    # (the real arms sag below the commanded home, the left j3 by ~3 deg). Unset: both arms at the commanded home.
    q0_l, q0_r = q0[:6], q0[:6]
    if _sim2real_path("OPENYAM_START_Q") and init_pose == "anvil_home":
        _sq = json.loads(Path(_sim2real_path("OPENYAM_START_Q")).read_text())
        q0_l, q0_r = np.asarray(_sq["left"][:6], dtype=np.float64), np.asarray(_sq["right"][:6], dtype=np.float64)
    for k in range(6):
        data.qpos[l_qadrs[k]] = q0_l[k]; data.ctrl[l_aids[k]] = q0_l[k]
        data.qpos[r_qadrs[k]] = q0_r[k]; data.ctrl[r_aids[k]] = q0_r[k]
    g0 = float(np.clip(q0[6], 0.0, 0.044))
    data.qpos[l_qadrs[6]] = data.qpos[l_qadrs[7]] = g0
    data.qpos[r_qadrs[6]] = data.qpos[r_qadrs[7]] = g0
    data.ctrl[l_aids[6]], data.ctrl[r_aids[6]] = g0, g0
    for _ in range(100):
        mujoco.mj_step(model, data)

    tname = task["target_body"]
    obj_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tname)
    act_side = "l" if task["active_arm"] == "left" else "r"
    pad_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"follower_{act_side}_left_finger_pad_col")
    pad_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"follower_{act_side}_right_finger_pad_col")
    table_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_top_col")

    # Finger-on-target contact (finger_contact_steps, both_pad_grasp): the pad box while it collides (OPENYAM_FINGER_COL=box,
    # unchanged), otherwise every colliding geom on that finger body (the i2rt pieces).
    def _finger_contact_gids(pad_gid: int) -> set[int]:
        if model.geom_contype[pad_gid] or model.geom_conaffinity[pad_gid]:
            return {pad_gid}
        bid = int(model.geom_bodyid[pad_gid])
        return {gi for gi in range(model.ngeom)
                if int(model.geom_bodyid[gi]) == bid and (model.geom_contype[gi] or model.geom_conaffinity[gi])}

    pad_l_set, pad_r_set = _finger_contact_gids(pad_l), _finger_contact_gids(pad_r)
    l_robot_gids = {
        gi for gi in range(model.ngeom)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gi) or "").startswith("follower_l_")
        and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gi) or "").endswith("_col")
    }
    r_robot_gids = {
        gi for gi in range(model.ngeom)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gi) or "").startswith("follower_r_")
        and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gi) or "").endswith("_col")
    }
    robot_gids = l_robot_gids | r_robot_gids
    target_gids = {gi for gi in range(model.ngeom) if int(model.geom_bodyid[gi]) == obj_id}
    p0 = data.xpos[obj_id].copy()

    cyc.call({
        "op": "load_scene",
        "objects": cfg["objects"],
        "cam_intrinsics": cfg.get("cam_intrinsics"),
        "tabletop": cfg.get("tabletop"),
    })

    if render_only:
        snap = pra.snapshot_frame(model, data)
        rep = cyc.call({"op": "render", "frame": snap, "return_bytes": remote_render})
        chest_rgb, wl_rgb, wr_rgb = composite_three_views(rep)
        strip = Image.new("RGB", (480 * 3, 270))
        strip.paste(Image.fromarray(chest_rgb), (0, 0))
        strip.paste(Image.fromarray(wl_rgb), (480, 0))
        strip.paste(Image.fromarray(wr_rgb), (960, 0))
        strip.save(out_dir / f"v2_chunk0_{task['name']}_s{seed_idx}.png")
        return {"ok": True}

    substeps = int(round((1.0 / 30.0) / model.opt.timestep))
    prev_q = {"left": np.asarray([data.qpos[a] for a in l_qadrs[:6]]),
              "right": np.asarray([data.qpos[a] for a in r_qadrs[:6]])}

    min_dist_cm = 999.0
    max_lift_cm = 0.0
    max_move_cm = 0.0
    end_lift_cm = 0.0
    ik_err_max_mm = 0.0
    active_ik_errs_mm: list[float] = []
    inactive_ik_errs_mm: list[float] = []
    sustained_lifted_chunks = 0
    active_path_cm = 0.0
    inactive_path_cm = 0.0
    closed_freeze_chunks = 0
    max_table_pen_mm = 0.0
    max_self_pen_mm = 0.0
    finger_contact_steps = 0
    both_pad_grasp = False
    had_grasp_lift = False
    prev_tcp = {
        "left": tcp_from_openyam_joints("left", np.asarray([data.qpos[a] for a in l_qadrs[:6]], dtype=np.float64))[:3, 3].copy(),
        "right": tcp_from_openyam_joints("right", np.asarray([data.qpos[a] for a in r_qadrs[:6]], dtype=np.float64))[:3, 3].copy(),
    }

    def record_step_metrics() -> None:
        nonlocal min_dist_cm, max_lift_cm, max_move_cm, active_path_cm, inactive_path_cm
        nonlocal max_table_pen_mm, max_self_pen_mm, finger_contact_steps, both_pad_grasp, had_grasp_lift
        cur_p = data.xpos[obj_id]
        dz = float(cur_p[2] - p0[2]) * 100.0
        dxy = float(np.linalg.norm(cur_p[:2] - p0[:2])) * 100.0
        pad_mid = 0.5 * (data.geom_xpos[pad_l] + data.geom_xpos[pad_r])
        dist = float(np.linalg.norm(pad_mid - cur_p)) * 100.0
        min_dist_cm = min(min_dist_cm, dist)
        max_lift_cm = max(max_lift_cm, dz)
        max_move_cm = max(max_move_cm, dxy)

        hit_l = hit_r = False
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            pen_mm = max(0.0, -float(c.dist) * 1000.0)
            if (g1 == table_gid and g2 in robot_gids) or (g2 == table_gid and g1 in robot_gids):
                if pen_mm > max_table_pen_mm:
                    max_table_pen_mm = pen_mm
            elif (g1 in l_robot_gids and g2 in r_robot_gids) or (g2 in l_robot_gids and g1 in r_robot_gids):
                if pen_mm > max_self_pen_mm:
                    max_self_pen_mm = pen_mm
            if (g1 in pad_l_set and g2 in target_gids) or (g2 in pad_l_set and g1 in target_gids):
                hit_l = True
            if (g1 in pad_r_set and g2 in target_gids) or (g2 in pad_r_set and g1 in target_gids):
                hit_r = True
        if hit_l or hit_r:
            finger_contact_steps += 1
        if hit_l and hit_r:
            both_pad_grasp = True
        if (hit_l or hit_r) and dz >= 3.0:
            had_grasp_lift = True

        q_now_l = np.asarray([data.qpos[a] for a in l_qadrs[:6]], dtype=np.float64)
        q_now_r = np.asarray([data.qpos[a] for a in r_qadrs[:6]], dtype=np.float64)
        tcp_l = tcp_from_openyam_joints("left", q_now_l)[:3, 3]
        tcp_r = tcp_from_openyam_joints("right", q_now_r)[:3, 3]
        dl_cm = float(np.linalg.norm(tcp_l - prev_tcp["left"])) * 100.0
        dr_cm = float(np.linalg.norm(tcp_r - prev_tcp["right"])) * 100.0
        prev_tcp["left"] = tcp_l.copy()
        prev_tcp["right"] = tcp_r.copy()
        if task["active_arm"] == "left":
            active_path_cm += dl_cm
            inactive_path_cm += dr_cm
        else:
            active_path_cm += dr_cm
            inactive_path_cm += dl_cm
    infer_times, render_times = [], []
    video_frames = []
    traj_frames: list[dict] = []
    traj_step = 0
    traj_stride = max(1, int(traj_stride))
    last_g_cmd = (float(g0 / 0.044), float(g0 / 0.044))
    t_ep0 = time.monotonic()

    def maybe_record_traj(ch_idx: int, phase: str, force: bool = False) -> None:
        if not save_traj:
            return
        if not force and (traj_step % traj_stride != 0):
            return
        traj_frames.append({
            "frame": pra.snapshot_frame(model, data),
            "t_sec": round(traj_step / 30.0, 4),
            "chunk": int(ch_idx),
            "phase": phase,
            "cur_lift_cm": round(float(data.xpos[obj_id][2] - p0[2]) * 100.0, 2),
            "max_lift_cm": round(float(max_lift_cm), 2),
            "max_move_cm": round(float(max_move_cm), 2),
            "min_dist_cm": round(float(min_dist_cm), 2),
            "ik_err_max_mm": round(float(ik_err_max_mm), 2),
            "g_l": round(float(last_g_cmd[0]), 3),
            "g_r": round(float(last_g_cmd[1]), 3),
        })

    win_images = win_state = hist_frames = cached_cur_rgb = cached_b64 = None
    delay_substeps = int(round((float(cfg.get("cmd_delay_ms", 0.0)) * 1e-3) / model.opt.timestep)) if real_calib is not None else 0
    cmd_fifo_l = [np.asarray([data.qpos[a] for a in l_qadrs[:6]], dtype=np.float64)] * delay_substeps
    cmd_fifo_r = [np.asarray([data.qpos[a] for a in r_qadrs[:6]], dtype=np.float64)] * delay_substeps
    grip_vmax = cfg.get("gripper_max_speed_m_s") if real_calib is not None else None
    g_ctrl_l = float(data.ctrl[l_aids[6]])
    g_ctrl_r = float(data.ctrl[r_aids[6]])

    def encode_cams(c_rgb: np.ndarray, l_rgb: np.ndarray, r_rgb: np.ndarray) -> dict[str, str]:
        return {
            "head_camera": encode_b64_jpeg(c_rgb),
            "left_wrist_camera": encode_b64_jpeg(l_rgb),
            "right_wrist_camera": encode_b64_jpeg(r_rgb),
        }

    record_step_metrics()
    maybe_record_traj(0, "INIT", force=True)
    ch = 0
    praxis_hist: list[dict] = []
    for ch in range(max_chunks):
        win_pos = (ch % ar_window_chunks) if ar_window_chunks > 0 else 0
        if ar_window_chunks > 0 and win_pos > 0:
            chest_rgb, wl_rgb, wr_rgb = cached_cur_rgb
            b64_cur = cached_b64
        else:
            snap = pra.snapshot_frame(model, data)
            tr0 = time.monotonic()
            rep = cyc.call({"op": "render", "frame": snap, "return_bytes": remote_render})
            chest_rgb, wl_rgb, wr_rgb = composite_three_views(rep)
            render_times.append(time.monotonic() - tr0)
            b64_cur = encode_cams(chest_rgb, wl_rgb, wr_rgb)

        if save_chunk0 and ch == 0:
            strip = Image.new("RGB", (480 * 3, 270))
            strip.paste(Image.fromarray(chest_rgb), (0, 0))
            strip.paste(Image.fromarray(wl_rgb), (480, 0))
            strip.paste(Image.fromarray(wr_rgb), (960, 0))
            strip.save(out_dir / f"v2_chunk0_{task['name']}_s{seed_idx}.png")

        ql_cur = np.asarray([data.qpos[a] for a in l_qadrs[:6]], dtype=np.float64)
        qr_cur = np.asarray([data.qpos[a] for a in r_qadrs[:6]], dtype=np.float64)
        gl_cur = float(np.clip(data.qpos[l_qadrs[6]] / 0.044, 0.0, 1.0))
        gr_cur = float(np.clip(data.qpos[r_qadrs[6]] / 0.044, 0.0, 1.0))
        cur_state = {
            "left": {"joints": ql_cur.tolist(), "gripper": gl_cur},
            "right": {"joints": qr_cur.tolist(), "gripper": gr_cur},
        }

        if ar_window_chunks > 0 and win_pos == 0:
            win_images = b64_cur
            win_state = cur_state
            hist_frames = {"head_camera": [], "left_wrist_camera": [], "right_wrist_camera": []}
            cached_cur_rgb = cached_b64 = None

        req_body = {
            "instruction": task["instruction"],
            "seed": 420000 + seed_idx * 100 + ch,
            "state": cur_state,
            "images": b64_cur,
        }
        if triview_windows > 0:
            req_body["windows"] = int(triview_windows)
        if not omit_steps and triview_windows == 0:
            req_body["steps"] = int(denoise_steps)
        if ar_window_chunks > 0 and win_pos > 0:
            req_body["ar"] = {
                "window_images": win_images,
                "window_state": win_state,
                "history_frames": hist_frames,
            }
        if praxis_ar:
            if ch == 0:
                req_body["reset"] = True
            elif len(praxis_hist) == 20:
                req_body["history"] = {"frames": praxis_hist}
        import http.client
        import urllib.error

        ti0 = time.monotonic()
        req_bytes = json.dumps(req_body).encode("utf-8")
        act_out = None
        for _att in range(4):
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{policy_port}/act",
                    data=req_bytes,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=180) as resp:
                    act_out = json.loads(resp.read())
                break
            except (http.client.RemoteDisconnected, urllib.error.URLError, TimeoutError, ConnectionResetError):
                if _att == 3:
                    raise
                time.sleep(2 * (2 ** _att))
        infer_times.append(time.monotonic() - ti0)
        if ar_window_chunks > 0:
            assert act_out.get("ar_chunk") == win_pos + 1
        if praxis_ar and ch > 0:
            assert act_out.get("depth") == 1 and act_out.get("cold_start") is False, f"Expected AR depth=1 cold_start=False, got {act_out}"

        n_act = min(exec_steps, len(act_out["left"]["pos"]))
        l_pos = np.asarray(act_out["left"]["pos"], dtype=np.float64)[:n_act]
        l_quat = np.asarray(act_out["left"]["quat_wxyz"], dtype=np.float64)[:n_act]
        l_grip = np.asarray(act_out["left"]["gripper"], dtype=np.float64)[:n_act]
        r_pos = np.asarray(act_out["right"]["pos"], dtype=np.float64)[:n_act]
        r_quat = np.asarray(act_out["right"]["quat_wxyz"], dtype=np.float64)[:n_act]
        r_grip = np.asarray(act_out["right"]["gripper"], dtype=np.float64)[:n_act]
        abs16 = np.concatenate([l_pos, l_quat, l_grip[:, None], r_pos, r_quat, r_grip[:, None]], axis=1)

        def append_vis_frame(c_img: np.ndarray, l_img: np.ndarray, r_img: np.ndarray, t_sec: float, gl_v: float, gr_v: float) -> None:
            grid = Image.new("RGB", (960, 540), (16, 16, 16))
            grid.paste(Image.fromarray(c_img), (0, 0))
            w_act = l_img if task["active_arm"] == "left" else r_img
            w_oth = r_img if task["active_arm"] == "left" else l_img
            grid.paste(Image.fromarray(w_act), (0, 270))
            grid.paste(Image.fromarray(w_oth), (480, 270))
            dg = ImageDraw.Draw(grid)
            dg.rectangle([480, 0, 960, 270], fill=(22, 24, 30))
            info_lines = [
                f"CKPT: {ckpt_tag}",
                f"TASK: {task['name']} (seed {seed_idx})",
                f"INSTR: {task['instruction'][:46]}",
                f"CHUNK: {ch:02d}/{max_chunks}  t={t_sec:.1f}s",
                f"max_lift: {max_lift_cm:5.1f} cm  (end: {end_lift_cm:5.1f} cm)",
                f"max_move: {max_move_cm:5.1f} cm",
                f"min_dist: {min_dist_cm:5.1f} cm",
                f"ik_max_err: {ik_err_max_mm:4.2f} mm",
                f"g_cmd(L,R): ({gl_v:.2f}, {gr_v:.2f})",
            ]
            for li, line in enumerate(info_lines):
                dg.text((500, 20 + li * 25), line, fill=(210, 245, 220))
            dg.rectangle([0, 0, 240, 18], fill=(0, 0, 0)); dg.text((4, 2), "SIM V2 cam_chest (Pure 3D)", fill=(120, 255, 180))
            dg.rectangle([0, 270, 240, 288], fill=(0, 0, 0)); dg.text((4, 272), f"SIM V2 active_wrist ({task['active_arm']})", fill=(120, 255, 180))
            dg.rectangle([480, 270, 720, 288], fill=(0, 0, 0)); dg.text((484, 272), "SIM V2 other_wrist", fill=(180, 220, 255))
            video_frames.append(np.asarray(grid, dtype=np.uint8))

        if save_video:
            append_vis_frame(chest_rgb, wl_rgb, wr_rgb, ch * len(abs16) / 30.0, float(abs16[0, 7]), float(abs16[0, 15]))

        if praxis_ar:
            praxis_hist = [b64_cur]

        dq_max = 2.0 / 30.0
        for step_idx, row in enumerate(abs16, start=1):
            q_tgt = {}
            for arm, b in (("left", 0), ("right", 8)):
                Tt = np.eye(4)
                Tt[:3, :3] = Rot.from_quat(row[b + 3 : b + 7][[1, 2, 3, 0]]).as_matrix()
                Tt[:3, 3] = row[b : b + 3]
                q_sol, perr, _ = ik_from_tcp_robot(arm, Tt, prev_q[arm])
                err_mm = float(perr * 1000.0)
                ik_err_max_mm = max(ik_err_max_mm, err_mm)
                if arm == task["active_arm"]:
                    active_ik_errs_mm.append(err_mm)
                else:
                    inactive_ik_errs_mm.append(err_mm)
                if perr > 0.15:
                    q_sol = prev_q[arm].copy()
                else:
                    q_sol = prev_q[arm] + np.clip(q_sol - prev_q[arm], -dq_max, dq_max)
                    prev_q[arm] = q_sol
                q_tgt[arm] = q_sol
            g_tgt_l = policy_gripper_cmd(row[7], gripper_threshold)
            g_tgt_r = policy_gripper_cmd(row[15], gripper_threshold)
            for _ in range(substeps):
                if delay_substeps > 0:
                    cmd_fifo_l.append(q_tgt["left"].copy())
                    cmd_fifo_r.append(q_tgt["right"].copy())
                    ql_cmd = cmd_fifo_l.pop(0)
                    qr_cmd = cmd_fifo_r.pop(0)
                else:
                    ql_cmd, qr_cmd = q_tgt["left"], q_tgt["right"]
                for k in range(6):
                    data.ctrl[l_aids[k]] = ql_cmd[k]
                    data.ctrl[r_aids[k]] = qr_cmd[k]
                if grip_vmax:
                    dg_l = float(grip_vmax["left"]) * model.opt.timestep
                    dg_r = float(grip_vmax["right"]) * model.opt.timestep
                    g_ctrl_l += float(np.clip(g_tgt_l - g_ctrl_l, -dg_l, dg_l))
                    g_ctrl_r += float(np.clip(g_tgt_r - g_ctrl_r, -dg_r, dg_r))
                    data.ctrl[l_aids[6]] = g_ctrl_l
                    data.ctrl[r_aids[6]] = g_ctrl_r
                else:
                    data.ctrl[l_aids[6]] = g_tgt_l
                    data.ctrl[r_aids[6]] = g_tgt_r
                mujoco.mj_step(model, data)

            if ar_window_chunks > 0 and win_pos < ar_window_chunks - 1 and step_idx % 4 == 0:
                hsnap = pra.snapshot_frame(model, data)
                tr0 = time.monotonic()
                hrep = cyc.call({"op": "render", "frame": hsnap, "return_bytes": remote_render})
                hc_rgb, hl_rgb, hr_rgb = composite_three_views(hrep)
                render_times.append(time.monotonic() - tr0)
                hb64 = encode_cams(hc_rgb, hl_rgb, hr_rgb)
                for cam_k in ("head_camera", "left_wrist_camera", "right_wrist_camera"):
                    hist_frames[cam_k].append(hb64[cam_k])
                if step_idx == 32:
                    cached_cur_rgb = (hc_rgb, hl_rgb, hr_rgb)
                    cached_b64 = hb64

            if praxis_ar and step_idx % 2 == 0 and step_idx < 40:
                psnap = pra.snapshot_frame(model, data)
                tr0 = time.monotonic()
                prep = cyc.call({"op": "render", "frame": psnap, "return_bytes": remote_render})
                pc_rgb, pl_rgb, pr_rgb = composite_three_views(prep)
                render_times.append(time.monotonic() - tr0)
                praxis_hist.append(encode_cams(pc_rgb, pl_rgb, pr_rgb))

            record_step_metrics()
            last_g_cmd = (float(row[7]), float(row[15]))
            traj_step += 1
            maybe_record_traj(ch, "EXEC")

            if save_video and exec_steps >= 60 and step_idx < len(abs16) and step_idx % 30 == 0:
                vsnap = pra.snapshot_frame(model, data)
                tr0 = time.monotonic()
                vrep = cyc.call({"op": "render", "frame": vsnap, "return_bytes": remote_render})
                vc_rgb, vl_rgb, vr_rgb = composite_three_views(vrep)
                render_times.append(time.monotonic() - tr0)
                append_vis_frame(vc_rgb, vl_rgb, vr_rgb, (ch * len(abs16) + step_idx) / 30.0, float(row[7]), float(row[15]))

        # Simulate inference idle hold if infer_pause_s > 0
        if infer_pause_s > 0.0:
            n_pause_steps = int(round(infer_pause_s * 30.0))
            for _ in range(n_pause_steps):
                for _ in range(substeps):
                    mujoco.mj_step(model, data)
                record_step_metrics()
                traj_step += 1
                maybe_record_traj(ch, "PAUSE")

        # Track closed-gripper freeze chunks on active arm
        act_qadrs = l_qadrs if task["active_arm"] == "left" else r_qadrs
        q_act_end = np.asarray([data.qpos[a] for a in act_qadrs[:6]], dtype=np.float64)
        g_act_end = float(data.qpos[act_qadrs[6]])
        ch_q_deg = float(np.degrees(np.linalg.norm(q_act_end - (ql_cur if task["active_arm"] == "left" else qr_cur))))
        if g_act_end < 0.004 and ch_q_deg < 5.0:
            closed_freeze_chunks += 1

        end_lift_cm = float(data.xpos[obj_id][2] - p0[2]) * 100.0
        sustained_lifted_chunks = (sustained_lifted_chunks + 1) if end_lift_cm >= 4.5 else 0
        min_hold = 2 if exec_steps >= 100 else 3
        min_ch = 2 if exec_steps >= 100 else 6
        if sustained_lifted_chunks >= min_hold and ch >= min_ch:
            break

    if save_video and video_frames:
        fdir = out_dir / f"frames_{task['name']}_s{seed_idx}"
        fdir.mkdir(parents=True, exist_ok=True)
        for fi, fr_arr in enumerate(video_frames):
            Image.fromarray(fr_arr).save(fdir / f"f_{fi:04d}.png")
        mp4_p = out_dir / f"{ckpt_tag}_{task['name']}_s{seed_idx}.mp4"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-v", "error", "-framerate", "2.5", "-i", str(fdir / "f_%04d.png"),
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4_p)],
            check=True,
        )
        for p_f in fdir.glob("*.png"):
            p_f.unlink()
        fdir.rmdir()

    # 1.0 s terminal settling hold (verifies object remains grasped/resting without slip)
    for _ in range(30):
        for _ in range(substeps):
            mujoco.mj_step(model, data)
        record_step_metrics()
        traj_step += 1
        maybe_record_traj(ch, "SETTLE")
    settled_lift_cm = float(data.xpos[obj_id][2] - p0[2]) * 100.0

    active_ik_err_max_mm = max(active_ik_errs_mm) if active_ik_errs_mm else 0.0
    inactive_ik_err_max_mm = max(inactive_ik_errs_mm) if inactive_ik_errs_mm else 0.0
    active_ik_err_p95_mm = float(np.percentile(active_ik_errs_mm, 95)) if active_ik_errs_mm else 0.0
    active_ik_steps_over_50mm = int(sum(x > 50.0 for x in active_ik_errs_mm))

    lifted = bool(max_lift_cm >= 5.0 and (end_lift_cm >= 3.5 or sustained_lifted_chunks >= 1))
    touched = bool(max_move_cm >= 2.0 or max_lift_cm >= 2.0)
    ik_valid = bool(active_ik_err_max_mm <= 50.0)
    ik_valid_both = bool(ik_err_max_mm <= 50.0)
    phys_valid = bool(max_table_pen_mm <= 8.0 and max_self_pen_mm <= 8.0 and ik_valid)
    valid_success = bool(settled_lift_cm >= 4.5 and phys_valid)
    if valid_success:
        task_progress = 1.0
    elif had_grasp_lift or both_pad_grasp or max_lift_cm >= 3.5:
        task_progress = 0.75
    elif finger_contact_steps >= 3 or max_move_cm >= 2.0:
        task_progress = 0.50
    elif min_dist_cm <= 8.0:
        task_progress = 0.25
    else:
        task_progress = 0.0

    reach_term = 0.25 * float(np.clip((25.0 - min_dist_cm) / 17.0, 0.0, 1.0))
    contact_term = (
        0.10 * float(np.clip(finger_contact_steps / 5.0, 0.0, 1.0))
        + 0.10 * (1.0 if both_pad_grasp else float(np.clip(max_move_cm / 3.0, 0.0, 1.0)))
    )
    lift_term = (
        0.20 * float(np.clip(max_lift_cm / 6.0, 0.0, 1.0))
        + 0.35 * float(np.clip(settled_lift_cm / 6.0, 0.0, 1.0))
    )
    pen_worst = max(max_table_pen_mm, max_self_pen_mm)
    pen_mult = math.exp(-max(0.0, pen_worst - 5.0) / 5.0)
    ik_mult = 1.0 if active_ik_err_max_mm <= 30.0 else max(0.2, 1.0 - 0.8 * (active_ik_err_max_mm - 30.0) / 120.0)
    continuous_score = round(float((reach_term + contact_term + lift_term) * pen_mult * ik_mult), 4)

    rec = {
        "ckpt": ckpt_tag,
        "task": task["name"],
        "seed": seed_idx,
        "lifted": lifted,
        "valid_success": valid_success,
        "task_progress": task_progress,
        "continuous_score": continuous_score,
        "touched": touched,
        "max_lift_cm": round(max_lift_cm, 2),
        "end_lift_cm": round(end_lift_cm, 2),
        "settled_lift_cm": round(settled_lift_cm, 2),
        "max_move_cm": round(max_move_cm, 2),
        "min_dist_cm": round(min_dist_cm, 2),
        "ik_err_max_mm": round(ik_err_max_mm, 2),
        "active_ik_err_max_mm": round(active_ik_err_max_mm, 2),
        "inactive_ik_err_max_mm": round(inactive_ik_err_max_mm, 2),
        "active_ik_err_p95_mm": round(active_ik_err_p95_mm, 2),
        "active_ik_steps_over_50mm": active_ik_steps_over_50mm,
        "phys_valid": phys_valid,
        "ik_valid": ik_valid,
        "ik_valid_both": ik_valid_both,
        "max_table_pen_mm": round(max_table_pen_mm, 2),
        "max_self_pen_mm": round(max_self_pen_mm, 2),
        "finger_contact_steps": int(finger_contact_steps),
        "both_pad_grasp": bool(both_pad_grasp),
        "chunks_run": ch + 1,
        "infer_s_mean": round(float(np.mean(infer_times)), 3),
        "render_s_mean": round(float(np.mean(render_times)), 3),
        "wall_s": round(time.monotonic() - t_ep0, 2),
        "infer_pause_s": round(float(infer_pause_s), 3),
        "gripper_threshold": round(float(gripper_threshold), 3),
        "exec_steps": int(exec_steps),
        "denoise_steps": (int(denoise_steps) if (not omit_steps and triview_windows == 0) else None),
        "render_fingers": (os.environ.get("OPENYAM_FINGERS", "").strip() if os.environ.get("OPENYAM_FINGERS", "").strip().lower() not in ("", "none", "off", "original") else "original"),
        "can_friction": float(os.environ.get("OPENYAM_CAN_FRICTION", "0.5")),
        "finger_col": (_finger_col_file().stem.replace("finger_col_", "") if _finger_col_file() else "box"),
        "can_col": _can_col_mode() or "cylinder",
        "coke_model": _coke_model(),
        "head_cam": os.environ.get("OPENYAM_HEAD_CAM", "pitch46").strip().lower(),
        "backdrop": os.environ.get("OPENYAM_BACKDROP", "real").strip().lower(),
        "fruit": _fruit_mode(),
        "mouse": pra._mouse_model(),
        "gripper_body": os.environ.get("OPENYAM_GRIPPER_BODY", "yam").strip().lower(),
        "wrist_calib": (Path(_sim2real_path("OPENYAM_WRIST_CALIB")).name if _sim2real_path("OPENYAM_WRIST_CALIB") else "original"),
        "start_q": (Path(_sim2real_path("OPENYAM_START_Q")).name if _sim2real_path("OPENYAM_START_Q") else "commanded_home"),
        "ar_window_chunks": int(ar_window_chunks),
        "active_path_cm": round(float(active_path_cm), 2),
        "inactive_path_cm": round(float(inactive_path_cm), 2),
        "closed_freeze_chunks": int(closed_freeze_chunks),
        "placement_suite": placement_suite,
        "target_init_xy": [round(float(p0[0]), 4), round(float(p0[1]), 4)],
        "target_euler_z_deg": round(float(cfg["objects"][tname].get("euler_z_deg", 0.0)), 1),
    }

    if save_traj:
        if not traj_frames or traj_frames[-1]["t_sec"] < round(traj_step / 30.0, 4):
            maybe_record_traj(ch, "SETTLE", force=True)
        traj_path = out_dir / f"traj_{ckpt_tag}_{task['name']}_s{seed_idx}.pkl.gz"
        traj_payload = {
            "ckpt_tag": ckpt_tag,
            "task": task["name"],
            "instruction": task["instruction"],
            "active_arm": task["active_arm"],
            "seed": seed_idx,
            "max_chunks": max_chunks,
            "fps": 30.0 / float(traj_stride),
            "traj_stride": int(traj_stride),
            "scene": {
                "objects": cfg["objects"],
                "cam_intrinsics": cfg.get("cam_intrinsics"),
                "tabletop": cfg.get("tabletop"),
            },
            "summary": rec,
            "frames": traj_frames,
        }
        with gzip.open(traj_path, "wb", compresslevel=1) as tf:
            pickle.dump(traj_payload, tf, protocol=4)

    return rec


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-tag", required=True)
    p.add_argument("--policy-port", type=int, default=0)
    p.add_argument("--render-port", type=int, required=True)
    p.add_argument("--tasks", default="all")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--max-chunks", type=int, default=48)
    p.add_argument("--exec-steps", type=int, default=32)
    p.add_argument("--init-pose", choices=["anvil_home", "rest_home"], default="anvil_home")
    p.add_argument("--ar-window-chunks", type=int, default=0)
    p.add_argument("--gripper-threshold", type=float, default=-1.0)
    p.add_argument("--infer-pause-s", type=float, default=0.0)
    p.add_argument("--triview-windows", type=int, default=0)
    p.add_argument("--omit-steps", action="store_true")
    p.add_argument("--denoise-steps", type=int, default=10,
                   help="action denoising passes sent as \"steps\" (use the same number as the real-robot runs of this model)")
    p.add_argument("--praxis-ar", action="store_true")
    p.add_argument("--out-subdir", default="")
    p.add_argument("--cam-pos", default="-0.14,0.0,0.64")
    p.add_argument("--cam-pitch", type=float, default=46.0)
    p.add_argument("--cam-fovy", type=float, default=68.0)
    p.add_argument("--save-videos", action="store_true")
    p.add_argument("--save-all-videos", action="store_true")
    p.add_argument("--save-traj", action="store_true")
    p.add_argument("--traj-stride", type=int, default=2)
    p.add_argument("--remote-render", action="store_true")
    p.add_argument("--save-chunk0-png", action="store_true")
    p.add_argument("--render-only", action="store_true")
    p.add_argument("--placement-suite", choices=["narrow", "wide"], default="narrow")
    p.add_argument("--use-real-calib", nargs="?", const=str(ROOT / "real_env_calibration.json"), default="")
    args = p.parse_args()

    real_calib = json.loads(Path(args.use_real_calib).read_text()) if args.use_real_calib else None
    # OPENYAM_WRIST_CALIB=<json>: wrist-camera mounts refit to real table landmarks (offview/fingerfit/fit_wristcam.py,
    # 2026-12-01). Unset: real_env_calibration.json as is.
    if real_calib is not None and _sim2real_path("OPENYAM_WRIST_CALIB"):
        for _k, _v in json.loads(Path(_sim2real_path("OPENYAM_WRIST_CALIB")).read_text()).items():
            real_calib[_k] = {**real_calib.get(_k, {}), **_v}

    cam_pos = [float(x) for x in args.cam_pos.split(",")]
    if not args.render_only:
        verify_fk_ik_contract()

    for attempt in range(90):
        try:
            if not args.render_only:
                urllib.request.urlopen(f"http://127.0.0.1:{args.policy_port}/health", timeout=2).read()
            cyc = CyclesClient(args.render_port)
            break
        except Exception:
            time.sleep(2.0)
    else:
        raise TimeoutError("Timed out waiting for policy server / cycles daemon")

    out_dir = ROOT / "ckpt_eval" / (args.out_subdir or args.ckpt_tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    task_filter = None if args.tasks == "all" else set(args.tasks.split(","))
    seed_list = [int(x) for x in args.seeds.split(",") if x.strip()]
    tasks_to_run = [t for t in TASKS_V2 if task_filter is None or t["name"] in task_filter]

    res_path = out_dir / "results.jsonl"
    if not args.render_only:
        res_path.write_text("", encoding="utf-8")
    results = []
    for task in tasks_to_run:
        for s_idx in seed_list:
            rec = run_episode(
                ckpt_tag=args.ckpt_tag,
                policy_port=args.policy_port,
                cyc=cyc,
                task=task,
                seed_idx=s_idx,
                max_chunks=args.max_chunks,
                exec_steps=args.exec_steps,
                init_pose=args.init_pose,
                ar_window_chunks=args.ar_window_chunks,
                cam_pos=cam_pos,
                cam_pitch=args.cam_pitch,
                cam_fovy=args.cam_fovy,
                out_dir=out_dir,
                save_video=((args.save_videos and s_idx == 0) or args.save_all_videos),
                save_chunk0=(args.save_chunk0_png and s_idx == 0),
                render_only=args.render_only,
                gripper_threshold=args.gripper_threshold,
                triview_windows=args.triview_windows,
                omit_steps=args.omit_steps,
                infer_pause_s=args.infer_pause_s,
                real_calib=real_calib,
                save_traj=args.save_traj,
                traj_stride=args.traj_stride,
                remote_render=args.remote_render,
                placement_suite=args.placement_suite,
                praxis_ar=args.praxis_ar,
                denoise_steps=args.denoise_steps,
            )
            if args.render_only:
                continue
            results.append(rec)
            with res_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[{args.ckpt_tag}] {rec['task']:18s} s={s_idx} | valid={str(rec['valid_success']):5s} "
                f"score={rec['continuous_score']:.2f} prog={rec['task_progress']:.2f} lift={rec['settled_lift_cm']:5.1f}cm "
                f"pen={rec['max_table_pen_mm']:4.1f}mm min_d={rec['min_dist_cm']:5.1f}cm "
                f"ik={rec['active_ik_err_max_mm']:4.1f}/{rec['inactive_ik_err_max_mm']:4.1f}mm ({rec['wall_s']}s)",
                flush=True,
            )

    if not args.render_only:
        n_lift = sum(r["lifted"] for r in results)
        n_valid = sum(r["valid_success"] for r in results)
        mean_prog = float(np.mean([r["task_progress"] for r in results]))
        mean_score = float(np.mean([r["continuous_score"] for r in results]))
        print(f"SUMMARY [{args.ckpt_tag}]: valid={n_valid}/{len(results)} lifted={n_lift}/{len(results)} "
              f"mean_score={mean_score:.3f} mean_prog={mean_prog:.2f} mean_min_dist={np.mean([r['min_dist_cm'] for r in results]):.1f}cm", flush=True)


if __name__ == "__main__":
    main()
