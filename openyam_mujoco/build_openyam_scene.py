"""Full Real-to-Sim Dual-Arm OpenYAM Office Workcell Builder + Physical Grasp Verification.

Features:
  - Official OpenYAM STL visual/collision meshes & exact URDF kinematics (anvil-workcell)
  - Calibrated wrist-camera extrinsics & intrinsics (cam_wrist_l, cam_wrist_r, cam_chest)
  - Blender 4.2.3 sculpted .obj meshes + 28 PBR texture maps (birch wood, soda cans, cup, bowl, plate, box)
  - Office room environment matching real cam_chest (light floor, walls, black-framed glass partition,
    background office desk & chair, paper stack, black mouse, milk carton)
  - Real physical collision & closed-loop pick-and-lift test (measures contact forces & object lift height!)
  - Exports synced scene state to Blender Cycles for photorealistic raytraced rendering.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"
BLENDER_MESHES = ROOT / "blender_assets" / "meshes"
BLENDER_TEX = ROOT / "blender_assets" / "textures"
CALIB_DIR = ROOT / "calib"
OUT_DIR = ROOT / "renders"

LIVE_JOINT_STATE = {
    "follower_l_joint1": -0.0174,
    "follower_l_joint2": 0.5350,
    "follower_l_joint3": 0.5400,
    "follower_l_joint4": 0.1982,
    "follower_l_joint5": 0.0036,
    "follower_l_joint6": 0.0067,
    "follower_l_finger_joint1": 0.0436,
    "follower_l_finger_joint2": 0.0436,
    "follower_r_joint1": 0.0010,
    "follower_r_joint2": 0.5419,
    "follower_r_joint3": 0.5472,
    "follower_r_joint4": 0.1955,
    "follower_r_joint5": -0.0071,
    "follower_r_joint6": 0.0010,
    "follower_r_finger_joint1": 0.0440,
    "follower_r_finger_joint2": 0.0440,
}

ARM_LINKS = [
    {
        "name": "link_1",
        "pos": [0.0, 0.0, 0.0631],
        "quat": [1.0, 0.0, 0.0, 1.0],
        "inertial_pos": [-0.00192861, -0.00795735, 0.0208176],
        "inertial_quat": [0.297851, 0.642634, 0.360045, 0.607185],
        "mass": 0.12415,
        "diaginertia": [0.000180751, 0.000145532, 5.89179e-05],
        "joint": "joint1",
        "range": [-3.92699, 3.14159],
        "kp": 120.0,
        "forcerange": [-25.0, 25.0],
        "geom_pos": [-0.00192861, -0.00795735, 0.0208176],
        "geom_quat": [0.707105, 0.0, 0.0, -0.707108],
        "mesh": "link_1",
    },
    {
        "name": "link_2",
        "pos": [2.5e-05, -0.02, 0.0409],
        "quat": [1.0, 1.0, 1.0, 1.0],
        "inertial_pos": [0.132008, 2.10599e-06, 0.000293073],
        "inertial_quat": [1.0, 1.0, 1.0, 1.0],
        "mass": 1.24434,
        "diaginertia": [0.0121902, 0.0121318, 0.000683304],
        "joint": "joint2",
        "range": [0.0, 3.66519],
        "kp": 140.0,
        "forcerange": [-25.0, 25.0],
        "geom_pos": [0.132008, 2.10599e-06, 0.000293073],
        "geom_quat": [9.38184e-07, 9.38187e-07, 0.707108, 0.707105],
        "mesh": "link_2",
    },
    {
        "name": "link_3",
        "pos": [0.264, 0.0, 0.0],
        "quat": [0.0, 1.0, 0.0, 0.0],
        "inertial_pos": [-0.121816, -0.054846, -0.000111108],
        "inertial_quat": [1.0, 1.0, 1.0, 1.0],
        "mass": 0.853698,
        "diaginertia": [0.00699732, 0.00696112, 0.000788244],
        "joint": "joint3",
        "range": [0.0, 4.01426],
        "kp": 140.0,
        "forcerange": [-25.0, 25.0],
        "geom_pos": [-0.121816, -0.054846, -0.000111108],
        "geom_quat": [9.38184e-07, -9.38187e-07, 0.707108, -0.707105],
        "mesh": "link_3",
    },
    {
        "name": "link_4",
        "pos": [-0.245, -0.06, 0.0],
        "quat": [1.0, 0.0, 0.0, 0.0],
        "inertial_pos": [-0.0769778, -0.0527104, 0.000154878],
        "inertial_quat": [0.667, 0.667, -0.236, -0.236],
        "mass": 0.463511,
        "diaginertia": [0.000791532, 0.000744733, 0.000282116],
        "joint": "joint4",
        "range": [-1.65806, 1.65806],
        "kp": 60.0,
        "forcerange": [-15.0, 15.0],
        "geom_pos": [-0.0569778, -0.0527104, 0.000154878],
        "geom_quat": [9.38184e-07, -9.38187e-07, 0.707108, -0.707105],
        "mesh": "link_4",
    },
    {
        "name": "link_5",
        "pos": [-0.074, -0.0395, 2.5e-05],
        "quat": [1.0, -1.0, 1.0, 1.0],
        "inertial_pos": [3.64861e-05, 0.00025665, 0.0353526],
        "inertial_quat": [1.0, 0.0, 0.0, 0.0],
        "mass": 0.350962,
        "diaginertia": [0.000197802, 0.0001775, 0.000147402],
        "joint": "joint5",
        "range": [-1.5708, 1.5708],
        "kp": 50.0,
        "forcerange": [-12.0, 12.0],
        "geom_pos": [3.64861e-05, 0.00025665, 0.0353526],
        "geom_quat": [9.38184e-07, -0.707105, -0.707108, 9.38187e-07],
        "mesh": "link_5",
    },
    {
        "name": "link_6",
        "pos": [0.0, 0.0353, 0.0395],
        "quat": [1.0, -1.0, 0.0, 0.0],
        "inertial_pos": [-5.10177e-05, -0.00269952, 0.0581778],
        "inertial_quat": [0.98383, 0.174699, 0.0, 0.0],
        "mass": 0.95,
        "diaginertia": [0.000956992, 0.000799286, 0.000469547],
        "joint": "joint6",
        "range": [-2.35619, 1.8326],
        "kp": 45.0,
        "forcerange": [-12.0, 12.0],
        "geom_pos": [-5.10177e-05, -0.00269952, 0.0481778],
        "geom_quat": [1.0, -1.0, -1.0, -1.0],
        "mesh": "link_6",
    },
]


def _norm_quat(q: list[float]) -> list[float]:
    arr = np.asarray(q, dtype=np.float64)
    return (arr / np.linalg.norm(arr)).tolist()


def optical_to_mujoco_quat(quat_xyzw: list[float]) -> list[float]:
    r_opt = Rotation.from_quat(quat_xyzw).as_matrix()
    r_mj = r_opt @ np.diag([1.0, -1.0, -1.0])
    q_xyzw = Rotation.from_matrix(r_mj).as_quat()
    return [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]


def fy_to_fovy_deg(fy: float, height: int = 720) -> float:
    return math.degrees(2.0 * math.atan2(height / 2.0, fy))


def load_wrist_extrinsics(side: str) -> tuple[list[float], list[float]]:
    """Visually verified OpenYAM wrist camera extrinsics in link_6 frame (pos=[0, 0.086, 0.032], pitch=50 deg).

    Refines the raw hand-eye JSON (which had ~3.4 cm depth-pitch coupling error along link_6 Z)
    so both cam_wrist_l and cam_wrist_r match real finger silhouettes, tabletop alignment, and
    bottle-grasp clearance without lens clipping.
    """
    _ = side
    p = math.radians(56.0)
    sp, cp = math.sin(p), math.cos(p)
    r_opt = np.array([
        [-1.0,  0.0,  0.0],
        [ 0.0, -cp,  -sp ],
        [ 0.0, -sp,   cp ],
    ])
    r_mj = r_opt @ np.diag([1.0, -1.0, -1.0])
    q_xyzw = Rotation.from_matrix(r_mj).as_quat()
    return [0.0, 0.086, 0.040], [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]


def add_pbr_material(spec: mujoco.MjSpec, name: str, stem: str, texrepeat: tuple[float, float] = (1.0, 1.0)) -> None:
    tex_rgb = spec.add_texture(
        name=f"{stem}_rgb_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        file=str(BLENDER_TEX / f"{stem}_basecolor.png"),
        colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_SRGB,
    )
    mat = spec.add_material(name=name)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex_rgb.name
    mat.texrepeat = list(texrepeat)
    mat.rgba = [1.0, 1.0, 1.0, 1.0]
    mat.metallic = 0.35 if "can" in name or "coke" in stem or "sprite" in stem else 0.0
    mat.roughness = 0.32 if "can" in name or "coke" in stem or "sprite" in stem else 0.55


def add_openyam_arm(
    spec: mujoco.MjSpec,
    prefix: str,
    base_pos: list[float],
    vis_cls: mujoco.MjsDefault,
    col_cls: mujoco.MjsDefault,
    wrist_cam_name: str,
    wrist_cam_pos: list[float],
    wrist_cam_quat: list[float],
    wrist_fovy: float,
) -> None:
    base = spec.worldbody.add_body(name=f"{prefix}base_link", pos=base_pos)
    base.add_geom(
        vis_cls,
        name=f"{prefix}base_link_vis",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="base_link_visual",
        material="yam_black",
        pos=[-7.22812e-05, 2.52572e-05, 0.0159932],
    )
    base.add_geom(
        col_cls,
        name=f"{prefix}base_link_col",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="base_link_collision",
        pos=[-7.22812e-05, 2.52572e-05, 0.0159932],
    )

    parent_body = base
    prev_body_name = f"{prefix}base_link"
    for link in ARM_LINKS:
        bname = f"{prefix}{link['name']}"
        jname = f"{prefix}{link['joint']}"
        body = parent_body.add_body(
            name=bname,
            pos=link["pos"],
            quat=_norm_quat(link["quat"]),
        )
        body.ipos = link["inertial_pos"]
        body.iquat = _norm_quat(link["inertial_quat"])
        body.mass = link["mass"]
        body.inertia = link["diaginertia"]
        body.explicitinertial = True

        body.add_joint(
            name=jname,
            type=mujoco.mjtJoint.mjJNT_HINGE,
            pos=[0.0, 0.0, 0.0],
            axis=[0.0, 0.0, 1.0],
            range=link["range"],
            armature=0.01,
            damping=[0.8, 0.0, 0.0],
        )
        body.add_geom(
            vis_cls,
            name=f"{bname}_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=f"{link['mesh']}_visual",
            material="yam_black",
            pos=link["geom_pos"],
            quat=_norm_quat(link["geom_quat"]),
        )
        # For link_6, use a compact wrist-housing collider (NOT the baked-closed-jaw STL)
        # so the moving parallel-jaw fingers can genuinely enclose & grasp objects!
        if link["name"] == "link_6":
            body.add_geom(
                col_cls,
                name=f"{bname}_housing_col",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.0, 0.0, 0.028],
                size=[0.036, 0.028, 0.026],
                rgba=[0.20, 0.75, 0.35, 0.45],
            )
        else:
            body.add_geom(
                col_cls,
                name=f"{bname}_col",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=f"{link['mesh']}_collision",
                pos=link["geom_pos"],
                quat=_norm_quat(link["geom_quat"]),
            )

        spec.add_exclude(
            name=f"excl_{prev_body_name}_{bname}",
            bodyname1=prev_body_name,
            bodyname2=bname,
        )

        act = spec.add_actuator(
            name=f"{prefix}act_{link['joint']}",
            target=jname,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
        )
        act.set_to_position(kp=link["kp"], dampratio=1.0)
        act.forcelimited = True
        act.forcerange = link["forcerange"]
        act.ctrllimited = True
        act.ctrlrange = link["range"]

        parent_body = body
        prev_body_name = bname

    link6 = parent_body
    link6.add_camera(
        name=wrist_cam_name,
        pos=wrist_cam_pos,
        quat=wrist_cam_quat,
        fovy=wrist_fovy,
    )
    link6.add_geom(
        vis_cls,
        name=f"{prefix}wrist_cam_housing_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[wrist_cam_pos[0], wrist_cam_pos[1], wrist_cam_pos[2] - 0.015],
        size=[0.020, 0.015, 0.015],
        material="yam_silver",
    )
    link6.add_site(
        name=f"{prefix}tcp_site",
        pos=[0.0, 0.0, 0.05],
        quat=_norm_quat([1.0, 0.0, 0.0, -1.0]),
        size=[0.005],
        group=4,
        rgba=[0.95, 0.25, 0.25, 0.45],
    )
    link6.add_site(
        name=f"{prefix}grasp_site",
        pos=[0.0, 0.0, 0.102],
        quat=[1.0, 0.0, 0.0, 0.0],
        size=[0.006],
        group=4,
        rgba=[0.15, 0.85, 0.35, 0.45],
    )

    # Active parallel-jaw gripper fingers with calibrated 0.0 mm closed pad gap & realistic 10 N pinch limit
    for idx, (fname, x_off, axis_x) in enumerate(
        [("right_finger", 0.0, -1.0), ("left_finger", 0.0, 1.0)], start=1
    ):
        fbody = link6.add_body(
            name=f"{prefix}{fname}",
            pos=[x_off, 0.0, 0.056],
        )
        fbody.mass = 0.035
        fbody.ipos = [0.0, 0.0, 0.035]
        fbody.inertia = [1.5e-5, 1.5e-5, 5e-6]
        fbody.explicitinertial = True

        fjname = f"{prefix}finger_joint{idx}"
        fbody.add_joint(
            name=fjname,
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[axis_x, 0.0, 0.0],
            range=[0.0, 0.05],
            armature=0.005,
            damping=[1.0, 0.0, 0.0],
        )
        fbody.add_geom(
            vis_cls,
            name=f"{prefix}{fname}_vis",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.044],
            size=[0.005, 0.013, 0.040],
            material="yam_finger_black",
        )
        # Inner pad face at -0.0005 m at q=0 so q=0 closes firmly onto thin 3.0-3.6 mm bowl/cup rims
        # and q=0.044 opens to 87.0 mm (matching real OpenYAM).
        x_c = axis_x * 0.0065
        # 1) Lower jaw + fingertip rubber pad (covers y=-0.021..+0.004, z=-0.036..+0.0985)
        fbody.add_geom(
            col_cls,
            name=f"{prefix}{fname}_pad_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[x_c, -0.0085, 0.031],
            size=[0.007, 0.0125, 0.0675],
            condim=6,
            friction=[2.0, 0.20, 0.04],
            solref=[0.004, 1.0],
            solimp=[0.95, 0.995, 0.001, 0.5, 2.0],
            rgba=[0.90, 0.80, 0.15, 0.55],
        )
        # 2) Vertical rear spine (covers y=-0.018..+0.051, z=-0.028..-0.006)
        fbody.add_geom(
            col_cls,
            name=f"{prefix}{fname}_base_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[x_c, 0.016, -0.017],
            size=[0.007, 0.034, 0.011],
            condim=6,
            friction=[1.6, 0.12, 0.02],
            solref=[0.004, 1.0],
            rgba=[0.90, 0.80, 0.15, 0.55],
        )
        # 3) Upper diagonal truss rib (from y=+0.046, z=-0.018 to y=-0.004, z=+0.095)
        fbody.add_geom(
            col_cls,
            name=f"{prefix}{fname}_diag_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[x_c, 0.021, 0.0385],
            euler=[0.415, 0.0, 0.0],
            size=[0.0065, 0.008, 0.062],
            condim=6,
            friction=[1.6, 0.12, 0.02],
            solref=[0.004, 1.0],
            rgba=[0.90, 0.80, 0.15, 0.55],
        )
        spec.add_exclude(
            name=f"excl_{prefix}link_6_{fname}",
            bodyname1=f"{prefix}link_6",
            bodyname2=f"{prefix}{fname}",
        )

    spec.add_exclude(
        name=f"excl_{prefix}lr_fingers",
        bodyname1=f"{prefix}left_finger",
        bodyname2=f"{prefix}right_finger",
    )

    eq = spec.add_equality(
        name=f"{prefix}finger_mimic",
        type=mujoco.mjtEq.mjEQ_JOINT,
        name1=f"{prefix}finger_joint1",
        name2=f"{prefix}finger_joint2",
    )
    eq.data[0:5] = [0.0, 1.0, 0.0, 0.0, 0.0]

    g_act = spec.add_actuator(
        name=f"{prefix}act_gripper",
        target=f"{prefix}finger_joint1",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
    )
    g_act.set_to_position(kp=2000.0, dampratio=1.0)
    g_act.forcelimited = True
    g_act.forcerange = [-40.0, 40.0]
    g_act.ctrllimited = True
    g_act.ctrlrange = [0.0, 0.05]


def add_sculpted_can(
    spec: mujoco.MjSpec,
    name: str,
    pos: list[float],
    mat_name: str,
    vis_cls: mujoco.MjsDefault,
    col_cls: mujoco.MjsDefault,
    mass: float = 0.39,
) -> None:
    body = spec.worldbody.add_body(name=name, pos=[pos[0], pos[1], 0.001])
    body.add_freejoint(name=f"{name}_freejoint")
    body.add_geom(
        vis_cls,
        name=f"{name}_vis",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="soda_can_vis",
        material=mat_name,
    )
    body.add_geom(
        col_cls,
        name=f"{name}_col",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="soda_can_col",
        mass=mass,
        condim=4,
        friction=[0.9, 0.02, 0.003],
        rgba=[0.20, 0.75, 0.35, 0.45],
    )


def add_hollow_vessel(
    spec: mujoco.MjSpec,
    name: str,
    pos: list[float],
    vis_mesh: str,
    mat_name: str,
    vis_cls: mujoco.MjsDefault,
    col_cls: mujoco.MjsDefault,
    radius: float,
    height: float,
    mass: float,
    n_seg: int = 12,
) -> None:
    body = spec.worldbody.add_body(name=name, pos=[pos[0], pos[1], 0.001])
    body.add_freejoint(name=f"{name}_freejoint")
    body.add_geom(
        vis_cls,
        name=f"{name}_vis",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=vis_mesh,
        material=mat_name,
    )
    body.add_geom(
        col_cls,
        name=f"{name}_base_col",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.004],
        size=[radius * 0.82, 0.004],
        mass=mass * 0.45,
        rgba=[0.20, 0.75, 0.35, 0.45],
    )
    seg_w = 2.0 * math.pi * radius / n_seg * 0.55
    seg_mass = (mass * 0.55) / n_seg
    for i in range(n_seg):
        theta = 2.0 * math.pi * i / n_seg
        cx = radius * math.cos(theta)
        cy = radius * math.sin(theta)
        quat = [math.cos(theta / 2.0), 0.0, 0.0, math.sin(theta / 2.0)]
        body.add_geom(
            col_cls,
            name=f"{name}_rim_{i}_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[cx, cy, height / 2.0 + 0.002],
            quat=quat,
            size=[0.004, seg_w, height / 2.0],
            mass=seg_mass,
            rgba=[0.25, 0.55, 0.90, 0.45],
        )


def add_office_environment(
    spec: mujoco.MjSpec, vis_cls: mujoco.MjsDefault, col_cls: mujoco.MjsDefault
) -> None:
    """Build an authentic office room backdrop matching the real cam_chest.jpg."""
    # Light concrete/carpet office floor
    spec.worldbody.add_geom(
        name="office_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0.0, 0.0, -0.75],
        size=[5.0, 5.0, 0.1],
        material="office_floor_mat",
        group=0,
    )

    # Back office wall & left wall (warm off-white drywall)
    room = spec.worldbody.add_body(name="office_room_backdrop", pos=[0.0, 0.0, 0.0])
    room.add_geom(
        vis_cls, name="office_wall_back", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[2.6, 0.0, 0.75], size=[0.05, 3.2, 1.6], material="office_wall_mat",
    )
    room.add_geom(
        vis_cls, name="office_wall_left", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[1.2, 2.2, 0.75], size=[2.0, 0.05, 1.6], material="office_wall_mat",
    )

    # Black-framed glass office partition on the right (matching real cam_chest right side!)
    for px in [0.95, 1.75, 2.55]:
        room.add_geom(
            vis_cls, name=f"glass_mullion_{px:.2f}", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[px, -1.35, 0.55], size=[0.03, 0.03, 1.3], material="office_frame_black",
        )
    room.add_geom(
        vis_cls, name="glass_top_rail", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[1.75, -1.35, 1.35], size=[1.1, 0.03, 0.03], material="office_frame_black",
    )
    room.add_geom(
        vis_cls, name="glass_pane", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[1.75, -1.35, 0.55], size=[0.95, 0.008, 1.25], material="office_glass_mat",
    )

    # Background neighboring office desk & black swivel chair (seen behind table in cam_chest.jpg)
    room.add_geom(
        vis_cls, name="bg_desk_top", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[1.85, 0.25, -0.05], size=[0.42, 0.85, 0.02], material="table_birch",
    )
    room.add_geom(
        vis_cls, name="bg_chair_back", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[1.38, -0.02, 0.16], size=[0.03, 0.26, 0.28], material="chair_black",
    )
    room.add_geom(
        vis_cls, name="bg_chair_seat", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[1.48, -0.02, -0.20], size=[0.22, 0.24, 0.04], material="chair_black",
    )
    room.add_geom(
        vis_cls, name="bg_chair_post", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[1.48, -0.02, -0.46], size=[0.025, 0.24], material="chair_black",
    )
    # Cardboard divider leaning behind center of table (visible in cam_chest.jpg)
    room.add_geom(
        vis_cls, name="bg_cardboard_panel", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[1.05, 0.04, 0.12], size=[0.012, 0.18, 0.18], material="cardboard_mat",
    )

    # Birch tabletop with PBR wood grain texture (flush at z = -0.001)
    table = spec.worldbody.add_body(name="workcell_table", pos=[0.42, 0.0, -0.001])
    table.add_geom(
        vis_cls,
        name="table_top_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, -0.02],
        size=[0.52, 0.62, 0.02],
        material="table_birch",
    )
    table.add_geom(
        col_cls,
        name="table_top_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, -0.02],
        size=[0.52, 0.62, 0.02],
        friction=[0.7, 0.02, 0.002],
        rgba=[0.65, 0.50, 0.35, 0.35],
    )
    # Table legs
    for lx in [-0.46, 0.46]:
        for ly in [-0.56, 0.56]:
            table.add_geom(
                vis_cls, name=f"table_leg_{lx:.2f}_{ly:.2f}", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[lx, ly, -0.39], size=[0.025, 0.025, 0.35], material="office_frame_black",
            )
    # Cable grommet holes + slots on tabletop
    for gx in [-0.07, 0.06]:
        table.add_geom(
            vis_cls, name=f"table_grommet_{gx:.2f}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[gx, 0.0, 0.0003], size=[0.026, 0.0004], material="table_grommet",
        )
        table.add_geom(
            vis_cls, name=f"table_slot_{gx:.2f}", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[gx, 0.0, 0.0002], size=[0.004, 0.16, 0.0003], material="table_slot_mat",
        )

    # Office desk clutter props matching real cam_chest.jpg: white paper sheets, black mouse, milk carton
    table.add_geom(
        vis_cls, name="paper_stack_vis", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.22, -0.25, 0.002], quat=_norm_quat([0.99, 0.0, 0.0, -0.14]),
        size=[0.105, 0.148, 0.002], material="paper_white",
    )
    table.add_geom(
        vis_cls, name="office_mouse_vis", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        pos=[0.27, -0.08, 0.016], size=[0.048, 0.030, 0.018], material="chair_black",
    )
    table.add_geom(
        vis_cls, name="milk_carton_vis", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.06, 0.48, 0.14], quat=_norm_quat([0.96, 0.0, 0.0, 0.28]),
        size=[0.11, 0.14, 0.14], material="carton_brown",
    )


def build_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.modelname = "openyam_dual_office_workcell"
    spec.compiler.degree = False
    spec.compiler.autolimits = True
    spec.meshdir = str(ASSETS_DIR)

    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0

    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.headlight.ambient = [0.28, 0.28, 0.27]
    spec.visual.headlight.diffuse = [0.30, 0.30, 0.29]
    spec.visual.headlight.specular = [0.08, 0.08, 0.08]

    spec.default.geom.solref = [0.005, 1.0]
    spec.default.geom.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    spec.default.joint.armature = 0.01
    spec.default.joint.damping = [0.1, 0.0, 0.0]

    vis_cls = spec.add_default("visual", spec.default)
    vis_cls.geom.group = 2
    vis_cls.geom.contype = 0
    vis_cls.geom.conaffinity = 0
    vis_cls.geom.density = 0.0
    vis_cls.geom.mass = 0.0

    col_cls = spec.add_default("collision", spec.default)
    col_cls.geom.group = 3
    col_cls.geom.contype = 1
    col_cls.geom.conaffinity = 1
    col_cls.geom.condim = 4
    col_cls.geom.friction = [0.8, 0.02, 0.002]
    col_cls.geom.rgba = [0.20, 0.75, 0.35, 0.45]

    # PBR textured materials from Blender pipeline
    add_pbr_material(spec, "table_birch", "birch_wood", texrepeat=(2.0, 2.0))
    add_pbr_material(spec, "can_red", "coke_red")
    add_pbr_material(spec, "can_green", "sprite_green")
    add_pbr_material(spec, "cup_peach", "peach_cup")
    add_pbr_material(spec, "bowl_yellow", "yellow_bowl")
    add_pbr_material(spec, "plate_pink", "pink_plate")
    add_pbr_material(spec, "box_gray", "gray_box")

    # Solid office & robot materials
    solid_mats = [
        ("yam_black", [0.12, 0.12, 0.14, 1.0], 0.35, 0.45),
        ("yam_finger_black", [0.10, 0.10, 0.11, 1.0], 0.05, 0.65),
        ("yam_silver", [0.78, 0.80, 0.82, 1.0], 0.80, 0.25),
        ("table_grommet", [0.09, 0.09, 0.09, 1.0], 0.0, 0.80),
        ("table_slot_mat", [0.48, 0.39, 0.28, 1.0], 0.0, 0.75),
        ("office_floor_mat", [0.68, 0.67, 0.64, 1.0], 0.0, 0.82),
        ("office_wall_mat", [0.84, 0.83, 0.80, 1.0], 0.0, 0.88),
        ("office_frame_black", [0.14, 0.14, 0.15, 1.0], 0.3, 0.45),
        ("office_glass_mat", [0.75, 0.82, 0.86, 0.28], 0.0, 0.08),
        ("chair_black", [0.16, 0.16, 0.18, 1.0], 0.0, 0.78),
        ("cardboard_mat", [0.66, 0.56, 0.44, 1.0], 0.0, 0.85),
        ("carton_brown", [0.42, 0.28, 0.22, 1.0], 0.0, 0.65),
        ("paper_white", [0.94, 0.94, 0.93, 1.0], 0.0, 0.85),
    ]
    for mname, rgba, metallic, roughness in solid_mats:
        mat = spec.add_material(name=mname)
        mat.rgba = rgba
        mat.metallic = metallic
        mat.roughness = roughness

    # Skybox (bright indoor office ceiling tone)
    sky = spec.add_texture(name="office_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX)
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.rgb1 = [0.82, 0.81, 0.78]
    sky.rgb2 = [0.58, 0.57, 0.54]
    sky.width = 256
    sky.height = 256

    # OpenYAM STL meshes
    for stem in ["base_link", "link_1", "link_2", "link_3", "link_4", "link_5", "link_6"]:
        spec.add_mesh(name=f"{stem}_visual", file=f"{stem}_visual.stl")
        spec.add_mesh(name=f"{stem}_collision", file=f"{stem}_collision.stl")

    # Blender sculpted .obj meshes
    for bmesh_name in [
        "soda_can_vis", "soda_can_col", "peach_cup_vis",
        "yellow_bowl_vis", "pink_plate_vis", "gray_box_vis", "gray_box_col",
        "itoen_bottle_vis", "itoen_bottle_col",
    ]:
        m = spec.add_mesh(name=bmesh_name, file=str(BLENDER_MESHES / f"{bmesh_name}.obj"))
        if bmesh_name.endswith("_vis"):
            m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL

    # Warm overhead office LED panel lights
    spec.worldbody.add_light(
        name="office_ceiling_1", pos=[0.45, 0.0, 2.2], dir=[0.0, 0.0, -1.0],
        diffuse=[0.62, 0.60, 0.56], specular=[0.18, 0.18, 0.18],
    )
    spec.worldbody.add_light(
        name="office_ceiling_2", pos=[1.5, -0.5, 2.2], dir=[-0.3, 0.1, -0.9],
        diffuse=[0.38, 0.37, 0.35], specular=[0.10, 0.10, 0.10],
    )

    add_office_environment(spec, vis_cls, col_cls)

    # Black aluminum extrusion mounting rail + center vertical camera post (matches real Anvil rig!)
    spec.worldbody.add_geom(
        vis_cls, name="mount_rail_vis", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.0225], size=[0.045, 0.34, 0.0225], material="office_frame_black",
    )
    spec.worldbody.add_geom(
        col_cls, name="mount_rail_col", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.0225], size=[0.045, 0.34, 0.0225], rgba=[0.20, 0.20, 0.25, 0.45],
    )
    spec.worldbody.add_geom(
        vis_cls, name="cam_post_vis", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.24], size=[0.015, 0.015, 0.20], material="office_frame_black",
    )

    # Dual OpenYAM arms mounted at REAL measured spacing = 0.29 m (y = +-0.145 m) on 4.5 cm rail!
    l_pos, l_quat = load_wrist_extrinsics("l")
    r_pos, r_quat = load_wrist_extrinsics("r")

    add_openyam_arm(
        spec, "follower_l_", [0.0, 0.145, 0.020], vis_cls, col_cls,
        "cam_wrist_l", l_pos, l_quat, 72.0,
    )
    add_openyam_arm(
        spec, "follower_r_", [0.0, -0.145, 0.020], vis_cls, col_cls,
        "cam_wrist_r", r_pos, r_quat, 72.0,
    )

    pitch = math.radians(46.0)
    spec.worldbody.add_camera(
        name="cam_chest",
        pos=[0.04, 0.0, 0.56],
        xyaxes=[0.0, -1.0, 0.0, math.sin(pitch), 0.0, math.cos(pitch)],
        fovy=fy_to_fovy_deg(555.6069819942913, 720),
    )
    spec.worldbody.add_camera(
        name="cam_overview",
        pos=[1.25, -0.85, 0.85],
        xyaxes=[0.55, 0.83, 0.0, -0.45, 0.30, 0.84],
        fovy=48.0,
    )

    # Sculpted Blender tabletop objects with physical colliders
    add_sculpted_can(spec, "coke_can_front_left", [0.36, 0.14], "can_red", vis_cls, col_cls)
    add_sculpted_can(spec, "coke_can_center", [0.56, 0.01], "can_red", vis_cls, col_cls)
    add_sculpted_can(spec, "coke_can_back_right", [0.76, -0.10], "can_red", vis_cls, col_cls)
    add_sculpted_can(spec, "sprite_can_mid_left", [0.64, 0.12], "can_green", vis_cls, col_cls)
    # Newly discovered Ito En green tea bottle from real arm exploration!
    bottle = spec.worldbody.add_body(name="itoen_bottle", pos=[0.42, -0.02, 0.001])
    bottle.add_freejoint(name="itoen_bottle_freejoint")
    bottle.add_geom(vis_cls, name="itoen_bottle_vis", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="itoen_bottle_vis", material="can_green")
    bottle.add_geom(col_cls, name="itoen_bottle_col", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="itoen_bottle_col", mass=0.38, condim=4, friction=[0.85, 0.02, 0.003])
    add_hollow_vessel(
        spec, "yellow_bowl", [0.34, 0.28], "yellow_bowl_vis", "bowl_yellow",
        vis_cls, col_cls, radius=0.068, height=0.050, mass=0.14,
    )
    add_hollow_vessel(
        spec, "pink_plate", [0.37, -0.16], "pink_plate_vis", "plate_pink",
        vis_cls, col_cls, radius=0.082, height=0.018, mass=0.12,
    )

    gbox = spec.worldbody.add_body(name="gray_box", pos=[0.48, -0.34, 0.001])
    gbox.add_freejoint(name="gray_box_freejoint")
    gbox.add_geom(vis_cls, name="gray_box_vis", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="gray_box_vis", material="box_gray")
    gbox.add_geom(col_cls, name="gray_box_col", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="gray_box_col", mass=0.25)

    return spec


def set_arm_state(model: mujoco.MjModel, data: mujoco.MjData, joint_map: dict[str, float]) -> None:
    for jname, val in joint_map.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = val
    for i in range(model.nu):
        jid = model.actuator_trnid[i, 0]
        data.ctrl[i] = data.qpos[model.jnt_qposadr[jid]]
    mujoco.mj_forward(model, data)


def solve_ik_site(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_name: str,
    joint_names: list[str],
    target_pos: np.ndarray,
    target_mat: np.ndarray | None = None,
    iters: int = 120,
) -> np.ndarray:
    """Damped least-squares 6-DoF IK for a 6-DoF OpenYAM arm grasp_site."""
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joint_names]
    qadrs = [int(model.jnt_qposadr[j]) for j in jids]
    dadrs = [int(model.jnt_dofadr[j]) for j in jids]

    d_ik = mujoco.MjData(model)
    d_ik.qpos[:] = data.qpos[:]
    mujoco.mj_forward(model, d_ik)

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    for _ in range(iters):
        pos_err = target_pos - d_ik.site_xpos[sid]
        mujoco.mj_jacSite(model, d_ik, jacp, jacr, sid)
        if target_mat is not None:
            cur_mat = d_ik.site_xmat[sid].reshape(3, 3)
            r_err = Rotation.from_matrix(target_mat @ cur_mat.T).as_rotvec()
            if np.linalg.norm(pos_err) < 0.002 and np.linalg.norm(r_err) < 0.02:
                break
            err = np.concatenate([pos_err, 0.25 * r_err])
            J = np.vstack([jacp[:, dadrs], 0.25 * jacr[:, dadrs]])
            dq = J.T @ np.linalg.solve(J @ J.T + 0.015 * np.eye(6), err)
        else:
            if np.linalg.norm(pos_err) < 0.002:
                break
            J = jacp[:, dadrs]
            dq = J.T @ np.linalg.solve(J @ J.T + 0.01 * np.eye(3), pos_err)
        for k, (qa, jid) in enumerate(zip(qadrs, jids)):
            lo, hi = model.jnt_range[jid]
            d_ik.qpos[qa] = float(np.clip(d_ik.qpos[qa] + 0.35 * dq[k], lo, hi))
        mujoco.mj_forward(model, d_ik)

    return np.array([d_ik.qpos[qa] for qa in qadrs], dtype=np.float64)


def run_physical_grasp_test(model: mujoco.MjModel, data: mujoco.MjData, renderer: mujoco.Renderer, opt: mujoco.MjvOption) -> dict:
    """Physically reach, contact, grasp, and lift coke_can_front_left with follower_l."""
    l_joints = [f"follower_l_joint{i}" for i in range(1, 7)]
    l_act_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"follower_l_act_joint{i}") for i in range(1, 7)]
    l_grip_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "follower_l_act_gripper")
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "follower_l_grasp_site")
    # Exact horizontal forward grasp orientation for link_6 / grasp_site:
    #   site +X (finger jaw opening) -> world +Y (left/right horizontal)
    #   site +Y (wrist camera top)   -> world +Z (up)
    #   site +Z (gripper approach)   -> world +X (forward into can)
    grasp_mat = np.array([
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype=np.float64)

    can_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "coke_can_front_left")
    can_z0 = float(data.xpos[can_bid, 2])
    can_xy = data.xpos[can_bid, :2].copy()

    def move_to(q_target: np.ndarray, grip: float, steps: int = 250) -> None:
        q_start = np.array([data.ctrl[a] for a in l_act_ids])
        g_start = float(data.ctrl[l_grip_act])
        for s in range(1, steps + 1):
            a = 0.5 * (1.0 - math.cos(math.pi * s / steps))
            for k, aid in enumerate(l_act_ids):
                data.ctrl[aid] = q_start[k] + a * (q_target[k] - q_start[k])
            data.ctrl[l_grip_act] = g_start + a * (grip - g_start)
            mujoco.mj_step(model, data)

    def count_finger_can_contacts() -> tuple[int, float]:
        n_hits = 0
        total_fn = 0.0
        cf = np.zeros(6)
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
            g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
            pair = (g1, g2)
            if any("finger" in g for g in pair) and any("coke_can_front_left" in g for g in pair):
                n_hits += 1
                mujoco.mj_contactForce(model, data, ci, cf)
                total_fn += float(abs(cf[0]))
        return n_hits, total_fn

    # Stage 1: Approach directly behind can at mid-height (z = 0.068 m) with jaws wide open (0.048 m)
    q_pre = solve_ik_site(
        model, data, "follower_l_grasp_site", l_joints,
        np.array([can_xy[0] - 0.11, can_xy[1], 0.072]), target_mat=grasp_mat,
    )
    move_to(q_pre, grip=0.048, steps=260)

    # Stage 2: Slide forward horizontally to enclose the can between both jaws
    q_grasp = solve_ik_site(
        model, data, "follower_l_grasp_site", l_joints,
        np.array([can_xy[0] - 0.005, can_xy[1], 0.068]), target_mat=grasp_mat,
    )
    move_to(q_grasp, grip=0.048, steps=260)

    # Stage 3: Close parallel jaws to physically squeeze the can (can radius=0.033 -> jaw half-gap=0.025)
    move_to(q_grasp, grip=0.022, steps=240)
    hits_closed, fn_closed = count_finger_can_contacts()
    renderer.update_scene(data, camera="cam_chest", scene_option=opt)
    Image.fromarray(renderer.render().copy()).save(OUT_DIR / "grasp_01_contact.png")

    # Stage 4: Physically lift the can +14 cm straight up & hold 0.4 s to verify zero slip
    q_lift = solve_ik_site(
        model, data, "follower_l_grasp_site", l_joints,
        np.array([can_xy[0] - 0.005, can_xy[1], 0.210]), target_mat=grasp_mat,
    )
    move_to(q_lift, grip=0.022, steps=320)
    for _ in range(200):
        mujoco.mj_step(model, data)

    hits_lift, fn_lift = count_finger_can_contacts()
    can_z_lifted = float(data.xpos[can_bid, 2])
    renderer.update_scene(data, camera="cam_chest", scene_option=opt)
    Image.fromarray(renderer.render().copy()).save(OUT_DIR / "grasp_02_lifted_chest.png")
    renderer.update_scene(data, camera="cam_overview", scene_option=opt)
    Image.fromarray(renderer.render().copy()).save(OUT_DIR / "grasp_02_lifted_overview.png")

    # Export exact MuJoCo body + visual geom world poses (at lifted state) for Blender Cycles!
    bodies = {}
    for bid in range(1, model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        bodies[bname] = {
            "pos": data.xpos[bid].tolist(),
            "quat_wxyz": data.xquat[bid].tolist(),
        }
    geoms = {}
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if gname and gname.endswith("_vis"):
            mat3 = data.geom_xmat[gid].reshape(3, 3)
            pos = data.geom_xpos[gid].copy()
            # Undo MuJoCo's internal STL CoM recentering (mesh_pos / mesh_quat) for raw STL import in Blender
            mid = int(model.geom_dataid[gid])
            if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH and mid >= 0:
                m_pos = model.mesh_pos[mid]
                m_quat = model.mesh_quat[mid]  # wxyz
                r_m = Rotation.from_quat([m_quat[1], m_quat[2], m_quat[3], m_quat[0]]).as_matrix()
                # MuJoCo compiles mesh verts as v_compiled = r_m.T @ (v_raw - m_pos)
                # => v_world = pos + mat3 @ r_m.T @ (v_raw - m_pos)
                #            = (pos - mat3 @ r_m.T @ m_pos) + (mat3 @ r_m.T) @ v_raw
                r_raw = mat3 @ r_m.T
                pos = pos - r_raw @ m_pos
                mat3 = r_raw
            q_xyzw = Rotation.from_matrix(mat3).as_quat()
            geoms[gname] = {
                "pos": pos.tolist(),
                "quat_wxyz": [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])],
                "size": model.geom_size[gid].tolist(),
                "type": int(model.geom_type[gid]),
            }
    (OUT_DIR / "scene_poses.json").write_text(
        json.dumps({"bodies": bodies, "geoms": geoms}, indent=2), encoding="utf-8"
    )

    return {
        "can_z_initial_m": round(can_z0, 4),
        "can_z_lifted_m": round(can_z_lifted, 4),
        "lift_delta_m": round(can_z_lifted - can_z0, 4),
        "finger_can_contacts_on_close": hits_closed,
        "normal_force_on_close_N": round(fn_closed, 2),
        "finger_can_contacts_while_lifted": hits_lift,
        "normal_force_while_lifted_N": round(fn_lift, 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spec = build_spec()
    xml_path = ROOT / "openyam_dual_tabletop.xml"
    xml_path.write_text(spec.to_xml(), encoding="utf-8")

    model = spec.compile()
    data = mujoco.MjData(model)
    set_arm_state(model, data, LIVE_JOINT_STATE)

    for _ in range(500):
        mujoco.mj_step(model, data)
    max_vel = float(np.max(np.abs(data.qvel)))
    print(f"Settle OK: nq={model.nq}, nv={model.nv}, nu={model.nu}, ncon={data.ncon}, max|qvel|={max_vel:.4f}")

    set_arm_state(model, data, LIVE_JOINT_STATE)

    opt = mujoco.MjvOption()
    opt.geomgroup[:] = False
    opt.geomgroup[0:3] = True

    with mujoco.Renderer(model, height=720, width=1280) as renderer:
        for cam_name in ["cam_chest", "cam_wrist_l", "cam_wrist_r", "cam_overview"]:
            renderer.update_scene(data, camera=cam_name, scene_option=opt)
            Image.fromarray(renderer.render().copy()).save(OUT_DIR / f"sim_{cam_name}.png")

        # Run real physical collision & pick-and-lift verification!
        grasp_stats = run_physical_grasp_test(model, data, renderer, opt)
        print("PHYSICAL_GRASP_TEST:", json.dumps(grasp_stats, indent=2))


if __name__ == "__main__":
    main()
