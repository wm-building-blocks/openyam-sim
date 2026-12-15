"""Forward kinematics for the six-axis i2rt YAM arm used by ABC-130k.

The chain is the fixed i2rt YAM URDF revision with SHA256
``5b9ccf966aa353ccf1e82ad6e751b899333fab7c0b4d1071316172201da68c4e``.
Its TCP is the official ``grasp_site``: a 134.7 mm offset from link 6 plus
the site's 180-degree X rotation.  Joint order is ``joint1 ... joint6``.

ABC's released pose rows use a station frame close to the left arm base.  A
held-out replay against source ``RobotState.pose`` found two fixed right-base
placements in the RealSense corpus.  The standard station is near -610.15 mm
in Y; a distinct wide-FOV 640x480 station is near -800.19 mm.  The small
sub-millimetre XYZ corrections below align this URDF revision to the released
source pose convention.  They never affect same-arm delta translations, but
they do make FK-derived absolute EEF state compatible with source pose rows.
"""

from __future__ import annotations

from dataclasses import dataclass
import json

import numpy as np


YAM_URDF_SHA256 = "5b9ccf966aa353ccf1e82ad6e751b899333fab7c0b4d1071316172201da68c4e"
YAM_TCP_LINK = "grasp_site"
YAM_TCP_OFFSET = np.array([0.0, 0.0, -0.1347], dtype=np.float64)
YAM_TCP_ROTATION = np.diag([1.0, -1.0, -1.0])

# Values copied from the pinned i2rt YAM URDF.  Storing only the six movable
# joint transforms keeps FK lightweight and independent of mesh packages.
_JOINT_ORIGINS = np.array(
    [
        [-2.49777947129965e-07, -9.17402363407408e-13, 0.0679999999995413],
        [-0.0455, -0.0339, -0.02],
        [4.08431e-07, -0.0688, 0.264],
        [-0.0600003, -0.0688, -0.244999],
        [-0.0405003, 0.0338995, -0.0739989],
        [0.0404996, 2.39858e-07, -0.0356],
    ],
    dtype=np.float64,
)
_JOINT_RPY = np.array(
    [
        [0.0, 1.5708, 3.1415963267949],
        [-1.7953e-16, 5.55112e-17, -3.14159],
        [-2.99502e-14, -1.6015e-14, -3.14159],
        [2.95536e-14, 8.52374e-14, -2.10585e-14],
        [2.73264e-14, -4.32956e-16, -8.32667e-17],
        [8.83309e-16, -5.88588e-16, 7.69861e-14],
    ],
    dtype=np.float64,
)
_JOINT_AXES = np.array(
    [
        [-1.0, 0.0, 0.0],
        [3.58252e-15, 1.0, -3.2007e-16],
        [4.54273e-15, 1.0, 1.04275e-14],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.46014e-15, 2.40808e-14, -1.0],
    ],
    dtype=np.float64,
)
_JOINT_AXES /= np.linalg.norm(_JOINT_AXES, axis=1, keepdims=True)


@dataclass(frozen=True)
class ABCYAMBaseProfile:
    """ABC station base placement inferred from camera metadata."""

    name: str
    reason: str


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = np.moveaxis(np.asarray(rpy, dtype=np.float64), -1, 0)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    result = np.empty((*np.shape(roll), 3, 3), dtype=np.float64)
    result[..., 0, 0] = cy * cp
    result[..., 0, 1] = cy * sp * sr - sy * cr
    result[..., 0, 2] = cy * sp * cr + sy * sr
    result[..., 1, 0] = sy * cp
    result[..., 1, 1] = sy * sp * sr + cy * cr
    result[..., 1, 2] = sy * sp * cr - cy * sr
    result[..., 2, 0] = -sp
    result[..., 2, 1] = cp * sr
    result[..., 2, 2] = cp * cr
    return result


_JOINT_ORIGIN_ROTATIONS = _rpy_matrix(_JOINT_RPY)


def _axis_angle_matrix(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    angle = np.asarray(angle, dtype=np.float64)
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return (
        np.eye(3)
        + np.sin(angle)[..., None, None] * skew
        + (1.0 - np.cos(angle))[..., None, None] * (skew @ skew)
    )


def batch_yam_fk(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return arm-base-to-TCP matrices and validity for ``[...,6]`` joints.

    Invalid joint rows are filled with NaN matrices and marked false.
    """
    joints = np.asarray(joints, dtype=np.float64)
    if joints.shape[-1] != 6:
        raise ValueError(f"YAM joints must end in 6, got {joints.shape}")
    leading = joints.shape[:-1]
    flat = joints.reshape(-1, 6)
    valid = np.isfinite(flat).all(axis=1)
    safe = np.where(valid[:, None], flat, 0.0)
    rotation = np.broadcast_to(np.eye(3), (len(flat), 3, 3)).copy()
    position = np.zeros((len(flat), 3), dtype=np.float64)
    for index in range(6):
        position += np.einsum("nij,j->ni", rotation, _JOINT_ORIGINS[index])
        local = _JOINT_ORIGIN_ROTATIONS[index] @ _axis_angle_matrix(
            _JOINT_AXES[index], safe[:, index]
        )
        rotation = rotation @ local
    position += np.einsum("nij,j->ni", rotation, YAM_TCP_OFFSET)
    rotation = rotation @ YAM_TCP_ROTATION

    poses = np.zeros((len(flat), 4, 4), dtype=np.float64)
    poses[:, :3, :3] = rotation
    poses[:, :3, 3] = position
    poses[:, 3, 3] = 1.0
    poses[~valid] = np.nan
    return poses.reshape(*leading, 4, 4), valid.reshape(leading)


def abc_yam_world_from_arm_base(profile: str = "standard") -> np.ndarray:
    """Return ``[left,right,4,4]`` transforms for an ABC RealSense station."""
    if profile == "standard":
        translations = np.array(
            [
                [-0.00017, 0.00015, -0.00936],
                [-0.00016, -0.61015, -0.00935],
            ],
            dtype=np.float64,
        )
    elif profile == "wide_640":
        translations = np.array(
            [
                [-0.00013, 0.00017, -0.00936],
                [-0.00012, -0.80019, -0.00935],
            ],
            dtype=np.float64,
        )
    else:
        raise ValueError(f"unknown ABC YAM base profile: {profile}")
    transforms = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
    transforms[:, :3, 3] = translations
    return transforms


def abc_yam_base_profile(camera_calibrations_json: str | None) -> ABCYAMBaseProfile:
    """Select the observed ABC RealSense station geometry.

    The only wide-base station in held-out source-pose replay has 640x480 top
    calibration with raw ``fx`` around 283--288 pixels.  The separation from
    standard stations (``fx >= 392`` at that resolution) is large.  Missing or
    unusual calibration falls back to the official standard station family.
    """
    try:
        calibrations = json.loads(camera_calibrations_json or "{}")
        top = calibrations.get("/top-camera", {})
        matrix = top.get("K", [])
        width = int(top.get("width", 0))
        fx = float(matrix[0]) if len(matrix) == 9 else float("nan")
        if width == 640 and 260.0 <= fx < 330.0:
            return ABCYAMBaseProfile(
                "wide_640", f"top calibration width=640 fx={fx:.6f}"
            )
        if np.isfinite(fx):
            return ABCYAMBaseProfile(
                "standard", f"standard/default top calibration width={width} fx={fx:.6f}"
            )
    except (TypeError, ValueError, json.JSONDecodeError):
        pass
    return ABCYAMBaseProfile("standard", "missing/unusable calibration; standard design fallback")


def bimanual_yam_fk(
    joints: np.ndarray,
    world_from_arm_base: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ABC-world TCP matrices for bimanual joints ``[N,2,6]``."""
    joints = np.asarray(joints, dtype=np.float64)
    base = np.asarray(world_from_arm_base, dtype=np.float64)
    if joints.ndim != 3 or joints.shape[1:] != (2, 6):
        raise ValueError(f"bimanual YAM joints must be [N,2,6], got {joints.shape}")
    if base.shape != (2, 4, 4):
        raise ValueError(f"world_from_arm_base must be [2,4,4], got {base.shape}")
    local, valid = batch_yam_fk(joints)
    world = base[None, ...] @ local
    world[~valid] = np.nan
    return world, valid
