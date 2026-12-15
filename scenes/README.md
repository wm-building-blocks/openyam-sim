# MuJoCo scenes (MJCF)

One MJCF file per eval task. Each is the complete OpenYAM V2.3b sim scene exactly as the eval builds it: two YAM arms
with i2rt grippers and their position actuators, the table, the task's 4 objects at their seed-0 positions, the
calibrated head and wrist cameras, and the contact settings. Open one directly:

```bash
python -m mujoco.viewer --mjcf=pick_white_mouse.xml
```

You can also drag the file into MuJoCo's `simulate`. Load keyframe `start` to get the eval's episode start: the real robot's
start joints, after the eval's settle steps. In the viewer, use the Simulation panel's Key slider and Load key button.
In Python:

```python
import mujoco
m = mujoco.MjModel.from_xml_path("pick_white_mouse.xml")
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)   # keyframe "start"
```

| file | task (instruction) |
|---|---|
| `pick_white_mouse.xml` | "Pick up the white mouse using right arm" |
| `pick_green_bottle.xml` | "Pick up the green bottle using right arm" |
| `pick_tan_cup.xml` | "Pick up the cup using left arm" |
| `pick_peach_bowl.xml` | "Pick up the orange bowl using left arm" |
| `pick_coke_can.xml` | "Pick up the red can using right arm" |

`assets/` holds the meshes (robot STLs, object OBJs) and textures the XMLs use. The convex collision hulls are written
inline in the XML as vertex lists, which is why each file is about 0.9 MB. MuJoCo draws plain colours; the camera images
the policy sees in the eval come from Blender Cycles (see `../docs/docker.md`).

## What is in the scene

- Units are metres and radians, with z up. Timestep 2 ms, implicitfast integrator, elliptic friction cone.
- 14 position actuators: `follower_{l,r}_act_joint1..6` (joint angle, rad) and `follower_{l,r}_act_gripper` (finger
  travel in m, 0 = closed, 0.044 = open).
- Cameras: `cam_chest` (head, calibrated), `cam_wrist_l` and `cam_wrist_r` (wrist cameras, refit to the real robot),
  and `cam_overview`.
- The eval sends one action every 17 physics steps (34 ms). Its policy loop, IK, success check and rendering are in
  `../openyam_mujoco/eval_openyam_v2.py`; the XML is only the physical scene. Other seeds move the objects
  (`build_v2_spec_and_cfg` in the same file).

## Checks done on export

Each XML was reloaded with MuJoCo 4.0.1, the version in the image, and compared with the model the eval compiles:

- Same numbers of bodies, joints, geoms, meshes, cameras and actuators, and identical masses.
- Every other parameter matches to the precision of the XML text: at most 5×10⁻⁷ for quaternions, and a relative
  2×10⁻⁶ for actuator bias.
- 3 s of simulation from `start`, with both arms swinging and the grippers closing, stay within 6×10⁻⁶ rad of the
  eval's own model.

Use MuJoCo 4.0.1 or newer; older versions may not read every attribute.
