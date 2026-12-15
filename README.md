# OpenYAM Sim V2.3b

A closed-loop simulation eval for the OpenYAM dual-arm robot: two i2rt YAM arms with linear grippers. It has
MuJoCo physics, Blender Cycles rendering of the robot's three cameras (head + two wrists), five pick-up tasks whose
objects and cameras are matched to the real lab, and an HTTP interface for plugging in your policy.

![the five objects](objects/previews.jpg)

## What is in this repository

| path | contents |
|---|---|
| [`scenes/`](scenes/README.md) | the full sim scene of each task as a standalone MuJoCo MJCF file (arms, table, objects, cameras, start keyframe) |
| [`objects/`](objects/README.md) | the 5 target objects: render model (GLB) and MuJoCo body (MJCF + collision meshes) |
| `openyam_mujoco/` | the sim source: scene builder, eval loop (`eval_openyam_v2.py`), Cycles render service, robot meshes, camera calibration |
| `Dockerfile`, `requirements.txt`, `openyam-eval.sh` | the eval image and its entry point |
| [`docs/docker.md`](docs/docker.md) | how to run the eval against your policy, the `/act` protocol, the success rule and the switches |

## Quick start

Look at a scene in MuJoCo, without docker:

```bash
pip install mujoco==4.0.1
python -m mujoco.viewer --mjcf=scenes/pick_white_mouse.xml
```

Run the full eval, with Cycles rendering and your policy in the loop. You need Linux, an NVIDIA GPU and the NVIDIA
Container Toolkit.

```bash
docker build -t openyam-sim:v23b .          # or: docker load the image from the Releases page
mkdir -p out
docker run --rm --gpus '"device=0"' -v "$PWD/out":/data/ziqiao/openyam_mujoco/ckpt_eval openyam-sim:v23b --smoke
docker run --rm --gpus '"device=0"' --network host -v "$PWD/out":/data/ziqiao/openyam_mujoco/ckpt_eval \
  openyam-sim:v23b --policy-port 8000 --tag my_model
```

Your policy server answers `POST http://127.0.0.1:8000/act`. It receives three camera images and the joint state,
and returns absolute end-effector pose chunks for both arms ([protocol](docs/docker.md#act-protocol)). One run is
5 tasks × 8 seeds = 40 episodes. The results go to `out/my_model/results.jsonl`.

## Tasks

| task | instruction | arm |
|---|---|---|
| `pick_white_mouse` | Pick up the white mouse using right arm | right |
| `pick_green_bottle` | Pick up the green bottle using right arm | right |
| `pick_tan_cup` | Pick up the cup using left arm | left |
| `pick_peach_bowl` | Pick up the orange bowl using left arm | left |
| `pick_coke_can` | Pick up the red can using right arm | right |

An episode succeeds when the target object is still at least 4.5 cm above its start height after a 1 s hold, without
table or self penetration over 8 mm, and with an IK error of at most 50 mm.

## License

MIT (see `LICENSE`), except third-party files. The coke can and apple meshes and textures come from GenieSim
(AgiBot World) and are **CC BY-NC-SA 4.0**, for non-commercial use only. See `THIRD_PARTY_NOTICES.md`.
