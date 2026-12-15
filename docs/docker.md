# Running the eval (docker)

The eval image holds the closed-loop eval of the OpenYAM V2.3b sim: two YAM arms with i2rt grippers on a table, 5
pick-up tasks (see `../objects/`), MuJoCo physics, and Blender Cycles rendering the three cameras (head + 2 wrists).
Your policy runs outside the container as an HTTP server. The eval sends it camera images + joint state and executes the
action chunks it returns.

- Ubuntu 24.04, Python 3.12, MuJoCo 4.0.1, Blender 4.2.3 (Cycles, OptiX), ffmpeg. About 2.3 GB unpacked.
- Needs Linux x86_64, an NVIDIA GPU and the NVIDIA Container Toolkit (`--gpus`). Tested on NVIDIA L40S.

## Build or load

Build it from the repository root. The build uses only public sources: Ubuntu packages, Blender 4.2.3 from
download.blender.org with its sha256 checked, and PyPI packages pinned in `requirements.txt`. It takes a few minutes.

```bash
docker build -t openyam-sim:v23b .
```

Or load the prebuilt image from the Releases page (check it with `sha256sum -c SHA256SUMS` first):

```bash
gunzip -c openyam-sim_v23b.tar.gz | docker load
```

## Smoke test

```bash
mkdir -p out
docker run --rm --gpus '"device=0"' -v "$PWD/out":/data/ziqiao/openyam_mujoco/ckpt_eval openyam-sim:v23b --smoke
```

`--smoke` checks the FK/IK contract and renders the start scene of the 5 tasks (seed 0) to
`out/smoke/v2_chunk0_<task>_s0.png` (head | left wrist | right wrist, 480×270 each). It ends with `SMOKE OK`.

## Evaluate a policy

1. Start your policy server on the host, listening on `127.0.0.1:<P>` and answering `POST /act` (protocol below).
2. Run the eval with host networking:

```bash
docker run --rm --gpus '"device=0"' --network host -v "$PWD/out":/data/ziqiao/openyam_mujoco/ckpt_eval \
  openyam-sim:v23b --policy-port <P> --tag my_model
```

Options: `--seeds 0,1,...,7` (default all 8, so 5 tasks × 8 seeds = 40 episodes), `--tasks all|pick_white_mouse,...`,
`--render-port N` (default 19300; give each container on one host its own), `-- <extra eval_openyam_v2.py args>`
(e.g. `-- --save-all-videos --save-traj`). `--help` prints a short usage.

Results: `out/my_model/results.jsonl` (one line per episode) plus MP4s of the seed-0 episodes.

## `/act` protocol

Request (JSON, one per action chunk):

```json
{
  "instruction": "Pick up the white mouse using right arm",
  "seed": 420000,
  "state": {"left":  {"joints": [6 joint angles, rad], "gripper": 0.0-1.0},
            "right": {"joints": [...], "gripper": ...}},
  "images": {"head_camera": "<base64 JPEG>", "left_wrist_camera": "<base64 JPEG>", "right_wrist_camera": "<base64 JPEG>"},
  "steps": 10
}
```

The images are 480×270. `gripper` is the measured opening, 1 = fully open (44 mm finger travel) and 0 = closed.
`steps` (number of denoising steps) and `seed` can be ignored.

Response:

```json
{"left":  {"pos": [[x, y, z], ...], "quat_wxyz": [[w, x, y, z], ...], "gripper": [g, ...]},
 "right": {"pos": [...], "quat_wxyz": [...], "gripper": [...]}}
```

- Absolute TCP poses (FK in `yam_fk.py`) for both arms, in the robot frame: origin at the left arm's base, x forward
  (towards the objects), y left, z up, metres. The right arm's base is at y = -0.6 m.
- `gripper` is 0-1 with 1 = open. The eval binarizes it at 0.5.
- One action step lasts 34 ms (17 physics steps of 2 ms, about 30 Hz), and joint commands arrive with the command delay
  of the real-robot calibration. The eval executes up to 32 steps of each chunk, then asks for the next chunk, for up
  to 32 chunks; it stops early once the object has been held up. The inactive arm should hold its pose.

An episode succeeds when the target object is still ≥ 4.5 cm above its start height after a 1 s settle hold, with
no table or self penetration over 8 mm and an IK error of at most 50 mm.

## Switches (`docker run -e ...`)

The defaults are the V2.3b leaderboard settings; keep them to get comparable numbers. For ablations:

| variable | default | alternative |
|---|---|---|
| `OPENYAM_BACKDROP` | real lab photo beyond the table edge (x > 0.80 m) | `none`: plain studio backdrop |
| `OPENYAM_CAN_FRICTION` | `0.5` | any value |
| `OPENYAM_WRIST_CALIB` | wrist-camera mounts refit to the real robot | `none` |
| `OPENYAM_START_Q` | real start joints | `none` |

`docker run ... openyam-sim:v23b bash` gives a shell; `... python <script>` runs the eval's Python.
The source tree in the image (`/data/ziqiao/openyam_mujoco`) is `../openyam_mujoco/` of this repository.
