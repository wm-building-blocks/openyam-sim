"""Persistent Blender 4.2.3 Cycles (OptiX GPU) pure-3D multi-view render daemon for calibrated V2 OpenYAM rollouts.

All 3 cameras (cam_chest, cam_wrist_l, cam_wrist_r) render pure 3D Cycles geometry; since 2026-12-07 the real lab photo is
the backdrop beyond the table line x=0.80 m (backdrop_real.py, OPENYAM_BACKDROP=none -> the old dark wall).
Run (inside the image):
  CUDA_VISIBLE_DEVICES=0 /data/ziqiao/tools/blender/blender --background --python cycles_render_service_v2.py -- --port 19204 --samples 4
"""

from __future__ import annotations

import math
import os
import pickle
import socket
import struct
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backdrop_real
import blender_batch_render_cases as brc
import blender_worker_all as bwa


# OPENYAM_FINGERS=<tag>: load openyam_finger_{l,r}_vis_<tag>.obj (matte black) instead of the original fins.
# "real" = rebuilt from real wrist outlines with the original wrist calibration (2026-12-01 v2);
# "real_v4" = rebuilt under the refit wrist cameras (wrist_cam_override_20261201.json). Unset: original fins.
# "i2rt" = the official i2rt linear_4310 tips (the real robot's part) at the mount fitted to the real wrist frames
# (bench_coke/geomcheck/build_i2rt_fingers.py). Default real_v4 2026-12-01..12-06, i2rt since
# 2026-12-07; the eval's collision follows it (OPENYAM_FINGER_COL). OPENYAM_FINGERS=original -> the old fins.
FINGER_TAG = os.environ.get("OPENYAM_FINGERS", "i2rt").strip()
REAL_FINGERS = FINGER_TAG.lower() not in ("", "none", "off", "original")
# OPENYAM_GRIPPER_BODY=i2rt (default since 2026-12-09): link_6 is drawn as
# the official i2rt linear_4310 gripper body (link_6_housing_vis_i2rt.obj) and every finger carries its rack carriage at
# the official mount (openyam_carriage_{l,r}_vis_i2rt.obj, slides with the finger, hidden in its own arm's wrist view
# like link_6), so the fingers stay attached at every opening. The tips and their collision are unchanged.
# OPENYAM_GRIPPER_BODY=yam -> the old YAM housing without carriages (open fingers float ~11 mm beside it).
# Built by docker/v23b_gripper/build/build_gripper_body.py.
GRIPPER_BODY = os.environ.get("OPENYAM_GRIPPER_BODY", "i2rt").strip().lower()
I2RT_BODY = GRIPPER_BODY == "i2rt"
OWN_WRIST_HIDDEN = ("wrist_cam_housing_vis", "link_6_vis", "link_5_vis", "carriage_l_vis", "carriage_r_vis")


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    port = 19204
    samples = 4
    device = "optix"
    use_denoise = True
    for i, a in enumerate(argv):
        if a == "--port" and i + 1 < len(argv):
            port = int(argv[i + 1])
        elif a == "--samples" and i + 1 < len(argv):
            samples = int(argv[i + 1])
        elif a == "--device" and i + 1 < len(argv):
            device = argv[i + 1].strip().lower()
        elif a == "--no-denoise":
            use_denoise = False
    return port, samples, device, use_denoise


def recvall(conn: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def configure_deterministic_device(scene, device: str = "optix") -> None:
    scene.render.engine = "CYCLES"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 8
    if device == "cpu":
        scene.cycles.device = "CPU"
        print("CYCLES_DEVICE=CPU (deterministic threads=8)", flush=True)
        return
    prefs = bpy.context.preferences.addons["cycles"].preferences
    order = ("CUDA", "OPTIX") if device == "cuda" else ("OPTIX", "CUDA")
    for dev_type in order:
        try:
            prefs.compute_device_type = dev_type
            prefs.get_devices()
            for d in prefs.devices:
                d.use = False
            matching = [d for d in prefs.devices if d.type == dev_type]
            if matching:
                matching[0].use = True
                scene.cycles.device = "GPU"
                print(f"CYCLES_DEVICE={dev_type} (1 GPU enabled: {matching[0].name})", flush=True)
                return
        except Exception:
            pass
    scene.cycles.device = "CPU"
    print("CYCLES_DEVICE=CPU (fallback)", flush=True)


def setup_base_scene(samples: int, device: str = "optix", use_denoise: bool = True):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_deterministic_device(scene, device=device)
    scene.cycles.samples = samples
    scene.cycles.seed = 0
    scene.cycles.use_animated_seed = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = bool(use_denoise)
    if use_denoise:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        if hasattr(scene.cycles, "denoising_use_gpu"):
            scene.cycles.denoising_use_gpu = False
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 4
    scene.cycles.volume_bounces = 0

    scene.render.resolution_x = 480
    scene.render.resolution_y = 270
    scene.render.dither_intensity = 0.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -0.90

    world = bpy.data.worlds.new("OfficeHDRI")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    if brc.HDRI_PATH.exists():
        env = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(brc.HDRI_PATH))
        world.node_tree.links.new(env.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.42

    for lname, loc, energy, sx, sy, col in [
        ("OfficeLED_Main", (0.45, 0.05, 1.85), 220.0, 0.95, 0.50, (1.0, 0.91, 0.78)),
        ("OfficeLED_Fill", (0.15, -0.45, 1.50), 55.0, 0.90, 0.45, (0.95, 0.93, 0.90)),
    ]:
        ldata = bpy.data.lights.new(lname, type="AREA")
        ldata.energy = energy
        ldata.shape = "RECTANGLE"
        ldata.size = sx
        ldata.size_y = sy
        ldata.color = col
        lobj = bpy.data.objects.new(lname, ldata)
        lobj.location = loc
        bpy.context.collection.objects.link(lobj)

    mats = {
        "yam_black": brc.make_mat("yam_black", (0.020, 0.020, 0.024, 1.0), 0.36, 0.28),
        "yam_finger": brc.make_mat("yam_finger", (0.018, 0.018, 0.020, 1.0), 0.50, 0.05),
        "yam_finger_matte": brc.make_mat("yam_finger_matte", (0.006, 0.006, 0.007, 1.0), 0.90, 0.0),
        "yam_silver": brc.make_mat("yam_silver", (0.70, 0.72, 0.74, 1.0), 0.26, 0.90),
        "birch": brc.make_mat("birch", (0.80, 0.62, 0.38, 1.0), 0.38, tex_stem="birch_wood", coat=0.10, tint=(0.82, 0.60, 0.36, 1.0)),
        "coke_red": brc.make_mat("coke_red", (1.0, 1.0, 1.0, 1.0), 0.24, 0.60, tex_stem="coke_red", coat=0.45),
        "sprite_green": brc.make_mat("sprite_green", (1.0, 1.0, 1.0, 1.0), 0.24, 0.60, tex_stem="sprite_green", coat=0.45),
        "itoen_pet": brc.make_mat("itoen_pet", (0.34, 0.52, 0.14, 1.0), 0.08, transmission=0.72, coat=0.7),
        "itoen_lbl": brc.make_mat("itoen_lbl", (1.0, 1.0, 1.0, 1.0), 0.42, tex_stem="itoen_tea"),
        "white_cap": brc.make_mat("white_cap", (0.92, 0.92, 0.90, 1.0), 0.30),
        "blue_bowl": brc.make_mat("blue_bowl", (0.04, 0.16, 0.30, 1.0), 0.25, coat=0.35),
        "peach_bowl": brc.make_mat("peach_bowl", (0.85, 0.26, 0.06, 1.0), 0.24, coat=0.35),
        "yellow_bowl": brc.make_mat("yellow_bowl", (0.85, 0.56, 0.12, 1.0), 0.25, coat=0.35),
        "pink_plate": brc.make_mat("pink_plate", (0.74, 0.34, 0.62, 1.0), 0.18, coat=0.55),
        "tan_cup": brc.make_mat("tan_cup", (0.76, 0.36, 0.20, 1.0), 0.38, coat=0.15),
        "green_cup": brc.make_mat("green_cup", (0.14, 0.52, 0.22, 1.0), 0.32, coat=0.25),
        "coral_cup": brc.make_mat("coral_cup", (0.78, 0.12, 0.12, 1.0), 0.30, coat=0.25),
        "gray_box": brc.make_mat("gray_box", (0.62, 0.60, 0.56, 1.0), 0.42),
        "white_mouse": brc.make_mat("white_mouse", (0.88, 0.88, 0.86, 1.0), 0.28, coat=0.35),
        "black_mouse": brc.make_mat("black_mouse", (0.03, 0.03, 0.035, 1.0), 0.38, coat=0.20),
        "mouse_wheel": brc.make_mat("mouse_wheel", (0.025, 0.025, 0.028, 1.0), 0.68, metallic=0.05),
        "mouse_seam": brc.make_mat("mouse_seam", (0.32, 0.30, 0.28, 1.0), 0.70),
        "yellow_dino": brc.make_mat("yellow_dino", (0.95, 0.78, 0.16, 1.0), 0.88),
        "dino_belly": brc.make_mat("dino_belly", (0.98, 0.93, 0.72, 1.0), 0.88),
        "dino_eye": brc.make_mat("dino_eye", (0.015, 0.015, 0.018, 1.0), 0.12, coat=0.8),
        "brown_egg": brc.make_mat("brown_egg", (0.68, 0.42, 0.26, 1.0), 0.45),
        "grey_cloth": brc.make_mat("grey_cloth", (0.28, 0.29, 0.31, 1.0), 0.92),
        "wall": brc.make_mat("wall", (0.11, 0.115, 0.125, 1.0), 0.90),
        "floor": brc.make_mat("floor", (0.09, 0.09, 0.095, 1.0), 0.88),
        "grommet": brc.make_mat("grommet", (0.012, 0.012, 0.012, 1.0), 0.70),
        "slot": brc.make_mat("slot", (0.24, 0.17, 0.11, 1.0), 0.80),
        "cardboard": brc.make_mat("cardboard", (0.55, 0.42, 0.28, 1.0), 0.85),
    }

    table_obj = brc.add_box("table_top", (0.45, 0.0, -0.021), (1.10, 1.40, 0.04), mats["birch"])
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.cube_project(cube_size=1.0)
    bpy.ops.object.mode_set(mode="OBJECT")
    table_obj.is_shadow_catcher = False

    # Neutral studio / office backdrop visible in all 3 cameras (no plate.png!)
    brc.add_box("floor", (0.8, 0.0, -0.76), (6.0, 6.0, 0.02), mats["floor"])
    brc.add_box("wall_back", (2.4, 0.0, 0.75), (0.1, 6.4, 3.2), mats["wall"])
    brc.add_box("desk_back_lip", (0.98, 0.0, 0.04), (0.02, 1.40, 0.08), mats["cardboard"])
    for gx in [0.42, 0.60]:
        bpy.ops.mesh.primitive_cylinder_add(radius=0.026, depth=0.001, location=(gx, 0.0, -0.0004))
        g_o = bpy.context.active_object
        g_o.name = f"grommet_{gx}"
        g_o.data.materials.append(mats["grommet"])
        brc.add_box(f"slot_{gx}", (gx, 0.0, -0.0005), (0.008, 0.36, 0.0008), mats["slot"])

    animated_geoms: dict[str, bpy.types.Object] = {}
    finger_bodies: dict[str, list[tuple[bpy.types.Object, float]]] = {}
    for prefix in ["follower_l_", "follower_r_"]:
        for stem in ["base_link", "link_1", "link_2", "link_3", "link_4", "link_5", "link_6"]:
            gname = f"{prefix}{stem}_vis"
            if stem == "link_6":
                bpy.ops.wm.obj_import(filepath=str(brc.MESH_DIR / ("link_6_housing_vis_i2rt.obj" if I2RT_BODY else "link_6_housing_vis.obj")),
                                     forward_axis="Y", up_axis="Z")
            else:
                bpy.ops.wm.stl_import(filepath=str(brc.STL_DIR / f"{stem}_visual.stl"))
            obj = bpy.context.selected_objects[0]
            obj.name = gname
            obj.rotation_mode = "QUATERNION"
            obj.data.materials.clear()
            obj.data.materials.append(mats["yam_black"])
            animated_geoms[gname] = obj
        wname = f"{prefix}wrist_cam_housing_vis"
        bpy.ops.wm.obj_import(filepath=str(brc.MESH_DIR / "wrist_cam_heatsink_vis.obj"), forward_axis="Y", up_axis="Z")
        obj = bpy.context.selected_objects[0]
        obj.name = wname
        obj.rotation_mode = "QUATERNION"
        obj.data.materials.clear()
        obj.data.materials.append(mats["yam_silver"])
        animated_geoms[wname] = obj
        for b_fname, mesh_f in [
            (f"{prefix}left_finger", "openyam_finger_l_vis.obj"),
            (f"{prefix}right_finger", "openyam_finger_r_vis.obj"),
        ]:
            # OPENYAM_FINGERS=real: triangular fins rebuilt from real wrist-camera outlines (offview/fingerfit, 2026-12-01),
            # matte black like the real fingers. Unset: the original fins (thin-membered frame), unchanged.
            if REAL_FINGERS:
                mesh_f = mesh_f.replace("_vis.obj", f"_vis_{FINGER_TAG}.obj")
            bpy.ops.wm.obj_import(filepath=str(brc.MESH_DIR / mesh_f), forward_axis="Y", up_axis="Z")
            obj = bpy.context.selected_objects[0]
            obj.name = f"{b_fname}_tri"
            obj.rotation_mode = "QUATERNION"
            obj.data.materials.clear()
            obj.data.materials.append(mats["yam_finger_matte" if REAL_FINGERS else "yam_finger"])
            finger_bodies.setdefault(b_fname, []).append((obj, 0.0))
        if I2RT_BODY:
            # rack carriages: posed with their finger body (finger_bodies), registered under a geom-like name only so the
            # wrist renders can hide them on their own arm (they are not MuJoCo geoms, so the geom posing skips them)
            for b_fname, s_ in [(f"{prefix}left_finger", "l"), (f"{prefix}right_finger", "r")]:
                bpy.ops.wm.obj_import(filepath=str(brc.MESH_DIR / f"openyam_carriage_{s_}_vis_i2rt.obj"), forward_axis="Y", up_axis="Z")
                obj = bpy.context.selected_objects[0]
                obj.name = f"{prefix}carriage_{s_}_vis"
                obj.rotation_mode = "QUATERNION"
                obj.data.materials.clear()
                obj.data.materials.append(mats["yam_black"])
                animated_geoms[obj.name] = obj
                finger_bodies.setdefault(b_fname, []).append((obj, 0.0))

    cdata = bpy.data.cameras.new("cam")
    cdata.lens_unit = "FOV"
    cdata.sensor_fit = "VERTICAL"
    cdata.clip_start = 0.012
    cobj = bpy.data.objects.new("cam", cdata)
    cobj.rotation_mode = "QUATERNION"
    bpy.context.collection.objects.link(cobj)
    scene.camera = cobj
    # OPENYAM_BACKDROP=real (default since 2026-12-07): the real lab photo beyond the table line x=0.80 (backdrop_real.py)
    backdrop = backdrop_real.make(scene)
    return scene, mats, animated_geoms, finger_bodies, cdata, cobj, backdrop


def main() -> None:
    port, samples, device, use_denoise = parse_args()
    scene, mats, animated_geoms, finger_bodies, cdata, cobj, backdrop = setup_base_scene(
        samples, device=device, use_denoise=use_denoise
    )
    ep_prop_objs: list[bpy.types.Object] = []
    ep_bodies: dict[str, list[tuple[bpy.types.Object, float]]] = {}

    tmp_root = Path(f"/dev/shm/cycles_srv_v2_{port}")
    tmp_root.mkdir(parents=True, exist_ok=True)
    chest_path = str(tmp_root / "chest.png")
    chest_rgba_path = str(tmp_root / "chest_rgba.png")
    wl_path = str(tmp_root / "wl.png")
    wr_path = str(tmp_root / "wr.png")

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(4)
    print(f"CYCLES_V2_DAEMON_READY port={port} samples={samples} device={device} denoise={use_denoise}", flush=True)

    cam_shifts: dict[str, tuple[float, float]] = {}
    running = True
    while running:
        conn, _ = srv.accept()
        try:
            while running:
                head = recvall(conn, 4)
                if head is None:
                    break
                (ln,) = struct.unpack(">I", head)
                raw = recvall(conn, ln)
                if raw is None:
                    break
                req = pickle.loads(raw)
                op = req.get("op")
                if op == "quit":
                    rep = {"ok": True}
                    running = False
                elif op == "load_scene":
                    for obj in ep_prop_objs:
                        bpy.data.objects.remove(obj, do_unlink=True)
                    ep_prop_objs.clear()
                    ep_bodies.clear()
                    cam_shifts.clear()
                    for cname, intr in (req.get("cam_intrinsics") or {}).items():
                        cx = float(intr.get("cx", 640.0))
                        cy = float(intr.get("cy", 360.0))
                        cam_shifts[cname] = (-(cx - 640.0) / 1280.0, (cy - 360.0) / 1280.0)
                    tb = req.get("tabletop")
                    tbl = bpy.data.objects.get("table_top")
                    g0, s0 = bpy.data.objects.get("grommet_0.42"), bpy.data.objects.get("slot_0.42")
                    g1, s1 = bpy.data.objects.get("grommet_0.6"), bpy.data.objects.get("slot_0.6")
                    if tb:
                        zt = float(tb.get("z_table_m", -0.001))
                        if tbl is not None:
                            tbl.location.z = zt - 0.020
                        if backdrop is not None:
                            backdrop.set_table_z(zt)
                        fg = tb.get("front_grommet_world_m", [0.60, 0.0, zt])
                        fgx, fgy = float(fg[0]), float(fg[1])
                        bg = tb.get("back_grommet_world_m")
                        bgx, bgy = (float(bg[0]), float(bg[1])) if bg else (float(tb.get("back_grommet_x_m", 0.66)), fgy)
                        if g0 is not None: g0.location = Vector((bgx, bgy, zt + 0.0006))
                        if s0 is not None: s0.location = Vector((bgx, bgy, zt + 0.0005))
                        if g1 is not None: g1.location = Vector((fgx, fgy, zt + 0.0006))
                        if s1 is not None: s1.location = Vector((fgx, fgy, zt + 0.0005))
                    else:
                        if tbl is not None: tbl.location.z = -0.021
                        if backdrop is not None: backdrop.set_table_z(-0.001)
                        if g0 is not None: g0.location = Vector((0.42, 0.0, -0.0004))
                        if s0 is not None: s0.location = Vector((0.42, 0.0, -0.0005))
                        if g1 is not None: g1.location = Vector((0.60, 0.0, -0.0004))
                        if s1 is not None: s1.location = Vector((0.60, 0.0, -0.0005))
                    for oname, ocfg in req["objects"].items():
                        sp_map = bwa.spawn_any_object(oname, ocfg, mats)
                        for bkey, lst in sp_map.items():
                            ep_bodies.setdefault(bkey, []).extend(lst)
                            for o, _ in lst:
                                ep_prop_objs.append(o)
                    rep = {"ok": True, "num_objects": len(ep_prop_objs)}
                elif op == "render":
                    fr = req["frame"]
                    r_wh = req.get("render_wh") or [480, 270]
                    scene.render.resolution_x = int(r_wh[0])
                    scene.render.resolution_y = int(r_wh[1])
                    for gname, obj in animated_geoms.items():
                        if gname in fr["geoms"]:
                            g = fr["geoms"][gname]
                            obj.location = Vector(g["pos"])
                            obj.rotation_quaternion = Quaternion(g["quat_wxyz"])
                    for bdict in (finger_bodies, ep_bodies):
                        for bname, lst in bdict.items():
                            if bname not in fr["bodies"]:
                                continue
                            b = fr["bodies"][bname]
                            q_base = Quaternion(b["quat_wxyz"])
                            for obj, yaw in lst:
                                obj.location = Vector(b["pos"])
                                obj.rotation_quaternion = (
                                    q_base @ Euler((0.0, 0.0, math.radians(yaw))).to_quaternion() if abs(yaw) > 1e-3 else q_base
                                )

                    # 1) cam_chest (Pure 3D Cycles RGB — zero plate.png!)
                    scene.view_settings.exposure = -0.85
                    for side_p in ("follower_l_", "follower_r_"):
                        for suffix in OWN_WRIST_HIDDEN:
                            oh = animated_geoms.get(f"{side_p}{suffix}")
                            if oh:
                                oh.hide_render = False
                    c = fr["cameras"]["cam_chest"]
                    cdata.angle = math.radians(c["fovy"])
                    if "cx" in c and "cy" in c:
                        cdata.shift_x = -(float(c["cx"]) - 640.0) / 1280.0
                        cdata.shift_y = (float(c["cy"]) - 360.0) / 1280.0
                    else:
                        cdata.shift_x, cdata.shift_y = cam_shifts.get("cam_chest", (0.0, 0.0))
                    cobj.location = Vector(c["pos"])
                    cobj.rotation_quaternion = Quaternion(c["quat_wxyz"])
                    if backdrop is not None and backdrop.begin("cam_chest", c["pos"], c["quat_wxyz"], scene.view_settings.exposure):
                        scene.render.filepath = chest_rgba_path
                        bpy.ops.render.render(write_still=True)
                        backdrop.end(chest_rgba_path, chest_path)
                    else:
                        scene.render.filepath = chest_path
                        bpy.ops.render.render(write_still=True)

                    # 2) cam_wrist_l & cam_wrist_r
                    scene.view_settings.exposure = -1.00
                    for cname, outp in [("cam_wrist_l", wl_path), ("cam_wrist_r", wr_path)]:
                        for side_p, cam_match in [("follower_l_", "cam_wrist_l"), ("follower_r_", "cam_wrist_r")]:
                            hide = (cname == cam_match)
                            for suffix in OWN_WRIST_HIDDEN:
                                oh = animated_geoms.get(f"{side_p}{suffix}")
                                if oh:
                                    oh.hide_render = hide
                        cw = fr["cameras"][cname]
                        cdata.angle = math.radians(cw["fovy"])
                        if "cx" in cw and "cy" in cw:
                            cdata.shift_x = -(float(cw["cx"]) - 640.0) / 1280.0
                            cdata.shift_y = (float(cw["cy"]) - 360.0) / 1280.0
                        else:
                            cdata.shift_x, cdata.shift_y = cam_shifts.get(cname, (0.0, 0.0))
                        cobj.location = Vector(cw["pos"])
                        cobj.rotation_quaternion = Quaternion(cw["quat_wxyz"])
                        if backdrop is not None:
                            backdrop.begin(cname, cw["pos"], cw["quat_wxyz"], scene.view_settings.exposure)
                        scene.render.filepath = outp
                        bpy.ops.render.render(write_still=True)

                    rep = {"ok": True, "chest_path": chest_path, "wl_path": wl_path, "wr_path": wr_path}
                    if req.get("return_bytes"):
                        rep["chest_png"] = Path(chest_path).read_bytes()
                        rep["wl_png"] = Path(wl_path).read_bytes()
                        rep["wr_png"] = Path(wr_path).read_bytes()
                else:
                    rep = {"ok": False, "error": f"unknown op {op}"}
                blob = pickle.dumps(rep, protocol=4)
                conn.sendall(struct.pack(">I", len(blob)) + blob)
        except Exception as e:
            blob = pickle.dumps({"ok": False, "error": repr(e)}, protocol=4)
            try:
                conn.sendall(struct.pack(">I", len(blob)) + blob)
            except Exception:
                pass
        finally:
            conn.close()
    srv.close()


if __name__ == "__main__":
    main()
