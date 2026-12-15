"""8-GPU Parallel Blender Cycles (OPTIX/CUDA) Real-BG + Shadow Catcher Worker for all 120 OpenYAM episodes.

Usage (spawn 8 workers in parallel, 1 per RTX PRO 6000 GPU):
  CUDA_VISIBLE_DEVICES=0 blender --background --python blender_worker_all.py -- --worker-id 0 --num-workers 8
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import bpy
from mathutils import Euler, Quaternion, Vector

sys.path.insert(0, "/data/ziqiao/openyam_mujoco")
import blender_batch_render_cases as brc


ROOT = Path("/data/ziqiao/openyam_mujoco")
BATCH_OUT = ROOT / "all_reconstructions"


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    wid, nworkers = 0, 1
    for i, a in enumerate(argv):
        if a == "--worker-id" and i + 1 < len(argv):
            wid = int(argv[i + 1])
        elif a == "--num-workers" and i + 1 < len(argv):
            nworkers = int(argv[i + 1])
    return wid, nworkers


def configure_gpu(scene):
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dev_type in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dev_type
            prefs.get_devices()
            gpu_devs = [d for d in prefs.devices if d.type != "CPU"]
            if gpu_devs:
                for d in prefs.devices:
                    d.use = (d.type != "CPU")
                scene.cycles.device = "GPU"
                print(f"CYCLES_DEVICE={dev_type} ({len(gpu_devs)} GPU enabled)")
                return
        except Exception:
            pass
    scene.cycles.device = "CPU"
    print("CYCLES_DEVICE=CPU (fallback)")


# Fruit of the real head photo (OPENYAM_FRUIT, 2026-12-08). Colours tuned against head_live_0140.jpg renders (the
# apple's own tuning is baked into its texture by docker/v23b_fruit/build/build_fruit_assets.py).
APPLE_TINT = (1.0, 1.0, 1.0, 1.0)
TOMATO_SKIN_RGBA = (0.45, 0.035, 0.030, 1.0)
TOMATO_CALYX_RGBA = (0.045, 0.085, 0.020, 1.0)


def _fruit_apple_mat():
    mat = brc.make_mat("genie_apple", (1.0, 1.0, 1.0, 1.0), 0.40, 0.0, tex_stem="genie_apple", coat=0.25,
                       tint=APPLE_TINT if APPLE_TINT != (1.0, 1.0, 1.0, 1.0) else None)
    nt = mat.node_tree
    p = brc.TEX_DIR / "genie_apple_normal.png"
    if p.exists():
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(str(p))
        t.image.colorspace_settings.name = "Non-Color"
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 0.6
        nt.links.new(t.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], nt.nodes["Principled BSDF"].inputs["Normal"])
    return mat


def spawn_any_object(bname: str, ocfg: dict, mats: dict) -> dict[str, list[tuple[bpy.types.Object, float]]]:
    """Return mapping of MuJoCo body_name -> list of (blender_obj, yaw_deg).
    For itoen_bottle, binds itoen_cap_vis.obj independently to the articulated '{bname}_cap' body!
    """
    kind = ocfg["kind"]
    mat_key = ocfg["mat"]
    if kind == "itoen_bottle":
        res: dict[str, list[tuple[bpy.types.Object, float]]] = {bname: [], f"{bname}_cap": []}
        for fname, mkey, yaw, target_b in [
            ("itoen_bottle_vis.obj", "itoen_pet", 90.0, bname),
            ("itoen_label_vis.obj", "itoen_lbl", 90.0, bname),
            ("itoen_cap_vis.obj", "white_cap", 0.0, f"{bname}_cap"),
        ]:
            bpy.ops.wm.obj_import(filepath=str(brc.MESH_DIR / fname), forward_axis="Y", up_axis="Z")
            obj = bpy.context.selected_objects[0]
            obj.name = f"{bname}_{fname}"
            if target_b == f"{bname}_cap":
                # itoen_cap_vis.obj vertices are at z=0.178..0.198; shift mesh origin down by 0.178 to match cap body!
                for v in obj.data.vertices:
                    v.co.z -= 0.178
                obj.data.update()
            obj.rotation_mode = "QUATERNION"
            obj.data.materials.clear()
            obj.data.materials.append(mats[mkey])
            res[target_b].append((obj, yaw))
        return res
    if kind == "bowl":
        bpy.ops.wm.obj_import(filepath=str(brc.MESH_DIR / "kalas_bowl_vis.obj"), forward_axis="Y", up_axis="Z")
        obj = bpy.context.selected_objects[0]
        obj.name = bname
        obj.rotation_mode = "QUATERNION"
        obj.data.materials.clear()
        obj.data.materials.append(mats[mat_key])
        return {bname: [(obj, 0.0)]}
    if kind in ("sprite_can", "coke_can", "plate", "gray_box"):
        return {bname: brc.spawn_object_meshes(bname, ocfg, mats)}
    if kind == "cup":
        bpy.ops.wm.obj_import(filepath=str(brc.MESH_DIR / "kalas_cup_vis.obj"), forward_axis="Y", up_axis="Z")
        obj = bpy.context.selected_objects[0]
        obj.name = bname
        obj.rotation_mode = "QUATERNION"
        obj.data.materials.clear()
        obj.data.materials.append(mats[mat_key])
        return {bname: [(obj, 0.0)]}
    if kind == "plush_dino":
        parts = []
        for fname, mkey in [
            ("nai_loong_vis.obj", "yellow_dino"),
            ("nai_loong_belly_vis.obj", "dino_belly"),
            ("nai_loong_eyes_vis.obj", "dino_eye"),
        ]:
            bpy.ops.wm.obj_import(filepath=str(brc.MESH_DIR / fname), forward_axis="Y", up_axis="Z")
            obj = bpy.context.selected_objects[0]
            obj.name = f"{bname}_{fname}"
            obj.rotation_mode = "QUATERNION"
            obj.data.materials.clear()
            obj.data.materials.append(mats[mkey])
            parts.append((obj, 165.0))
        return {bname: parts}
    if kind == "mouse":
        # OPENYAM_MOUSE=v2 (default since 2026-12-08): the real mouse's plan view (prepare_and_replay_all._mouse_model)
        pre = "gpro_mouse_v2" if os.environ.get("OPENYAM_MOUSE", "v2").strip().lower() == "v2" else "gpro_mouse"
        parts = []
        for fname, mkey in [
            (f"{pre}_shell_vis.obj", mat_key),
            (f"{pre}_wheel_vis.obj", "mouse_wheel"),
            (f"{pre}_seams_vis.obj", "mouse_seam"),
        ]:
            bpy.ops.wm.obj_import(filepath=str(brc.MESH_DIR / fname), forward_axis="Y", up_axis="Z")
            obj = bpy.context.selected_objects[0]
            obj.name = f"{bname}_{fname}"
            obj.rotation_mode = "QUATERNION"
            obj.data.materials.clear()
            obj.data.materials.append(mats[mkey])
            parts.append((obj, 0.0))
        return {bname: parts}
    if kind == "egg":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, location=(0.0, 0.0, 0.030))
        obj = bpy.context.active_object
        obj.name = bname
        obj.scale = (0.022, 0.022, 0.030)
        bpy.ops.object.transform_apply(location=True, scale=True)
        obj.rotation_mode = "QUATERNION"
        obj.data.materials.append(mats[mat_key])
        return {bname: [(obj, 0.0)]}
    if kind == "apple":
        # GenieSim genie/apple (OPENYAM_FRUIT, eval_openyam_v2.FRUIT_OBJECTS): its own colour + normal maps
        mat = bpy.data.materials.get("genie_apple") or _fruit_apple_mat()
        bpy.ops.wm.obj_import(filepath=str(brc.MESH_DIR / "genie_apple_vis.obj"), forward_axis="Y", up_axis="Z")
        obj = bpy.context.selected_objects[0]
        obj.name = bname
        obj.rotation_mode = "QUATERNION"
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        for p in obj.data.polygons:
            p.use_smooth = True
        return {bname: [(obj, 0.0)]}
    if kind == "tomato":
        body_mat = bpy.data.materials.get("tomato_skin") or brc.make_mat(
            "tomato_skin", TOMATO_SKIN_RGBA, 0.35, 0.0, coat=0.10)
        calyx_mat = bpy.data.materials.get("tomato_calyx") or brc.make_mat(
            "tomato_calyx", TOMATO_CALYX_RGBA, 0.60, 0.0)
        parts = []
        for fname, mat in (("tomato_body_vis.obj", body_mat), ("tomato_calyx_vis.obj", calyx_mat)):
            bpy.ops.wm.obj_import(filepath=str(brc.MESH_DIR / fname), forward_axis="Y", up_axis="Z")
            obj = bpy.context.selected_objects[0]
            obj.name = f"{bname}_{fname}"
            obj.rotation_mode = "QUATERNION"
            obj.data.materials.clear()
            obj.data.materials.append(mat)
            parts.append((obj, 0.0))
        return {bname: parts}
    if kind == "cloth":
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.010))
        obj = bpy.context.active_object
        obj.name = bname
        obj.scale = (0.22, 0.26, 0.020)
        bpy.ops.object.transform_apply(location=True, scale=True)
        obj.rotation_mode = "QUATERNION"
        obj.data.materials.append(mats[mat_key])
        return {bname: [(obj, 0.0)]}
    return {}


def main() -> None:
    wid, nworkers = parse_args()
    t0 = time.monotonic()

    manifest = json.loads((BATCH_OUT / "manifest.json").read_text(encoding="utf-8"))
    ok_eps = [m for m in manifest if m.get("status") == "ok"]
    my_eps = [m for i, m in enumerate(ok_eps) if i % nworkers == wid]
    print(f"[Worker {wid}/{nworkers}] Assigned {len(my_eps)} / {len(ok_eps)} episodes")
    if not my_eps:
        return

    first_sim = json.loads((BATCH_OUT / my_eps[0]["id"] / "sim_data.json").read_text(encoding="utf-8"))
    f0 = first_sim["frames"][0]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_gpu(scene)
    scene.cycles.samples = 14
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 480
    scene.render.resolution_y = 270
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -0.85

    world = bpy.data.worlds.new("OfficeHDRI")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    if brc.HDRI_PATH.exists():
        env = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(brc.HDRI_PATH))
        world.node_tree.links.new(env.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.35

    for lname, loc, energy, sx, sy, col in [
        ("OfficeLED_Main", (0.45, 0.05, 1.85), 200.0, 0.90, 0.45, (1.0, 0.91, 0.78)),
        ("OfficeLED_Fill", (0.20, -0.50, 1.50), 40.0, 0.80, 0.40, (0.95, 0.93, 0.90)),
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
        "yam_silver": brc.make_mat("yam_silver", (0.70, 0.72, 0.74, 1.0), 0.26, 0.90),
        "birch": brc.make_mat("birch", (0.80, 0.62, 0.38, 1.0), 0.38, tex_stem="birch_wood", coat=0.10, tint=(0.82, 0.60, 0.36, 1.0)),
        "coke_red": brc.make_mat("coke_red", (1.0, 1.0, 1.0, 1.0), 0.24, 0.60, tex_stem="coke_red", coat=0.45),
        "sprite_green": brc.make_mat("sprite_green", (1.0, 1.0, 1.0, 1.0), 0.24, 0.60, tex_stem="sprite_green", coat=0.45),
        "itoen_pet": brc.make_mat("itoen_pet", (0.34, 0.52, 0.14, 1.0), 0.08, transmission=0.72, coat=0.7),
        "itoen_lbl": brc.make_mat("itoen_lbl", (1.0, 1.0, 1.0, 1.0), 0.42, tex_stem="itoen_tea"),
        "white_cap": brc.make_mat("white_cap", (0.92, 0.92, 0.90, 1.0), 0.30),
        "blue_bowl": brc.make_mat("blue_bowl", (0.04, 0.16, 0.30, 1.0), 0.25, coat=0.35),
        "peach_bowl": brc.make_mat("peach_bowl", (0.78, 0.16, 0.12, 1.0), 0.24, coat=0.35),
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
        "wall": brc.make_mat("wall", (0.06, 0.065, 0.075, 1.0), 0.92),
        "floor": brc.make_mat("floor", (0.07, 0.07, 0.075, 1.0), 0.88),
        "grommet": brc.make_mat("grommet", (0.012, 0.012, 0.012, 1.0), 0.70),
        "slot": brc.make_mat("slot", (0.24, 0.17, 0.11, 1.0), 0.80),
    }

    # Tabletop (switched between is_shadow_catcher=True for cam_chest and False for cam_wrist!)
    table_obj = brc.add_box("table_top", (0.45, 0.0, -0.021), (1.10, 1.30, 0.04), mats["birch"])
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.cube_project(cube_size=1.0)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Wrist-only static desk grommets & dark room backdrop (hidden during cam_chest Shadow Catcher!)
    wrist_only_objs = []
    wrist_only_objs.append(brc.add_box("floor", (0.8, 0.0, -0.76), (6.0, 6.0, 0.02), mats["floor"]))
    wrist_only_objs.append(brc.add_box("wall_back", (2.6, 0.0, 0.75), (0.1, 6.4, 3.2), mats["wall"]))
    for gx in [0.42, 0.60]:
        bpy.ops.mesh.primitive_cylinder_add(radius=0.026, depth=0.001, location=(gx, 0.0, -0.0004))
        g_o = bpy.context.active_object
        g_o.data.materials.append(mats["grommet"])
        wrist_only_objs.append(g_o)
        wrist_only_objs.append(brc.add_box(f"slot_{gx}", (gx, 0.0, -0.0005), (0.008, 0.36, 0.0008), mats["slot"]))

    # Dual arms & fingers
    animated_geoms: dict[str, bpy.types.Object] = {}
    finger_bodies: dict[str, list[tuple[bpy.types.Object, float]]] = {}
    for prefix in ["follower_l_", "follower_r_"]:
        for stem in ["base_link", "link_1", "link_2", "link_3", "link_4", "link_5", "link_6"]:
            gname = f"{prefix}{stem}_vis"
            if gname in f0["geoms"]:
                if stem == "link_6":
                    bpy.ops.wm.obj_import(filepath=str(brc.MESH_DIR / "link_6_housing_vis.obj"), forward_axis="Y", up_axis="Z")
                else:
                    bpy.ops.wm.stl_import(filepath=str(brc.STL_DIR / f"{stem}_visual.stl"))
                obj = bpy.context.selected_objects[0]
                obj.name = gname
                obj.rotation_mode = "QUATERNION"
                obj.data.materials.clear()
                obj.data.materials.append(mats["yam_black"])
                animated_geoms[gname] = obj
        wname = f"{prefix}wrist_cam_housing_vis"
        if wname in f0["geoms"]:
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
            if b_fname in f0["bodies"]:
                bpy.ops.wm.obj_import(filepath=str(brc.MESH_DIR / mesh_f), forward_axis="Y", up_axis="Z")
                obj = bpy.context.selected_objects[0]
                obj.name = f"{b_fname}_tri"
                obj.rotation_mode = "QUATERNION"
                obj.data.materials.clear()
                obj.data.materials.append(mats["yam_finger"])
                finger_bodies.setdefault(b_fname, []).append((obj, 0.0))

    cdata = bpy.data.cameras.new("cam")
    cdata.lens_unit = "FOV"
    cdata.sensor_fit = "VERTICAL"
    cdata.clip_start = 0.012
    cobj = bpy.data.objects.new("cam", cdata)
    cobj.rotation_mode = "QUATERNION"
    bpy.context.collection.objects.link(cobj)
    scene.camera = cobj

    ep_prop_objs: list[bpy.types.Object] = []

    for ep_idx, meta in enumerate(my_eps):
        ep_id = meta["id"]
        ep_dir = BATCH_OUT / ep_id
        mp4_out = ep_dir / f"{ep_id}.mp4"
        if mp4_out.exists() and mp4_out.stat().st_size > 20000:
            continue

        for obj in ep_prop_objs:
            bpy.data.objects.remove(obj, do_unlink=True)
        ep_prop_objs.clear()

        sim = json.loads((ep_dir / "sim_data.json").read_text(encoding="utf-8"))
        frames = sim["frames"]
        aw = sim["active_wrist"]
        cfg = sim["config"]

        ep_bodies: dict[str, list[tuple[bpy.types.Object, float]]] = {}
        for oname, ocfg in cfg["objects"].items():
            sp_map = spawn_any_object(oname, ocfg, mats)
            for bkey, lst in sp_map.items():
                ep_bodies.setdefault(bkey, []).extend(lst)
                for o, _ in lst:
                    ep_prop_objs.append(o)

        sim_out = ep_dir / "sim_frames"
        sim_out.mkdir(exist_ok=True)

        for idx, fr in enumerate(frames):
            for gname, obj in animated_geoms.items():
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

            # 1) Render cam_chest with film_transparent + Shadow Catcher
            scene.render.film_transparent = True
            scene.render.image_settings.color_mode = "RGBA"
            scene.view_settings.exposure = -0.85
            table_obj.is_shadow_catcher = True
            for o in wrist_only_objs:
                o.hide_render = True
            for side_p in ("follower_l_", "follower_r_"):
                for suffix in ("wrist_cam_housing_vis", "link_6_vis", "link_5_vis"):
                    oh = animated_geoms.get(f"{side_p}{suffix}")
                    if oh:
                        oh.hide_render = False
            c = fr["cameras"]["cam_chest"]
            cdata.angle = math.radians(c["fovy"])
            cobj.location = Vector(c["pos"])
            cobj.rotation_quaternion = Quaternion(c["quat_wxyz"])
            scene.render.filepath = str(sim_out / f"chest_{idx:04d}.png")
            bpy.ops.render.render(write_still=True)

            # 2) Render active_wrist with full opaque birch wood + dark office backdrop
            scene.render.film_transparent = False
            scene.render.image_settings.color_mode = "RGB"
            scene.view_settings.exposure = -1.05
            table_obj.is_shadow_catcher = False
            for o in wrist_only_objs:
                o.hide_render = False
            for side_p, cam_match in [("follower_l_", "cam_wrist_l"), ("follower_r_", "cam_wrist_r")]:
                hide = (aw == cam_match)
                for suffix in ("wrist_cam_housing_vis", "link_6_vis", "link_5_vis"):
                    oh = animated_geoms.get(f"{side_p}{suffix}")
                    if oh:
                        oh.hide_render = hide
            c = fr["cameras"][aw]
            cdata.angle = math.radians(c["fovy"])
            cobj.location = Vector(c["pos"])
            cobj.rotation_quaternion = Quaternion(c["quat_wxyz"])
            scene.render.filepath = str(sim_out / f"wrist_{idx:04d}.png")
            bpy.ops.render.render(write_still=True)

        # Stitch & encode MP4 using venv python + ffmpeg
        subprocess.run(
            [
                "/data/ziqiao/openyam_mujoco/.venv/bin/python",
                "-c",
                f"""
import json, subprocess
from pathlib import Path
from PIL import Image, ImageDraw
ep_dir = Path({str(ep_dir)!r})
sim = json.loads((ep_dir / "sim_data.json").read_text())
W, H = 480, 270
plate = Image.open(ep_dir / "plate.png").convert("RGBA").resize((W, H), Image.Resampling.LANCZOS)
sdir = ep_dir / "stitched"
sdir.mkdir(exist_ok=True)
aw = sim["active_wrist"]
n = len(sim["frames"])
for i in range(n):
    rc = Image.open(ep_dir / "real_frames" / f"chest_{{i:04d}}.jpg").convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    rw = Image.open(ep_dir / "real_frames" / f"wrist_{{i:04d}}.jpg").convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    fg = Image.open(ep_dir / "sim_frames" / f"chest_{{i:04d}}.png").convert("RGBA").resize((W, H), Image.Resampling.LANCZOS)
    sc = Image.alpha_composite(plate, fg).convert("RGB")
    sw = Image.open(ep_dir / "sim_frames" / f"wrist_{{i:04d}}.png").convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    grid = Image.new("RGB", (W * 2, H * 2), (16, 16, 16))
    grid.paste(rc, (0, 0)); grid.paste(sc, (W, 0)); grid.paste(rw, (0, H)); grid.paste(sw, (W, H))
    d = ImageDraw.Draw(grid)
    t_s = sim["times_s"][i]
    lbl_r = sim.get("real_label", "")
    title = f"{{sim['model'][:20]}} | {{sim['instruction'][:34]}}"
    for x0, y0, txt, col in [
        (0, 0, f"REAL | {{title}} | t={{t_s:.1f}}s", (255, 240, 120)),
        (W, 0, f"SIM  | RealBG+Cycles | {{sim['sim_outcome']}} (lift {{sim['max_lift_cm']}}cm)", (120, 255, 180)),
        (0, H, f"REAL {{aw}} | label={{lbl_r}}", (255, 240, 120)),
        (W, H, f"SIM  {{aw}} | calibrated 56 deg", (120, 255, 180)),
    ]:
        d.rectangle([x0, y0, x0 + 440, y0 + 20], fill=(0, 0, 0))
        d.text((x0 + 5, y0 + 3), txt, fill=col)
    grid.save(sdir / f"f_{{i:04d}}.jpg", quality=90)
subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", "8", "-i", str(sdir / "f_%04d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(ep_dir / f"{{sim['id']}}.mp4")], check=True)
""",
            ],
            check=True,
        )
        print(f"[Worker {wid}] DONE {ep_idx + 1}/{len(my_eps)}: {ep_id} ({time.monotonic() - t0:.1f}s)")

    print(f"[Worker {wid}] ALL_DONE in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
