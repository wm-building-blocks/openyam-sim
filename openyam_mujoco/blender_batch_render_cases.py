"""Batch Blender 4.2.3 Cycles HDRI renderer for all 4 real OpenYAM episodes (cam_chest + active wrist).

Supports:
  - Per-episode calibrated tabletop objects, colors, grommets, and static props.
  - --check-only mode: renders only frame 0 of cam_chest for all 4 episodes (~5s total) for fast alignment check.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
import bpy
from mathutils import Euler, Quaternion, Vector


ROOT = Path("/data/ziqiao/openyam_mujoco")
STL_DIR = ROOT / "assets"
MESH_DIR = ROOT / "blender_assets" / "meshes"
TEX_DIR = ROOT / "blender_assets" / "textures"
HDRI_PATH = ROOT / "blender_assets" / "hdri" / "office.hdr"
# OPENYAM_COKE_MODEL: genie (default since 2026-12-07) = the GenieSim real_cola_can_v2 asset
# (agibot-world/GenieSimAssets objects/genie/cola: label sleeve with the 330 ml China Coca-Cola texture + aluminium can,
# 64.6 x 115.2 mm, built by genie_cola_20261207/build_genie_cola.py) | lathe = the old procedural soda_can_vis.obj.
# Only kind coke_can changes; sprite_can keeps the lathe can. The eval's can collision follows the same variable.
COKE_MODEL = os.environ.get("OPENYAM_COKE_MODEL", "genie").strip().lower()
EPISODES = ["111", "11111111", "22222", "3333333"]


def make_mat(
    name,
    rgba=(0.8, 0.8, 0.8, 1.0),
    roughness=0.45,
    metallic=0.0,
    tex_stem=None,
    transmission=0.0,
    coat=0.0,
    tint=None,
):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Coat Weight" in bsdf.inputs and coat > 0.0:
        bsdf.inputs["Coat Weight"].default_value = coat
    if transmission > 0.0:
        bsdf.inputs["Transmission Weight"].default_value = transmission
        bsdf.inputs["IOR"].default_value = 1.46
    if tex_stem is not None:
        for kind, inp, cs in [("basecolor", "Base Color", "sRGB"), ("roughness", "Roughness", "Non-Color")]:
            p = TEX_DIR / f"{tex_stem}_{kind}.png"
            if p.exists():
                t = nt.nodes.new("ShaderNodeTexImage")
                t.image = bpy.data.images.load(str(p))
                if cs != "sRGB":
                    t.image.colorspace_settings.name = cs
                if kind == "basecolor" and tint is not None:
                    mix = nt.nodes.new("ShaderNodeMix")
                    mix.data_type = "RGBA"
                    mix.blend_type = "MULTIPLY"
                    mix.inputs["Factor"].default_value = 1.0
                    mix.inputs[7].default_value = tint
                    nt.links.new(t.outputs["Color"], mix.inputs[6])
                    nt.links.new(mix.outputs[2], bsdf.inputs[inp])
                else:
                    nt.links.new(t.outputs["Color"], bsdf.inputs[inp])
    return mat


def add_box(name, loc, size_full, mat, rot_z_deg=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size_full
    obj.rotation_euler = Euler((0.0, 0.0, math.radians(rot_z_deg)))
    obj.data.materials.append(mat)
    return obj


def make_tapered_cup(name, mat):
    """Create a realistic tapered plastic cup (height 9.6 cm, bottom r=2.7 cm, top r=3.7 cm) with origin at base."""
    bpy.ops.mesh.primitive_cone_add(vertices=40, radius1=0.027, radius2=0.037, depth=0.096, location=(0.0, 0.0, 0.048))
    obj = bpy.context.active_object
    obj.name = name
    bpy.ops.object.transform_apply(location=True)
    obj.rotation_mode = "QUATERNION"
    obj.data.materials.append(mat)
    return obj


def spawn_object_meshes(bname: str, ocfg: dict, mats: dict) -> list[tuple[bpy.types.Object, float]]:
    kind = ocfg["kind"]
    mat_key = ocfg["mat"]
    out: list[tuple[bpy.types.Object, float]] = []

    if kind == "itoen_bottle":
        for fname, mkey, yaw in [
            ("itoen_bottle_vis.obj", "itoen_pet", 90.0),
            ("itoen_label_vis.obj", "itoen_lbl", 90.0),
            ("itoen_cap_vis.obj", "white_cap", 0.0),
        ]:
            bpy.ops.wm.obj_import(filepath=str(MESH_DIR / fname), forward_axis="Y", up_axis="Z")
            obj = bpy.context.selected_objects[0]
            obj.name = f"{bname}_{fname}"
            obj.rotation_mode = "QUATERNION"
            obj.data.materials.clear()
            obj.data.materials.append(mats[mkey])
            out.append((obj, yaw))
    elif kind == "coke_can" and COKE_MODEL == "genie":
        # same yaw (100 deg) and the same look values as coke_red; the label prints on the aluminium
        label_mat = bpy.data.materials.get("genie_cola_label") or make_mat(
            "genie_cola_label", (1.0, 1.0, 1.0, 1.0), 0.24, 0.60, tex_stem="genie_cola_label", coat=0.45)
        shell_mat = bpy.data.materials.get("genie_cola_shell") or make_mat(
            "genie_cola_shell", (0.70, 0.72, 0.74, 1.0), 0.26, 0.90)
        for fname, mat in (("genie_cola_label_vis.obj", label_mat), ("genie_cola_shell_vis.obj", shell_mat)):
            bpy.ops.wm.obj_import(filepath=str(MESH_DIR / fname), forward_axis="Y", up_axis="Z")
            obj = bpy.context.selected_objects[0]
            obj.name = f"{bname}_{fname}"
            obj.rotation_mode = "QUATERNION"
            obj.data.materials.clear()
            obj.data.materials.append(mat)
            out.append((obj, 100.0))
    elif kind in ("sprite_can", "coke_can"):
        bpy.ops.wm.obj_import(filepath=str(MESH_DIR / "soda_can_vis.obj"), forward_axis="Y", up_axis="Z")
        obj = bpy.context.selected_objects[0]
        obj.name = bname
        obj.rotation_mode = "QUATERNION"
        obj.data.materials.clear()
        obj.data.materials.append(mats[mat_key])
        out.append((obj, 100.0))
    elif kind == "bowl":
        bpy.ops.wm.obj_import(filepath=str(MESH_DIR / "yellow_bowl_vis.obj"), forward_axis="Y", up_axis="Z")
        obj = bpy.context.selected_objects[0]
        obj.name = bname
        obj.rotation_mode = "QUATERNION"
        obj.data.materials.clear()
        obj.data.materials.append(mats[mat_key])
        out.append((obj, 0.0))
    elif kind == "plate":
        bpy.ops.wm.obj_import(filepath=str(MESH_DIR / "pink_plate_vis.obj"), forward_axis="Y", up_axis="Z")
        obj = bpy.context.selected_objects[0]
        obj.name = bname
        obj.rotation_mode = "QUATERNION"
        obj.data.materials.clear()
        obj.data.materials.append(mats[mat_key])
        out.append((obj, 0.0))
    elif kind == "cup":
        obj = make_tapered_cup(bname, mats[mat_key])
        out.append((obj, 0.0))
    elif kind == "gray_box":
        bpy.ops.wm.obj_import(filepath=str(MESH_DIR / "gray_box_vis.obj"), forward_axis="Y", up_axis="Z")
        obj = bpy.context.selected_objects[0]
        obj.name = bname
        obj.rotation_mode = "QUATERNION"
        obj.data.materials.clear()
        obj.data.materials.append(mats[mat_key])
        out.append((obj, 0.0))
    return out


def main() -> None:
    check_only = "--check-only" in sys.argv
    t0 = time.monotonic()
    first_payload = json.loads((ROOT / "renders" / f"batch_ep_{EPISODES[0]}.json").read_text(encoding="utf-8"))
    f0 = first_payload["frames"][0]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12 if check_only else 14
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 480
    scene.render.resolution_y = 270
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -1.05

    world = bpy.data.worlds.new("OfficeHDRI")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes["Background"]
    if HDRI_PATH.exists():
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(HDRI_PATH))
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.25

    for lname, loc, energy, sx, sy, col in [
        ("OfficeLED_Main", (0.45, 0.0, 1.85), 185.0, 0.85, 0.38, (1.0, 0.89, 0.74)),
        ("OfficeLED_Back", (1.80, -0.30, 2.05), 22.0, 0.9, 0.45, (0.90, 0.88, 0.84)),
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
        "yam_black": make_mat("yam_black", (0.018, 0.018, 0.022, 1.0), 0.36, 0.28),
        "yam_finger": make_mat("yam_finger", (0.016, 0.016, 0.018, 1.0), 0.50, 0.05),
        "yam_silver": make_mat("yam_silver", (0.68, 0.70, 0.72, 1.0), 0.26, 0.90),
        "birch": make_mat(
            "birch",
            (0.80, 0.62, 0.38, 1.0),
            0.38,
            tex_stem="birch_wood",
            coat=0.10,
            tint=(0.82, 0.60, 0.36, 1.0),
        ),
        "bg_wood": make_mat("bg_wood", (0.28, 0.20, 0.13, 1.0), 0.55),
        "coke_red": make_mat("coke_red", (1.0, 1.0, 1.0, 1.0), 0.24, 0.60, tex_stem="coke_red", coat=0.45),
        "sprite_green": make_mat("sprite_green", (1.0, 1.0, 1.0, 1.0), 0.24, 0.60, tex_stem="sprite_green", coat=0.45),
        "itoen_pet": make_mat("itoen_pet", (0.34, 0.52, 0.14, 1.0), 0.08, transmission=0.72, coat=0.7),
        "itoen_lbl": make_mat("itoen_lbl", (1.0, 1.0, 1.0, 1.0), 0.42, tex_stem="itoen_tea"),
        "white_cap": make_mat("white_cap", (0.90, 0.90, 0.88, 1.0), 0.30),
        "blue_bowl": make_mat("blue_bowl", (0.04, 0.16, 0.30, 1.0), 0.25, coat=0.35),
        "peach_bowl": make_mat("peach_bowl", (0.78, 0.16, 0.12, 1.0), 0.24, coat=0.35),
        "yellow_bowl": make_mat("yellow_bowl", (0.85, 0.56, 0.12, 1.0), 0.25, coat=0.35),
        "pink_plate": make_mat("pink_plate", (0.74, 0.34, 0.62, 1.0), 0.18, coat=0.55),
        "tan_cup": make_mat("tan_cup", (0.72, 0.34, 0.18, 1.0), 0.32, coat=0.25),
        "coral_cup": make_mat("coral_cup", (0.78, 0.12, 0.12, 1.0), 0.30, coat=0.25),
        "gray_box": make_mat("gray_box", (0.62, 0.60, 0.56, 1.0), 0.42),
        "wall": make_mat("wall", (0.06, 0.065, 0.075, 1.0), 0.92),
        "floor": make_mat("floor", (0.07, 0.07, 0.075, 1.0), 0.88),
        "frame": make_mat("frame", (0.015, 0.015, 0.018, 1.0), 0.32, 0.55),
        "glass": make_mat("glass", (0.18, 0.22, 0.24, 1.0), 0.05, transmission=0.65),
        "chair": make_mat("chair", (0.015, 0.015, 0.018, 1.0), 0.82),
        "cardboard": make_mat("cardboard", (0.30, 0.21, 0.13, 1.0), 0.88),
        "paper": make_mat("paper", (0.80, 0.80, 0.78, 1.0), 0.85),
        "grommet": make_mat("grommet", (0.012, 0.012, 0.012, 1.0), 0.70),
        "slot": make_mat("slot", (0.24, 0.17, 0.11, 1.0), 0.80),
    }

    # Static office & 29 cm rail
    add_box("floor", (0.8, 0.0, -0.76), (6.0, 6.0, 0.02), mats["floor"])
    add_box("wall_back", (2.6, 0.0, 0.75), (0.1, 6.4, 3.2), mats["wall"])
    add_box("wall_left", (1.2, 2.2, 0.75), (4.0, 0.1, 3.2), mats["wall"])
    for px in [0.95, 1.75, 2.55]:
        add_box(f"mullion_{px}", (px, -1.35, 0.55), (0.06, 0.06, 2.6), mats["frame"])
    add_box("glass_pane", (1.75, -1.35, 0.55), (1.9, 0.015, 2.5), mats["glass"])
    add_box("bg_desk", (1.85, 0.25, -0.05), (0.84, 1.7, 0.04), mats["bg_wood"])
    add_box("bg_chair_back", (1.38, -0.02, 0.16), (0.06, 0.52, 0.56), mats["chair"])
    add_box("bg_chair_right", (1.42, -0.78, 0.14), (0.06, 0.48, 0.54), mats["chair"], rot_z_deg=25.0)
    add_box("bg_partition", (1.65, 0.80, 0.35), (0.04, 1.2, 1.4), mats["wall"])
    add_box("bg_cardboard", (1.05, 0.04, 0.12), (0.024, 0.36, 0.36), mats["cardboard"])
    add_box("mount_rail", (0.0, 0.0, 0.0225), (0.09, 0.68, 0.045), mats["frame"])
    add_box("cam_post", (0.0, 0.0, 0.24), (0.03, 0.03, 0.40), mats["frame"])
    add_box("table_top", (0.45, 0.0, -0.021), (1.10, 1.30, 0.04), mats["birch"])
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.cube_project(cube_size=1.0)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Desk grommets at true x = 0.42 and x = 0.60
    for gx in [0.42, 0.60]:
        bpy.ops.mesh.primitive_cylinder_add(radius=0.026, depth=0.001, location=(gx, 0.0, -0.0004))
        bpy.context.active_object.data.materials.append(mats["grommet"])
        add_box(f"slot_{gx}", (gx, 0.0, -0.0005), (0.008, 0.36, 0.0008), mats["slot"])

    # Movable static props (repositioned/hidden per episode)
    paper_obj = add_box("paper_stack", (0.70, -0.32, 0.001), (0.21, 0.296, 0.004), mats["paper"], rot_z_deg=-12.0)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, location=(0.72, 0.02, 0.015))
    wmouse_obj = bpy.context.active_object
    wmouse_obj.name = "white_mouse"
    wmouse_obj.scale = (0.048, 0.030, 0.018)
    wmouse_obj.data.materials.append(mats["paper"])
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, location=(0.73, -0.10, 0.015))
    bmouse_obj = bpy.context.active_object
    bmouse_obj.name = "black_mouse"
    bmouse_obj.scale = (0.048, 0.030, 0.018)
    bmouse_obj.data.materials.append(mats["chair"])

    # Arm geoms & fingers (shared across all episodes)
    animated_geoms: dict[str, bpy.types.Object] = {}
    finger_bodies: dict[str, list[tuple[bpy.types.Object, float]]] = {}
    for prefix in ["follower_l_", "follower_r_"]:
        for stem in ["base_link", "link_1", "link_2", "link_3", "link_4", "link_5", "link_6"]:
            gname = f"{prefix}{stem}_vis"
            if gname in f0["geoms"]:
                if stem == "link_6":
                    bpy.ops.wm.obj_import(filepath=str(MESH_DIR / "link_6_housing_vis.obj"), forward_axis="Y", up_axis="Z")
                else:
                    bpy.ops.wm.stl_import(filepath=str(STL_DIR / f"{stem}_visual.stl"))
                obj = bpy.context.selected_objects[0]
                obj.name = gname
                obj.rotation_mode = "QUATERNION"
                obj.data.materials.clear()
                obj.data.materials.append(mats["yam_black"])
                animated_geoms[gname] = obj
        wname = f"{prefix}wrist_cam_housing_vis"
        if wname in f0["geoms"]:
            bpy.ops.wm.obj_import(filepath=str(MESH_DIR / "wrist_cam_heatsink_vis.obj"), forward_axis="Y", up_axis="Z")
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
                bpy.ops.wm.obj_import(filepath=str(MESH_DIR / mesh_f), forward_axis="Y", up_axis="Z")
                obj = bpy.context.selected_objects[0]
                obj.name = f"{b_fname}_tri"
                obj.rotation_mode = "QUATERNION"
                obj.data.materials.clear()
                obj.data.materials.append(mats["yam_finger"])
                finger_bodies.setdefault(b_fname, []).append((obj, 0.0))

    cams: dict[str, bpy.types.Object] = {}
    for cname in ["cam_chest", "cam_wrist_l", "cam_wrist_r"]:
        cdata = bpy.data.cameras.new(cname)
        cdata.lens_unit = "FOV"
        cdata.sensor_fit = "VERTICAL"
        cdata.angle = math.radians(f0["cameras"][cname]["fovy"])
        cdata.clip_start = 0.015
        cobj = bpy.data.objects.new(cname, cdata)
        cobj.rotation_mode = "QUATERNION"
        bpy.context.collection.objects.link(cobj)
        cams[cname] = cobj

    ep_prop_objs: list[bpy.types.Object] = []

    for ep in EPISODES:
        # Remove previous episode's tabletop object meshes
        for obj in ep_prop_objs:
            bpy.data.objects.remove(obj, do_unlink=True)
        ep_prop_objs.clear()

        payload = json.loads((ROOT / "renders" / f"batch_ep_{ep}.json").read_text(encoding="utf-8"))
        frames = payload["frames"]
        active_wrist = payload["active_wrist"]
        cfg = payload["config"]

        # Position or hide static props for this episode
        sprops = cfg.get("static_props", {})
        for pobj, key in [(wmouse_obj, "white_mouse"), (bmouse_obj, "black_mouse"), (paper_obj, "paper_stack")]:
            loc = sprops.get(key)
            if loc is None:
                pobj.hide_render = True
            else:
                pobj.hide_render = False
                pobj.location = Vector(loc)

        # Spawn this episode's tabletop objects
        ep_bodies: dict[str, list[tuple[bpy.types.Object, float]]] = {}
        for oname, ocfg in cfg["objects"].items():
            spawned = spawn_object_meshes(oname, ocfg, mats)
            ep_bodies[oname] = spawned
            for o, _ in spawned:
                ep_prop_objs.append(o)

        out_dir = ROOT / "renders" / f"batch_sim_{ep}_aligned"
        out_dir.mkdir(parents=True, exist_ok=True)

        render_frames = frames[:1] if check_only else frames
        render_cams = ["cam_chest"] if check_only else ["cam_chest", active_wrist]

        for idx, fr in enumerate(render_frames):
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
            for cname in render_cams:
                # Hide own wrist heatsink and link_6/link_5 housing when rendering from that own wrist camera
                for side_p, cam_match in [("follower_l_", "cam_wrist_l"), ("follower_r_", "cam_wrist_r")]:
                    hide = (cname == cam_match)
                    for suffix in ["wrist_cam_housing_vis", "link_6_vis", "link_5_vis"]:
                        obj_h = animated_geoms.get(f"{side_p}{suffix}")
                        if obj_h:
                            obj_h.hide_render = hide

                c = fr["cameras"][cname]
                cobj = cams[cname]
                cobj.location = Vector(c["pos"])
                cobj.rotation_quaternion = Quaternion(c["quat_wxyz"])
                scene.camera = cobj
                scene.render.filepath = str(out_dir / f"{cname}_{idx:04d}.png")
                bpy.ops.render.render(write_still=True)

        print(f"BATCH_RENDER_EP_OK ep={ep} ({len(render_frames)} frames, check_only={check_only})")

    print(f"BATCH_ALL_OK in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
