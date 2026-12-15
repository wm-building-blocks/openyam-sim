"""Real-lab backdrop for the Cycles render service (2026-12-07).

OPENYAM_BACKDROP=real (default): beyond the table line x = OPENYAM_BACKDROP_X (0.80 m, just behind the sim's work area,
the farthest object spawns at x ~0.55 m) the cameras see the real lab instead of the dark wall:
  * A camera-only plane stands on the table at x = BACKDROP_X and shows the photo (plate.png, the real head camera's raw
    1280x720 pixels) projected from the pose where the real head camera took it (plate.json cam_pos / cam_quat_wxyz), as
    emission pre-compensated for the renderer's AgX tone mapping (plate_emis.npy, make_backdrop_emission.py; the
    strength follows each camera's exposure). Every camera (head and both wrists) sees it this way.
  * cam_chest when the sim head camera IS the real one (same pose within 1 mm / 0.05 deg): the plane is a Holdout instead,
    the frame is rendered with a transparent film and the photo pixels are put behind it, so the background is exactly
    the real image (arms and objects in front of the plane still occlude it).
  * The lowest 2 cm of the plane fade into the sim table, so the seam is soft.
The plane is invisible to every non-camera ray, so the lighting, shadows and reflections of the scene are unchanged.
OPENYAM_BACKDROP=none -> exactly the previous renderer (dark wall). Assets: blender_assets/backdrop/ (plate.png, plate.json,
plate_emis.npy), built by docker/v23b_backdrop/build/make_backdrop_plate.py from real head-camera photos.
"""
from __future__ import annotations

import json
import math
import os
import struct
import zlib
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

MODE = os.environ.get("OPENYAM_BACKDROP", "real").strip().lower()
ENABLED = MODE not in ("", "none", "off", "0", "dark")
CUT_X = float(os.environ.get("OPENYAM_BACKDROP_X", "0.80"))
CHEST_MODE = os.environ.get("OPENYAM_BACKDROP_CHEST", "auto").strip().lower()  # auto | project (test: never composite)
# OPENYAM_FRUIT=real (default since 2026-12-08; eval_openyam_v2 puts the photo's apple + tomato in front of the line as
# 3D objects): plate from blender_assets/backdrop_fruit, where only those two are inpainted and the peach behind them
# stays. OPENYAM_FRUIT=none: blender_assets/backdrop (apple, tomato and peach inpainted), as in the labbg image.
FRUIT = os.environ.get("OPENYAM_FRUIT", "real").strip().lower()
ASSET_DIR = Path(os.environ.get("OPENYAM_BACKDROP_DIR", str(
    Path(__file__).resolve().parent / "blender_assets" / ("backdrop_fruit" if FRUIT == "real" else "backdrop"))))
FEATHER_M = 0.02
HEIGHT_M = 2.5
HALF_WIDTH_M = 3.0


def _area_matrix(n_out: int, n_in: int) -> np.ndarray:
    """Box-filter (area) resampling weights, like cv2.INTER_AREA."""
    m = np.zeros((n_out, n_in), np.float32)
    s = n_in / n_out
    for i in range(n_out):
        a, b = i * s, (i + 1) * s
        for j in range(int(np.floor(a)), min(int(np.ceil(b)), n_in)):
            m[i, j] = min(b, j + 1) - max(a, j)
        m[i] /= m[i].sum()
    return m


def write_png_rgb(path: str, rgb_u8: np.ndarray) -> None:
    h, w, _ = rgb_u8.shape
    raw = b"".join(b"\x00" + rgb_u8[y].tobytes() for y in range(h))

    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(png)
    os.replace(tmp, path)


def _read_pixels(path: str) -> np.ndarray:
    """PNG -> float HxWxC array, top row first, the file's own (display) values."""
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[::-1]


class Backdrop:
    def __init__(self, scene) -> None:
        self.scene = scene
        meta = json.loads((ASSET_DIR / "plate.json").read_text())
        self.W, self.H = int(meta["W"]), int(meta["H"])
        fx, fy, cx, cy = (float(meta[k]) for k in ("fx", "fy", "cx", "cy"))
        self.plate = _read_pixels(str(ASSET_DIR / "plate.png"))[..., :3].copy()
        self._plate_cache: dict[tuple[int, int], np.ndarray] = {}
        self.emis_expo = float(meta.get("emis_exposure", -1.0))
        self.plate_pos = Vector(meta["cam_pos"])
        self.plate_quat = Quaternion(meta["cam_quat_wxyz"])
        self.composite = False

        # projector = the real head camera that took the photo (fixed)
        self.proj = bpy.data.objects.new("backdrop_projector", None)
        self.proj.rotation_mode = "QUATERNION"
        self.proj.location = self.plate_pos
        self.proj.rotation_quaternion = self.plate_quat
        bpy.context.collection.objects.link(self.proj)

        mesh = bpy.data.meshes.new("backdrop_plane")
        hw = HALF_WIDTH_M
        mesh.from_pydata([(0, -hw, 0), (0, hw, 0), (0, hw, HEIGHT_M), (0, -hw, HEIGHT_M)], [], [(0, 1, 2, 3)])
        mesh.update()
        self.obj = bpy.data.objects.new("backdrop_plane", mesh)
        bpy.context.collection.objects.link(self.obj)
        self.obj.location = (CUT_X, 0.0, -0.001)
        for attr in ("visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter", "visible_shadow"):
            setattr(self.obj, attr, False)
        self.obj.visible_camera = True

        mat = bpy.data.materials.new("backdrop_mat")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        N, L = nt.nodes.new, nt.links.new
        out = N("ShaderNodeOutputMaterial")
        # fade-in over the lowest FEATHER_M of the plane (local z = height above the table)
        tc_self = N("ShaderNodeTexCoord")
        sep_self = N("ShaderNodeSeparateXYZ")
        L(tc_self.outputs["Object"], sep_self.inputs[0])
        ramp = N("ShaderNodeMapRange")
        ramp.clamp = True
        ramp.inputs["From Min"].default_value = 0.0
        ramp.inputs["From Max"].default_value = FEATHER_M
        L(sep_self.outputs["Z"], ramp.inputs["Value"])
        # projective texture coordinates from the head camera (pinhole, Blender camera looks along -Z, +Y up)
        tc_p = N("ShaderNodeTexCoord")
        tc_p.object = self.proj
        sep = N("ShaderNodeSeparateXYZ")
        L(tc_p.outputs["Object"], sep.inputs[0])
        negz = N("ShaderNodeMath")
        negz.operation = "MULTIPLY"
        negz.inputs[1].default_value = -1.0
        L(sep.outputs["Z"], negz.inputs[0])
        xu, yv = N("ShaderNodeMath"), N("ShaderNodeMath")
        for n, src in ((xu, "X"), (yv, "Y")):
            n.operation = "DIVIDE"
            L(sep.outputs[src], n.inputs[0])
            L(negz.outputs[0], n.inputs[1])
        u, v = N("ShaderNodeMath"), N("ShaderNodeMath")
        u.operation = v.operation = "MULTIPLY_ADD"
        L(xu.outputs[0], u.inputs[0])
        u.inputs[1].default_value = fx / self.W
        u.inputs[2].default_value = cx / self.W
        L(yv.outputs[0], v.inputs[0])
        v.inputs[1].default_value = fy / self.H
        v.inputs[2].default_value = (self.H - cy) / self.H
        uv = N("ShaderNodeCombineXYZ")
        L(u.outputs[0], uv.inputs["X"])
        L(v.outputs[0], uv.inputs["Y"])
        tex = N("ShaderNodeTexImage")
        emis_path = ASSET_DIR / "plate_emis.npy"
        if emis_path.exists():  # float16 H x W x 3, bottom row first, linear (make_backdrop_emission.py)
            e = np.load(str(emis_path)).astype(np.float32)
            eh, ew = e.shape[:2]
            img = bpy.data.images.new("backdrop_emis", ew, eh, alpha=True, float_buffer=True)
            img.colorspace_settings.name = "Linear Rec.709"
            img.pixels.foreach_set(np.concatenate([e, np.ones((eh, ew, 1), np.float32)], -1).ravel())
            img.update()
            tex.image = img
            emis_strength = 1.0
        else:  # fallback: the sRGB photo, roughly compensated for the wrist exposure (-1.0)
            tex.image = bpy.data.images.load(str(ASSET_DIR / "plate.png"))
            emis_strength = 2.0
        tex.interpolation = "Linear"
        tex.extension = "EXTEND"
        L(uv.outputs[0], tex.inputs["Vector"])
        emis = N("ShaderNodeEmission")
        self.emis = emis
        self.emis_base = emis_strength
        emis.inputs["Strength"].default_value = emis_strength
        L(tex.outputs["Color"], emis.inputs["Color"])
        hold = N("ShaderNodeHoldout")
        self.flag = N("ShaderNodeValue")  # 1 = chest (holdout + photo composite), 0 = wrists (projected emission)
        self.flag.outputs[0].default_value = 0.0
        bgmix = N("ShaderNodeMixShader")
        L(self.flag.outputs[0], bgmix.inputs["Fac"])
        L(emis.outputs[0], bgmix.inputs[1])
        L(hold.outputs[0], bgmix.inputs[2])
        transp = N("ShaderNodeBsdfTransparent")
        final = N("ShaderNodeMixShader")
        L(ramp.outputs["Result"], final.inputs["Fac"])
        L(transp.outputs[0], final.inputs[1])
        L(bgmix.outputs[0], final.inputs[2])
        L(final.outputs[0], out.inputs["Surface"])
        self.obj.data.materials.append(mat)
        print(f"BACKDROP real: cut x={CUT_X} m, plate {self.W}x{self.H} from {ASSET_DIR}, "
              f"emission {'npy' if emis_path.exists() else 'fallback png'}", flush=True)

    def set_table_z(self, z_top: float) -> None:
        self.obj.location.z = z_top

    def is_plate_camera(self, pos, quat_wxyz) -> bool:
        dq = self.plate_quat.rotation_difference(Quaternion(quat_wxyz)).angle
        dq = min(dq, 2.0 * math.pi - dq)  # q and -q are the same rotation
        return (Vector(pos) - self.plate_pos).length < 1e-3 and math.degrees(dq) < 0.05

    def begin(self, cam_name: str, pos, quat_wxyz, exposure: float) -> bool:
        """Call right before rendering a camera. Returns True when the frame must be rendered to an RGBA file and passed
        to end() (exact photo composite: the head camera at the photo's pose)."""
        self.composite = cam_name == "cam_chest" and CHEST_MODE != "project" and self.is_plate_camera(pos, quat_wxyz)
        if cam_name == "cam_chest" and self.composite != getattr(self, "_last_chest", None):
            self._last_chest = self.composite
            print(f"BACKDROP cam_chest: {'exact photo composite' if self.composite else 'projected photo (head cam != photo pose)'}",
                  flush=True)
        self.flag.outputs[0].default_value = 1.0 if self.composite else 0.0
        self.emis.inputs["Strength"].default_value = self.emis_base * 2.0 ** (self.emis_expo - exposure)
        self.scene.render.film_transparent = self.composite
        self.scene.render.image_settings.color_mode = "RGBA" if self.composite else "RGB"
        return self.composite

    def end(self, rgba_path: str, out_path: str) -> None:
        self.flag.outputs[0].default_value = 0.0
        self.scene.render.film_transparent = False
        self.scene.render.image_settings.color_mode = "RGB"
        self.composite = False
        px = _read_pixels(rgba_path)
        h, w = px.shape[:2]
        a = px[..., 3:4]
        rgb = px[..., :3] * a + self.plate_at(w, h) * (1.0 - a)
        write_png_rgb(out_path, (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))

    def plate_at(self, w: int, h: int) -> np.ndarray:
        key = (w, h)
        if key not in self._plate_cache:
            my, mx = _area_matrix(h, self.H), _area_matrix(w, self.W)
            rows = (my @ self.plate.reshape(self.H, -1)).reshape(h, self.W, 3)
            self._plate_cache[key] = np.ascontiguousarray(np.tensordot(rows, mx, axes=([1], [1])).transpose(0, 2, 1))
        return self._plate_cache[key]


def make(scene):
    return Backdrop(scene) if ENABLED else None
