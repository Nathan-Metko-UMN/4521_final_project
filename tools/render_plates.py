"""Render RoboMaster armor plates from the official CAD models with Blender.

Run with Blender (tested on 5.0), not with the project venv:

    blender -b -P tools/render_plates.py -- [options]

Options:
    --out DIR            output folder (default data/plates/renders_raw)
    --res N              image size in pixels (default 640)
    --samples N          Cycles samples (default 48)
    --led-strength X     light bar emission strength (default 8)
    --symbol-grey X      brightness of the sticker's white symbol, 0-1 (default 0.45)
    --views "y,p;y,p"    yaw,pitch pairs in degrees (default: 9 yaws x 5 pitches)
    --mounted            plates as the rules mount them on a ground robot: facing 15 degrees
                         upwards (pitch -15), every yaw to 75 degrees in steps of 5, seen by
                         a camera looking up 4 or down 2, 8 or 15 degrees. Files are named
                         y<yaw>_p-15_c<camera>.png. Use with --out data/plates/renders_mounted
                         (2026 robot manual S149, unchanged in 2027; past about 65 degrees of
                         yaw the far light bar is hidden)
    --colors red,blue    subset of red, blue, off (default all three)

Inputs (relative to the project root):
    data/cad/am02_official/parts/*.stl   small armor module (tools/step_to_stl.py)
    data/cad/am12_official/parts/*.stl   large armor module
    data/plates/stickers/*.png           sticker textures (tools/extract_stickers.py)

Outputs:
    <out>/<plate>_<color>/y<yaw>_p<pitch>.png       RGBA, transparent background
    <out>/<plate>_<color>/y<yaw>_p<pitch>_led.png   visible lit area of the light bars
    <out>/labels.json                               keypoints in pixels per image

The glow around the light bars is added afterwards by tools/add_glow.py, which
needs the *_led.png masks.

Canonical plate frame (metres): sticker face in the XZ plane at y = 0, facing -Y
(towards the camera), +X to the right, +Z up.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Vector

ROOT = Path(__file__).resolve().parent.parent

# Which STL is which, from tools/step_to_stl.py output (parts.json).
# sticker_mm is the sticker's width x height, chosen so its four holes sit on the
# CAD model's screws.
MODELS = {
    "small": {"dir": "data/cad/am02_official/parts", "plate": 1, "body": 0, "bars": (2, 3),
              "sticker_mm": (131.4, 121.3)},
    "large": {"dir": "data/cad/am12_official/parts", "plate": 11, "body": 0, "bars": (9, 10),
              "sticker_mm": (226.5, 123.5)},
}

# name -> (model, sticker texture)
PLATES = {
    "1": ("large", "data/plates/stickers/large_1.png"),
    "3": ("small", "data/plates/stickers/small_3.png"),
    "sentry": ("small", "data/plates/stickers/small_sentry.png"),
}

# Light bar colours (linear RGB). "off" is an unlit bar.
COLORS = {
    "red": (1.0, 0.06, 0.045),
    "blue": (0.045, 0.15, 1.0),
    "off": None,
}

YAWS = [-60, -45, -30, -15, 0, 15, 30, 45, 60]
PITCHES = [-30, -15, 0, 15, 30]
MOUNT_PITCH = -15                        # negative = facing up
MOUNTED_YAWS = range(-75, 76, 5)
CAMERA_TILTS = [-4, 2, 8, 15]            # how far the camera looks down on the robot

LENS_MM = 200.0
CAM_DIST = 1.7  # metres; long lens + distance gives nearly parallel projection


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "data/plates/renders_raw"))
    p.add_argument("--res", type=int, default=640)
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--led-strength", type=float, default=8.0)
    p.add_argument("--symbol-grey", type=float, default=0.45)
    p.add_argument("--views", default="")
    p.add_argument("--mounted", action="store_true")
    p.add_argument("--colors", default="red,blue,off")
    return p.parse_args(argv)


# ---------------------------------------------------------------- scene setup
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def setup_render(scene, res, samples):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"

    # Use the GPU when one is available; fall back to CPU silently.
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = kind
            except TypeError:
                continue
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == kind]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == kind
                scene.cycles.device = "GPU"
                print("render device:", kind, [d.name for d in gpus])
                break
    except Exception as exc:  # noqa: BLE001 - any failure here just means CPU
        print("GPU setup failed, using CPU:", exc)

    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (1, 1, 1, 1)
    bg.inputs["Strength"].default_value = 0.35
    scene.world = world

    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = LENS_MM
    cam_data.sensor_width = 36.0
    cam = bpy.data.objects.new("cam", cam_data)
    cam.location = (0.0, -CAM_DIST, 0.0)
    cam.rotation_euler = Euler((math.radians(90), 0, 0))
    scene.collection.objects.link(cam)
    scene.camera = cam

    light_data = bpy.data.lights.new("key", "AREA")
    light_data.size = 1.2
    light_data.energy = 40.0
    light = bpy.data.objects.new("key", light_data)
    light.location = (0.5, -1.5, 0.9)
    light.rotation_euler = (Vector((0, 0, 0)) - Vector(light.location)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(light)
    return cam, light, bg


# ------------------------------------------------------------------ materials
def principled(name, color, rough, metallic=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metallic
    return mat


def emission(name, color, strength):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (*color, 1)
    emit.inputs["Strength"].default_value = strength
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def bar_material(color_name, strength):
    color = COLORS[color_name]
    if color is None:  # unlit: milky white diffuser
        return principled("bar_off", (0.55, 0.55, 0.55), 0.35)
    return emission("bar_" + color_name, color, strength)


def sticker_material(texture_path, symbol_grey):
    mat = bpy.data.materials.new("sticker")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.6
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(texture_path))
    tex.extension = "CLIP"
    # Scale the texture so the white symbol renders light grey, as it does on camera.
    scale = nt.nodes.new("ShaderNodeVectorMath")
    scale.operation = "SCALE"
    scale.inputs["Scale"].default_value = symbol_grey
    nt.links.new(tex.outputs["Color"], scale.inputs[0])
    nt.links.new(scale.outputs["Vector"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    return mat


# ------------------------------------------------------------------- geometry
def import_stl(path):
    before = set(bpy.data.objects)
    bpy.ops.wm.stl_import(filepath=str(path), global_scale=0.001)
    obj = (set(bpy.data.objects) - before).pop()
    obj.data.transform(obj.matrix_world)  # bake so mesh coordinates are in metres
    obj.matrix_world = Matrix.Identity(4)
    return obj


def verts(obj):
    out = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", out)
    return out.reshape(-1, 3)


def dominant_normal(obj):
    """Direction of the largest flat faces of a thin plate (sign is arbitrary)."""
    n = len(obj.data.polygons)
    normals = np.empty(n * 3)
    areas = np.empty(n)
    obj.data.polygons.foreach_get("normal", normals)
    obj.data.polygons.foreach_get("area", areas)
    normals = normals.reshape(-1, 3)
    cov = (normals * areas[:, None]).T @ normals
    w, v = np.linalg.eigh(cov)
    return v[:, np.argmax(w)]


def load_model(cfg):
    """Import a module and move it into the canonical plate frame."""
    parts_dir = ROOT / cfg["dir"]
    index = json.loads((parts_dir / "parts.json").read_text())
    objs = [import_stl(parts_dir / p["file"]) for p in index]
    plate, body = objs[cfg["plate"]], objs[cfg["body"]]
    bars = [objs[i] for i in cfg["bars"]]

    n = dominant_normal(plate)
    if np.dot(n, verts(plate).mean(0) - verts(body).mean(0)) < 0:
        n = -n  # outward = from the body towards the sticker plate
    u = verts(bars[1]).mean(0) - verts(bars[0]).mean(0)
    u -= n * np.dot(u, n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)

    rot = np.stack([u, -n, v])  # rows: new x, y, z
    p = verts(plate) @ rot.T
    centre = np.array([(p[:, 0].min() + p[:, 0].max()) / 2, p[:, 1].min(),
                       (p[:, 2].min() + p[:, 2].max()) / 2])
    m = Matrix.Identity(4)
    for r in range(3):
        for c in range(3):
            m[r][c] = rot[r, c]
        m[r][3] = -centre[r]
    for o in objs:
        o.data.transform(m)
        o.data.update()

    bars.sort(key=lambda o: verts(o)[:, 0].mean())  # left bar first
    return objs, plate, bars


def add_sticker(plate, texture_path, size_mm, symbol_grey):
    p = verts(plate)
    plate_box = (p[:, 0].min(), p[:, 0].max(), p[:, 2].min(), p[:, 2].max())
    w, h = size_mm[0] / 1000, size_mm[1] / 1000
    x0, x1, z0, z1 = -w / 2, w / 2, -h / 2, h / 2
    y = -0.0002  # just in front of the plate face
    mesh = bpy.data.meshes.new("sticker")
    mesh.from_pydata([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new(name="uv")
    for loop, co in zip(uv.data, [(0, 0), (1, 0), (1, 1), (0, 1)]):
        loop.uv = co
    mesh.materials.append(sticker_material(texture_path, symbol_grey))
    obj = bpy.data.objects.new("sticker", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj, plate_box


def keypoints(bars, plate_box):
    """Named 3D points in the canonical frame. Order: tl, bl, br, tr."""
    pts = {}
    ends = []
    for bar in bars:  # left then right
        p = verts(bar)
        cx, cy = p[:, 0].mean(), p[:, 1].min()
        ends.append(((cx, cy, p[:, 2].max()), (cx, cy, p[:, 2].min())))
    (ltop, lbot), (rtop, rbot) = ends
    pts["lightbar"] = [ltop, lbot, rbot, rtop]
    x0, x1, z0, z1 = plate_box
    pts["plate"] = [(x0, 0, z1), (x0, 0, z0), (x1, 0, z0), (x1, 0, z1)]
    return pts


def set_material(objs, mat):
    for o in objs:
        o.data.materials.clear()
        o.data.materials.append(mat)


# ----------------------------------------------------------------------- main
def main():
    args = parse_args()
    out_root = Path(args.out).resolve()  # Blender mis-resolves relative paths
    if args.mounted:
        views = [(y, MOUNT_PITCH, c) for y in MOUNTED_YAWS for c in CAMERA_TILTS]
    elif args.views:
        views = [tuple(int(v) for v in pair.split(",")) for pair in args.views.split(";")]
    else:
        views = [(y, p) for y in YAWS for p in PITCHES]
    colors = [c for c in args.colors.split(",") if c in COLORS]
    labels = []

    for plate_name, (model_name, texture) in PLATES.items():
        scene = reset_scene()
        cam, light, world_bg = setup_render(scene, args.res, args.samples)
        objs, plate, bars = load_model(MODELS[model_name])
        sticker, plate_box = add_sticker(plate, ROOT / texture,
                                         MODELS[model_name]["sticker_mm"], args.symbol_grey)
        pts = keypoints(bars, plate_box)
        others = [o for o in objs if o not in bars]

        body_mat = principled("body", (0.015, 0.015, 0.017), 0.5)
        black_mat = emission("mask_black", (0, 0, 0), 0.0)
        white_mat = emission("mask_white", (1, 1, 1), 1.0)
        set_material(others, body_mat)

        root = bpy.data.objects.new("plate_root", None)
        scene.collection.objects.link(root)
        for o in objs + [sticker]:
            o.parent = root

        for color_name in colors:
            lit = COLORS[color_name] is not None
            bar_mat = bar_material(color_name, args.led_strength)

            for yaw, pitch, *tilt in views:
                # Pitch is the plate on its robot, yaw turns the robot, tilt is the camera.
                turn = Euler((math.radians(pitch), 0, math.radians(yaw)), "XYZ").to_matrix()
                if tilt:
                    turn = Euler((math.radians(tilt[0]), 0, 0)).to_matrix() @ turn
                root.rotation_euler = turn.to_euler("XYZ")
                bpy.context.view_layer.update()
                stem = f"{plate_name}_{color_name}/y{yaw:+03d}_p{pitch:+03d}" + (f"_c{tilt[0]:+03d}" if tilt else "")

                # Beauty pass.
                set_material(bars, bar_mat)
                scene.render.filepath = str(out_root / (stem + ".png"))
                bpy.ops.render.render(write_still=True)

                # Mask pass: only the lit bar surface that the camera can see.
                if lit:
                    set_material(others, black_mat)
                    set_material(bars, white_mat)
                    sticker.hide_render = True
                    light.hide_render = True
                    world_bg.inputs["Strength"].default_value = 0.0
                    scene.cycles.samples, scene.cycles.use_denoising = 16, False
                    scene.render.filepath = str(out_root / (stem + "_led.png"))
                    bpy.ops.render.render(write_still=True)
                    set_material(others, body_mat)
                    sticker.hide_render = False
                    light.hide_render = False
                    world_bg.inputs["Strength"].default_value = 0.35
                    scene.cycles.samples, scene.cycles.use_denoising = args.samples, True

                entry = {"file": stem + ".png", "plate": plate_name, "size": model_name,
                         "color": color_name, "yaw": yaw, "pitch": pitch}
                if tilt:
                    entry["camera"] = tilt[0]
                for key, points in pts.items():
                    px = []
                    for pt in points:
                        ndc = world_to_camera_view(scene, cam, root.matrix_world @ Vector(pt))
                        px.append([round(ndc.x * args.res, 2), round((1 - ndc.y) * args.res, 2)])
                    entry[key + "_tl_bl_br_tr"] = px
                labels.append(entry)

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "labels.json").write_text(json.dumps(labels, indent=1))
    print(f"rendered {len(labels)} images -> {out_root}")


if __name__ == "__main__":
    main()
