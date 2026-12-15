"""Render the referee-system modules that glow on a robot, for version 9. Run with Blender (5.0):

    blender -b -P tools/render_lights.py -- [--out data/plates/renders_lights] [--res 384] [--samples 32]

Three modules:
    lightbar  Light Indicator Module LI01, 285 x 50 x 85 mm, from DJI's official CAD (see LI01 below):
              a long light window facing forward and about 45 degrees up, a short light at each end of
              its top, mounting brackets below. Origin: bottom of the brackets, where it is screwed on.
              2027 Robot Specification Manual 3.5: mounted level (S116), anywhere on the robot.
    rfid      RFID Interaction Module FI02, 122 x 106 x 18 mm, from DJI's official CAD: mounted flat
              under the chassis, a light strip along each of its four edges. Origin: its centre.
    muzzle    Speed Monitor Module at the end of the barrel. No CAD was found: a small box with light
              panels on its two sides and top. Origin: its centre.

Each view is rendered twice: the module with its lights unlit (milky diffuser), and a mask of the
light surfaces the camera sees. The generator adds the light colour (team colour, yellow, ...) and
its glow from the mask, as it does for the plates' light bars. So no colour is rendered here.

Views: yaw in steps of 10 degrees (all the way round for the light bar; 0-170 for the other two,
which look the same from opposite sides), camera looking down by the same tilts as the plate renders
(-15 = looking up, then -4, 2, 8, 15, 25, 35, 45).

Outputs:
    <out>/<module>/y<yaw>_c<tilt>.png       RGBA, transparent background
    <out>/<module>/y<yaw>_c<tilt>_led.png   visible light surfaces
    <out>/labels.json                       per image: module, yaw, camera, px_per_m, origin_px
Same frame as tools/render_plates.py: front faces -Y (towards the camera at yaw 0), +X right, +Z up.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Vector

ROOT = Path(__file__).resolve().parent.parent
TILTS = [-15, -4, 2, 8, 15, 25, 35, 45]
LENS_MM, SENSOR_MM, CAM_DIST = 200.0, 36.0, 2.4      # field of view 0.43 m


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "data/plates/renders_lights"))
    p.add_argument("--res", type=int, default=384)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--modules", default="lightbar,rfid,muzzle")
    return p.parse_args(argv)


def setup(res, samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x = scene.render.resolution_y = res
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = kind
            except TypeError:
                continue
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == kind
                scene.cycles.device = "GPU"
                break
    except Exception as exc:  # noqa: BLE001 - CPU is fine too
        print("GPU setup failed, using CPU:", exc)
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (1, 1, 1, 1)
    bg.inputs["Strength"].default_value = 0.35
    scene.world = world
    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens, cam_data.sensor_width = LENS_MM, SENSOR_MM
    cam = bpy.data.objects.new("cam", cam_data)
    cam.location = (0.0, -CAM_DIST, 0.0)
    cam.rotation_euler = Euler((math.radians(90), 0, 0))
    scene.collection.objects.link(cam)
    scene.camera = cam
    light_data = bpy.data.lights.new("key", "AREA")
    light_data.size, light_data.energy = 1.2, 40.0
    light = bpy.data.objects.new("key", light_data)
    light.location = (0.5, -1.5, 0.9)
    light.rotation_euler = (Vector((0, 0, 0)) - Vector(light.location)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(light)
    return scene, cam, light, bg


def material(name, color=None, rough=0.5, emit=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    if emit is not None:
        nt.nodes.clear()
        e = nt.nodes.new("ShaderNodeEmission")
        e.inputs["Color"].default_value = (*emit, 1)
        e.inputs["Strength"].default_value = 1.0 if any(emit) else 0.0
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(e.outputs["Emission"], out.inputs["Surface"])
    else:
        bsdf = nt.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (*color, 1)
        bsdf.inputs["Roughness"].default_value = rough
    return mat


def box(name, size, centre, parent, tilt_x=0.0, pivot=None):
    """Axis-aligned box (metres), optionally turned about X around pivot."""
    sx, sy, sz = (s / 2 for s in size)
    v = [(x, y, z) for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([Vector(p) + Vector(centre) for p in v], [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    if tilt_x:
        pv = Vector(pivot or centre)
        rot = Euler((tilt_x, 0, 0)).to_matrix()
        for vert in mesh.vertices:
            vert.co = rot @ (vert.co - pv) + pv
    obj.parent = parent
    return obj


def import_cad(folder, parts, origin, cad_to_frame, root, push_out=None):
    """Import STL parts (mm) of an official CAD model, move them into our frame (metres)."""
    objs = []
    rot = Matrix(cad_to_frame).to_4x4()
    for i in parts:
        before = set(bpy.data.objects)
        bpy.ops.wm.stl_import(filepath=str(ROOT / folder / f"part_{i:02d}.stl"), global_scale=0.001)
        obj = (set(bpy.data.objects) - before).pop()
        obj.data.transform(obj.matrix_world)
        obj.matrix_world = Matrix.Identity(4)
        if push_out and i in push_out:                       # move a part outwards along its axis (metres)
            obj.data.transform(Matrix.Translation(Vector(push_out[i])))
        obj.data.transform(Matrix.Translation(-Vector(origin) / 1000))
        obj.data.transform(rot)
        obj.parent = root
        objs.append(obj)
    return objs


# Official CAD (robomaster.com product pages, STEP converted with tools/step_to_stl.py; see parts.json).
# LI01: CAD y is up (85 mm, the spec's 84.75), the main light faces +z and about 45 degrees upwards.
#   part 3 = long light window (272 mm), parts 5 and 8 = short top lights at the ends,
#   6 and 7 = mounting brackets (their bottom, y = -40.1, is the origin), 10-13 = cable (left out).
# FI02: CAD y is the thickness (0-17.9 mm, cover on the y = 17.9 side, which faces up here),
#   parts 2-5 = the four edge light strips, about 2.5 mm inside the edge: pushed out to the surface.
LI01 = dict(folder="data/cad/li01_official/parts", lights=[3, 5, 8], body=[0, 1, 2, 4, 6, 7, 9] + list(range(14, 32)),
            origin=(-118.75, -40.1, -32.2), axes=((1, 0, 0), (0, 0, -1), (0, 1, 0)))
FI02 = dict(folder="data/cad/fi02_official/parts", lights=[2, 3, 4, 5], body=[0, 1], origin=(0.0, 9.0, 0.0),
            axes=((1, 0, 0), (0, 0, -1), (0, 1, 0)),
            push_out={2: (0, 0, -0.0026), 3: (0, 0, 0.0026), 4: (0.0026, 0, 0), 5: (-0.0026, 0, 0)})


def build(module, root):
    """Returns (body parts, light parts)."""
    if module in ("lightbar", "rfid"):
        cad = LI01 if module == "lightbar" else FI02
        body = import_cad(cad["folder"], cad["body"], cad["origin"], cad["axes"], root)
        lights = import_cad(cad["folder"], cad["lights"], cad["origin"], cad["axes"], root, cad.get("push_out"))
        return body, lights
    if module == "lightbar_boxes":                           # first version, before the CAD was found
        legs = [box(f"leg{i}", (0.012, 0.02, 0.045), (x, 0.0, 0.0225), root) for i, x in enumerate((-0.10, 0.10))]
        t, pivot = math.radians(-25), (0.0, 0.0, 0.045)      # head faces 25 degrees upwards
        head = box("head", (0.285, 0.045, 0.036), (0.0, 0.0, 0.065), root, t, pivot)
        main = box("main", (0.26, 0.002, 0.013), (0.0, -0.0235, 0.065), root, t, pivot)
        aux = [box(f"aux{i}", (0.03, 0.02, 0.002), (x, 0.0, 0.0835), root, t, pivot) for i, x in enumerate((-0.12, 0.12))]
        return legs + [head], [main] + aux
    if module == "rfid_boxes":
        body = box("rfid", (0.122, 0.106, 0.018), (0, 0, 0), root)
        strips = [box("s0", (0.09, 0.002, 0.004), (0, -0.0535, -0.002), root),
                  box("s1", (0.09, 0.002, 0.004), (0, 0.0535, -0.002), root),
                  box("s2", (0.002, 0.08, 0.004), (-0.0615, 0, -0.002), root),
                  box("s3", (0.002, 0.08, 0.004), (0.0615, 0, -0.002), root)]
        return [body], strips
    body = box("monitor", (0.07, 0.05, 0.045), (0, 0, 0), root)
    panels = [box("p0", (0.002, 0.035, 0.022), (-0.0355, 0, 0.004), root),
              box("p1", (0.002, 0.035, 0.022), (0.0355, 0, 0.004), root),
              box("p2", (0.045, 0.03, 0.002), (0, 0, 0.0235), root)]
    return [body], panels


def main():
    args = parse_args()
    out_root = Path(args.out).resolve()
    labels = []
    px_per_m = args.res * LENS_MM / SENSOR_MM / CAM_DIST
    for module in args.modules.split(","):
        scene, cam, light, bg = setup(args.res, args.samples)
        root = bpy.data.objects.new("root", None)
        scene.collection.objects.link(root)
        body, lights = build(module, root)
        body_mat = material("body", (0.55, 0.55, 0.56) if module == "lightbar" else (0.02, 0.02, 0.022))
        off_mat = material("diffuser", (0.55, 0.55, 0.55), 0.35)
        black, white = material("black", emit=(0, 0, 0)), material("white", emit=(1, 1, 1))

        def paint(objs, mat):
            for o in objs:
                o.data.materials.clear()
                o.data.materials.append(mat)

        yaws = range(-180, 180, 10) if module == "lightbar" else range(0, 180, 10)
        for yaw in yaws:
            for tilt in TILTS:
                turn = Euler((math.radians(tilt), 0, 0)).to_matrix() @ Euler((0, 0, math.radians(yaw))).to_matrix()
                root.rotation_euler = turn.to_euler("XYZ")
                bpy.context.view_layer.update()
                stem = f"{module}/y{yaw:+04d}_c{tilt:+03d}"
                paint(body, body_mat)
                paint(lights, off_mat)
                light.hide_render, bg.inputs["Strength"].default_value = False, 0.35
                scene.cycles.samples, scene.cycles.use_denoising = args.samples, True
                scene.render.filepath = str(out_root / (stem + ".png"))
                bpy.ops.render.render(write_still=True)
                paint(body, black)
                paint(lights, white)
                light.hide_render, bg.inputs["Strength"].default_value = True, 0.0
                scene.cycles.samples, scene.cycles.use_denoising = 16, False
                scene.render.filepath = str(out_root / (stem + "_led.png"))
                bpy.ops.render.render(write_still=True)
                o = world_to_camera_view(scene, cam, root.matrix_world @ Vector((0, 0, 0)))
                labels.append(dict(file=stem + ".png", module=module, yaw=yaw, camera=tilt, px_per_m=round(px_per_m, 3),
                                   origin_px=[round(o.x * args.res, 2), round((1 - o.y) * args.res, 2)]))
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "labels.json").write_text(json.dumps(labels, indent=1))
    print(f"rendered {len(labels)} views -> {out_root}")


if __name__ == "__main__":
    main()
