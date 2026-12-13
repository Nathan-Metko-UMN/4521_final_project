"""Same job as tools/add_glow.py, but the bloom comes from Blender's Glare node.

Run inside Blender:
    blender -b --factory-startup -P tools/glare_blender.py -- <raw_dir> <out_dir>
        [--exposure 0.3] [--led 16] [--type Bloom] [--size 0.5] [--strength 1.0]
        [--threshold 1.0]

For each raw render with a _led mask, the plate is darkened, the bars are given
a brightness of --led times sensor white (same LED colours as add_glow.py), and
that unclipped image goes through the compositor's Glare node. The result is
clipped and saved as RGBA, with the glow outside the plate stored as colour +
partial alpha. Unlit plates are skipped. labels.json is copied.
"""
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

LED_RGB = {"red": (1.0, 0.10, 0.07), "blue": (0.12, 0.5, 1.0)}   # linear, as in add_glow.py


def load_pixels(path, linear=False):
    """Returns HxWx4 float32, bottom row first (Blender order)."""
    img = bpy.data.images.load(str(path), check_existing=False)
    if not linear:
        img.colorspace_settings.name = "Non-Color"      # keep the stored values
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    p = argparse.ArgumentParser()
    p.add_argument("raw_dir")
    p.add_argument("out_dir")
    p.add_argument("--exposure", type=float, default=0.3)
    p.add_argument("--led", type=float, default=16.0)
    p.add_argument("--type", default="Bloom")
    p.add_argument("--size", type=float, default=0.5)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--threshold", type=float, default=1.0)
    args = p.parse_args(argv)
    raw, out = Path(args.raw_dir).resolve(), Path(args.out_dir).resolve()

    sc = bpy.context.scene
    for ob in list(bpy.data.objects):
        if ob.type != "CAMERA":
            bpy.data.objects.remove(ob)
    sc.render.engine = "BLENDER_EEVEE"
    sc.eevee.taa_render_samples = 1
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.render.use_compositing = True

    ng = bpy.data.node_groups.new("glare", "CompositorNodeTree")
    ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    n_img = ng.nodes.new("CompositorNodeImage")
    n_glare = ng.nodes.new("CompositorNodeGlare")
    n_out = ng.nodes.new("NodeGroupOutput")
    n_glare.inputs["Type"].default_value = args.type
    n_glare.inputs["Quality"].default_value = "High"
    n_glare.inputs["Threshold"].default_value = args.threshold
    n_glare.inputs["Strength"].default_value = args.strength
    n_glare.inputs["Size"].default_value = args.size
    ng.links.new(n_img.outputs["Image"], n_glare.inputs["Image"])
    ng.links.new(n_glare.outputs["Image"], n_out.inputs[0])
    sc.compositing_node_group = ng

    tmp = Path(tempfile.mkdtemp()) / "glare.exr"
    n = 0
    for src in sorted(raw.rglob("*_led.png")):
        beauty = src.with_name(src.name.replace("_led.png", ".png"))
        color = src.parent.name.rsplit("_", 1)[-1]
        if color not in LED_RGB or not beauty.exists():
            continue
        b = load_pixels(beauty)
        mk = load_pixels(src)
        h, w = b.shape[:2]
        alpha = b[..., 3:4]
        m = (mk[..., 0] * mk[..., 3])[..., None]
        plate = (b[..., :3] ** 2.2) * args.exposure * alpha
        hdr = plate * (1 - m) + m * args.led * np.array(LED_RGB[color], np.float32)

        src_img = bpy.data.images.new("hdr", w, h, alpha=True, float_buffer=True)
        src_img.pixels.foreach_set(np.dstack([hdr, np.ones((h, w, 1), np.float32)]).ravel())
        src_img.update()
        n_img.image = src_img
        sc.render.resolution_x, sc.render.resolution_y = w, h
        sc.render.filepath = str(tmp)
        bpy.ops.render.render(write_still=True)
        bpy.data.images.remove(src_img)

        res = load_pixels(tmp, linear=True)[..., :3]
        shown = np.clip(res, 0, 1) ** (1 / 2.2)
        out_a = alpha + (1 - alpha) * shown.max(axis=2, keepdims=True)
        rgb = np.where(out_a > 1e-4, shown / np.maximum(out_a, 1e-4), 0)
        dst = out / beauty.relative_to(raw)
        dst.parent.mkdir(parents=True, exist_ok=True)
        o = bpy.data.images.new("out", w, h, alpha=True)
        o.colorspace_settings.name = "Non-Color"
        o.alpha_mode = "STRAIGHT"
        o.pixels.foreach_set(np.dstack([np.clip(rgb, 0, 1), out_a]).astype(np.float32).ravel())
        o.filepath_raw = str(dst)
        o.file_format = "PNG"
        o.save()
        bpy.data.images.remove(o)
        n += 1
    if (raw / "labels.json").exists():
        shutil.copyfile(raw / "labels.json", out / "labels.json")
    print(f"{n} images -> {out}")


if __name__ == "__main__":
    main()
