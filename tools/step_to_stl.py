"""Convert a STEP assembly into one binary STL per solid, plus a parts.json index.

Usage: python step_to_stl.py <in.step> <out_dir>
Needs: pip install cadquery-ocp
Units are kept as in the STEP file (millimetres).
"""
import json
import sys
from pathlib import Path

from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.StlAPI import StlAPI_Writer
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer


def _static(cls, name):
    # OCP renamed static methods between releases (Add_s -> Add)
    return getattr(cls, name + '_s', None) or getattr(cls, name)


def main(step_path, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    reader = STEPControl_Reader()
    if reader.ReadFile(str(step_path)) != IFSelect_RetDone:
        raise SystemExit(f"could not read {step_path}")
    reader.TransferRoots()
    shape = reader.OneShape()

    parts = []
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    i = 0
    while exp.More():
        solid = exp.Current()
        BRepMesh_IncrementalMesh(solid, 0.05, False, 0.3, True)

        box = Bnd_Box()
        _static(BRepBndLib, 'Add')(solid, box)
        lo, hi = box.CornerMin(), box.CornerMax()
        x0, y0, z0, x1, y1, z1 = lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z()
        props = GProp_GProps()
        _static(BRepGProp, 'VolumeProperties')(solid, props)

        name = f"part_{i:02d}.stl"
        writer = StlAPI_Writer()
        writer.ASCIIMode = False
        writer.Write(solid, str(out / name))
        parts.append({
            "file": name,
            "min": [round(v, 3) for v in (x0, y0, z0)],
            "max": [round(v, 3) for v in (x1, y1, z1)],
            "size": [round(v, 3) for v in (x1 - x0, y1 - y0, z1 - z0)],
            "volume_mm3": round(props.Mass(), 1),
        })
        i += 1
        exp.Next()

    (out / "parts.json").write_text(json.dumps(parts, indent=1))
    for p in parts:
        print(p["file"], "size", p["size"], "min", p["min"], "vol", p["volume_mm3"])
    print(f"{len(parts)} solids -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
