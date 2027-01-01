"""Optional millimetre STEP export for CAD inspection. Requires cadquery-ocp-novtk."""
import argparse
from math import cos, radians, sin
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf
from OCP.IFSelect import IFSelect_RetDone
from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_IN, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool

from .files import save_json
from .cameras import ARC_RADIUS, ARC_WIDTH, BLACK, CASE_HALF, CASE_RADIUS, DEFAULT_CAMERA_MASS_G, PIVOT, calibration
from .engine import Twin


def _box(x, y, z, w, d, h):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), w, d, h).Shape()


def _cylinder(x, y, z, radius, height, axis=(0, 0, 1)):
    axes = gp_Ax2(gp_Pnt(x, y, z), gp_Dir(*axis))
    return BRepPrimAPI_MakeCylinder(axes, radius, height).Shape()


def _join(a, b):
    operation = BRepAlgoAPI_Fuse(a, b)
    operation.SimplifyResult()
    return operation.Shape()


def _place(shape, rotation, position):
    transform = gp_Trsf()
    transform.SetValues(*np.column_stack((rotation, position)).ravel())
    return BRepBuilderAPI_Transform(shape, transform, True).Shape()


def _foot():
    # Exact arcs and rounded ends in place of the viewer's triangulated outline.
    plate = _join(_box(-19, -4, 0, 38, 8, 1.2), _cylinder(0, 0, 0, 13, 1.2))
    plate = BRepAlgoAPI_Cut(plate, _cylinder(0, 0, -1, 2.6, 4)).Shape()
    for side in (-1, 1):
        slot = _box(side * 10.5 - 2, -1.5, -1, 4, 3, 4)
        for x in (8.5, 12.5):
            slot = _join(slot, _cylinder(side * x, 0, -1, 1.5, 4))
        plate = BRepAlgoAPI_Cut(plate, slot).Shape()
        half = radians(26)
        direction = gp_Dir(side * sin(half), side * cos(half), 0)
        frame = gp_Ax2(gp_Pnt(0, 0, -1), gp_Dir(0, 0, 1), direction)
        outer = BRepPrimAPI_MakeCylinder(frame, ARC_RADIUS + ARC_WIDTH / 2, 4., 2 * half).Shape()
        arc = BRepAlgoAPI_Cut(outer, _cylinder(0, 0, -2, ARC_RADIUS - ARC_WIDTH / 2, 6)).Shape()
        for sign in (-1, 1):
            arc = _join(arc, _cylinder(sign * ARC_RADIUS * sin(half), side * ARC_RADIUS * cos(half),
                                       -1, ARC_WIDTH / 2, 4))
        plate = BRepAlgoAPI_Cut(plate, arc).Shape()
    return plate


def _case():
    x, y, z = CASE_HALF
    r = CASE_RADIUS
    shell = _join(_box(-x, -y, r - z, 2 * x, 2 * y, 2 * (z - r)),
                  _box(r - x, -y, -z, 2 * (x - r), 2 * y, 2 * z))
    for sx in (-1, 1):
        for sz in (-1, 1):
            shell = _join(shell, _cylinder(sx * (x - r), -y, sz * (z - r), r, 2 * y, (0, 1, 0)))
    return shell


def _parts(twin, name, parent):
    """Reuse the actual simulation geometry and the parent's rigid transform."""
    m, d = twin.model, twin.data
    mount, head = d.body(name + "_mount"), d.body(name + "_head")
    bracket = _foot()
    parts = {}
    for geom_id in range(m.ngeom):
        geom = m.geom(geom_id)
        body = geom.bodyid[0]
        if body not in (mount.id, head.id):
            continue
        label = geom.name.removeprefix(name + "_")
        if label == "foot" or label.startswith("socket"):
            continue
        if parent is None and label.startswith(("bolt", "cap")):
            continue
        base = mount if body == mount.id else head
        if label == "case":
            shape = _case()
        else:
            x, y, z = 1000 * geom.size
            if geom.type[0] == mj.mjtGeom.mjGEOM_BOX:
                shape = _box(-x, -y, -z, 2 * x, 2 * y, 2 * z)
            else:
                shape = _cylinder(0, 0, -y, x, 2 * y)
                if label.startswith("cap"):
                    shape = BRepAlgoAPI_Cut(shape, _cylinder(0, 0, y - .7, 1.15, 1)).Shape()
            rot = np.empty(9)
            mj.mju_quat2Mat(rot, geom.quat)
            shape = _place(shape, rot.reshape(3, 3), geom.pos * 1000)
        if label.startswith(("ear", "pivot")):
            bracket = _join(bracket, shape)
        else:
            parts[label] = (base, shape, geom.rgba[:3])
    parts["bracket"] = (mount, bracket, BLACK)
    for label, (base, shape, color) in parts.items():
        if parent is None:
            rotation = np.eye(3)
            position = [0, 0, PIVOT if base is head else 0]
        else:
            frame = d.body(parent)
            local = frame.xmat.reshape(3, 3).T
            rotation = local @ base.xmat.reshape(3, 3)
            position = local @ (base.xpos - frame.xpos) * 1000
        yield label, _place(shape, rotation, position), color


def _verify(path, expected, neutral):
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.TransferRoots():
        raise ValueError(f"cannot read {path}")
    solid = TopExp_Explorer(reader.OneShape(), TopAbs_SOLID)
    count, checks = 0, []
    while solid.More():
        part = solid.Current()
        if not BRepCheck_Analyzer(part).IsValid():
            raise ValueError(f"invalid STEP solid in {path}")
        if neutral:
            test = BRepClass3d_SolidClassifier(part)
            sample = []
            for x, y in ((4, 0), (0, 0), (10, 0), (-10, 0), (0, ARC_RADIUS), (0, -ARC_RADIUS)):
                test.Perform(gp_Pnt(x, y, .6), 1e-6)
                sample.append(test.State() == TopAbs_IN)
            checks.append(sample)
        count += 1
        solid.Next()
    if count != expected or (neutral and [True, False, False, False, False, False] not in checks):
        raise ValueError(f"invalid STEP assembly in {path}")
    print(f"{path.name}  {count} solids verified")


def _write(path, parts, neutral):
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    tree = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    colors = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    root = tree.NewShape()
    TDataStd_Name.Set_s(root, TCollection_ExtendedString(path.stem))
    for label, shape, color in parts:
        node = tree.AddShape(shape, False)
        title = TCollection_ExtendedString(label)
        TDataStd_Name.Set_s(node, title)
        colors.SetColor(node, Quantity_Color(*color, Quantity_TOC_RGB), XCAFDoc_ColorType.XCAFDoc_ColorGen)
        instance = tree.AddComponent(root, node, TopLoc_Location())
        TDataStd_Name.Set_s(instance, title)
    tree.UpdateAssemblies()
    writer = STEPCAFControl_Writer()
    writer.SetColorMode(True)
    writer.SetNameMode(True)
    if not writer.Transfer(doc, STEPControl_AsIs) or writer.Write(str(path)) != IFSelect_RetDone:
        raise OSError(f"cannot write {path}")
    _verify(path, len(parts), neutral)


def export(output, arm_sim=None, camera_mass_g=DEFAULT_CAMERA_MASS_G):
    dest = Path(output).absolute()
    if dest.exists():
        raise FileExistsError(dest)
    twin = Twin(arm_sim=arm_sim, camera_mass_g=camera_mass_g)
    params = calibration(twin.data)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as work:
        root = Path(work)
        _write(root / "usb_camera.step", list(_parts(twin, "chest", None)), True)
        for name, info in params.items():
            _write(root / f"{name}_camera.step", list(_parts(twin, name, info["parent"])), False)
        save_json(root, "cameras.json", params)
        root.rename(dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm-sim", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--camera-mass-g", type=float, default=DEFAULT_CAMERA_MASS_G)
    args = cli.parse_args()
    export(args.output, args.arm_sim.resolve() if args.arm_sim else None, args.camera_mass_g)
