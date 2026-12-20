"""Export the link collision envelopes as named solids for CAD inspection (mm)."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'.deps'))
from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace,
                               BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid)
from OCP.BRepLib import BRepLib
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.gp import gp_Pnt
from OCP.TopoDS import TopoDS,TopoDS_Compound
from OCP.BRep import BRep_Builder
from OCP.TCollection import TCollection_ExtendedString as Str
from OCP.TDocStd import TDocStd_Document
from OCP.TDataStd import TDataStd_Name
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ColorType
from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCP.TopLoc import TopLoc_Location
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader
from OCP.IFSelect import IFSelect_RetDone
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_SOLID
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from build import model,OUT,Rotation,np


def solid(triangles):
    sewing = BRepBuilderAPI_Sewing(1e-6)
    for t in triangles:
        wire = BRepBuilderAPI_MakePolygon(*[gp_Pnt(*v) for v in t],True).Wire()
        sewing.Add(BRepBuilderAPI_MakeFace(wire).Face())
    sewing.Perform()
    obj = BRepBuilderAPI_MakeSolid(TopoDS.Shell(sewing.SewedShape())).Solid()
    if not BRepLib.OrientClosedSolid_s(obj): raise ValueError('open shell')
    simplify = ShapeUpgrade_UnifySameDomain(obj, True, True, False)
    simplify.Build()
    shape = simplify.Shape()
    if not BRepCheck_Analyzer(shape).IsValid(): raise ValueError('invalid solid')
    return shape


def export(links,options):
    doc = TDocStd_Document(Str('MDTV-XCAF'))
    tree = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    colors = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    root = tree.NewShape()
    TDataStd_Name.Set_s(root,Str('Arm-Sim Left'))
    total = 0
    for i,link in enumerate(links):
        part = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(part)
        R = np.eye(3)
        if i==7: R = Rotation.from_rotvec(link['axis']*np.deg2rad(options['preview_open_deg'])).as_matrix().T
        for t in link['collision']:
            builder.Add(part,solid(t@R+link['origin']))
            total += 1
        label = tree.AddShape(part, False)
        TDataStd_Name.Set_s(label,Str(link['name']))
        rgb = [(0.24,0.32,0.39),(0.73,0.8,0.85)][i%2] if i<6 else [(0.95,0.55,0.16),(0.13,0.65,0.61)][i-6]
        colors.SetColor(label,Quantity_Color(*rgb,Quantity_TOC_RGB),XCAFDoc_ColorType.XCAFDoc_ColorGen)
        ref = tree.AddComponent(root,label,TopLoc_Location())
        TDataStd_Name.Set_s(ref,Str(link['name']))
    tree.UpdateAssemblies()
    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    writer.SetColorMode(True)
    assert writer.Transfer(doc,STEPControl_AsIs)
    path = str(OUT/'arm_simplified.step')
    assert writer.Write(path)==IFSelect_RetDone
    reader = STEPControl_Reader()
    assert reader.ReadFile(path)==IFSelect_RetDone
    reader.TransferRoots()
    check = reader.OneShape()
    ex = TopExp_Explorer(check,TopAbs_SOLID)
    count = 0
    while ex.More():
        if not BRepCheck_Analyzer(ex.Current()).IsValid(): raise ValueError('invalid STEP solid')
        count += 1
        ex.Next()
    assert count==total
    print('STEP round-trip:',count,'valid solids')


if __name__=='__main__': export(*model())
