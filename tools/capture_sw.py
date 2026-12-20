"""Capture resolved SolidWorks geometry without changing the active document."""
from pathlib import Path
import sys
import json
import numpy as np
import win32com.client as com

OUT = Path(__file__).resolve().parents[1] / 'source'


def capture(path):
    sw = com.GetActiveObject('SldWorks.Application')
    doc = sw.ActiveDoc
    if not doc or Path(doc.GetPathName).resolve() != path.resolve():
        raise RuntimeError('Activate the specified saved assembly in SolidWorks first.')
    if doc.GetSaveFlag:
        raise RuntimeError('Save changes before exporting.')
    meta = dict(assembly=path.name, configuration=doc.ConfigurationManager.ActiveConfiguration.Name,
                modified=path.stat().st_mtime, components={}, mates=[])
    meshes = {}
    for part in doc.GetComponents(False):
        name = part.Name2
        if name.startswith('Link6-') or part.GetSuppression == 0:
            continue
        if not name.startswith('Link'):
            raise ValueError(name)
        file = Path(part.GetPathName)
        if file.suffix.lower() != '.sldprt':
            continue
        model = part.GetModelDoc2
        if not model or model.GetSaveFlag or model.ConfigurationManager.ActiveConfiguration.Name != part.ReferencedConfiguration:
            raise RuntimeError('Check part configuration and saved state: '+name)
        key = file.stem + '@' + part.ReferencedConfiguration
        if key not in meshes:
            meshes[key] = np.array(model.GetTessTriangles(True),dtype=np.float32).reshape(-1,3,3)
        meta['components'][name] = dict(mesh=key, transform=part.Transform2.ArrayData)
    f = doc.FirstFeature
    while f:
        if f.GetTypeName2 == 'MateGroup':
            s = f.GetFirstSubFeature
            while s:
                if s.GetTypeName2 == 'MateConcentric' and not s.IsSuppressed:
                    mate = s.GetSpecificFeature2
                    refs = []
                    for i in range(mate.GetMateEntityCount):
                        e = mate.MateEntity(i)
                        refs.append(dict(name=e.ReferenceComponent.Name2,params=e.EntityParams))
                    meta['mates'].append(dict(name=s.Name,refs=refs))
                s = s.GetNextSubFeature
        f = f.GetNextFeature
    if doc.GetSaveFlag or path.stat().st_mtime != meta['modified']:
        raise RuntimeError('Assembly changed during capture.')
    print(len(meta['components']), 'parts;',len(meshes),'shapes;', [m['name'] for m in meta['mates']])
    np.savez_compressed(OUT/'sw.npz',**meshes)
    (OUT/'sw.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')

if __name__ == '__main__':
    capture(Path(sys.argv[1]))
