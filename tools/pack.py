"""Pack the URDF and its triangle arrays into an offline, dependency-free viewer."""
import base64
import json
from proxy_palette import PROXY_COLORS
from build import OUT,ROOT,COLORS,ET,np


def pack():
    cfg=json.loads((ROOT/'gripper.json').read_text(encoding='utf8'))
    robot=ET.parse(OUT/'arm.urdf')
    links=[]
    for i,link in enumerate(robot.findall('link')):
        row=dict(name=link.get('name'),origin=[0,0,0],axis=[0,0,0],meshes=[])
        if i:
            j=robot.findall('joint')[i-1]
            assert j.find('child').get('link')==row['name'] and j.find('parent').get('link')==links[-1]['name']
            row['origin']=[float(s)*1000 for s in j.find('origin').get('xyz').split()]
            row['axis']=[float(s) for s in j.find('axis').get('xyz').split()]
        for shape in link:
            path=OUT/shape.find('geometry/mesh').get('filename')
            t=np.fromfile(path,dtype=[('n','<f4',3),('t','<f4',(3,3)),('attr','<u2')],offset=84)['t']
            proxy=shape.tag=='collision'
            color=(PROXY_COLORS[row['name']]
                   if proxy else COLORS[shape.find('material').get('name')])
            # 0.01 mm quantization, link-local coordinates
            assert abs(t).max()<.32767
            data=base64.b64encode(np.rint(t*100000).astype('<i2').tobytes()).decode()
            row['meshes'].append(dict(proxy=proxy,color=list(bytes.fromhex(color[1:])),data=data))
        links.append(row)
    template=(ROOT/'tools'/'viewer.html').read_text(encoding='utf-8-sig')
    html=template.replace('/*DATA*/',json.dumps(links)).replace('/*CONFIG*/',json.dumps(cfg))
    (ROOT/'Arm-Sim.html').write_text(html,encoding='utf8')

if __name__=='__main__': pack()
