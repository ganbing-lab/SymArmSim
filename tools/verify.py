import numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path
import xml.etree.ElementTree as ET
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'model'


def read_stl(path):
    count = np.fromfile(path,dtype='<u4',offset=80,count=1)[0]
    tri = np.fromfile(path,dtype=[('n','<f4',3),('v','<f4',(3,3)),('attr','<u2')],offset=84)['v']
    assert len(tri)==count and np.isfinite(tri).all()
    return tri.astype(float)*1000


def overlap(a,b):
    """Count intersecting non-coplanar triangle pairs using a BVH and separating axes."""
    lo,hi = a.min(1),a.max(1)
    low,high = b.min(1),b.max(1)
    def visit(i,j):
        l,h = np.maximum(lo[i].min(0),low[j].min(0)),np.minimum(hi[i].max(0),high[j].max(0))
        if (l>h).any(): return 0
        i = i[((hi[i]>=l)&(lo[i]<=h)).all(1)]
        j = j[((high[j]>=l)&(low[j]<=h)).all(1)]
        if not len(i) or not len(j): return 0
        if len(i)*len(j)>10000:
            if len(i)>len(j):
                mid = (lo[i]+hi[i])/2
                u,v = np.array_split(i[mid[:,np.ptp(mid,0).argmax()].argsort()],2)
                return visit(u,j)+visit(v,j)
            mid = (low[j]+high[j])/2
            u,v = np.array_split(j[mid[:,np.ptp(mid,0).argmax()].argsort()],2)
            return visit(i,u)+visit(i,v)
        r,s = np.where(((hi[i,None]>=low[j])&(lo[i,None]<=high[j])).all(2))
        if not len(r):return 0
        x,y = a[i[r]],b[j[s]]
        ex,ey = np.roll(x,1,1)-x,np.roll(y,1,1)-y
        axes = np.concatenate([np.cross(ex[:,0],ex[:,1])[:,None],np.cross(ey[:,0],ey[:,1])[:,None],
                               np.cross(ex[:,:,None],ey[:,None]).reshape(len(r),9,3)],axis=1)
        px,py = x@axes.transpose(0,2,1),y@axes.transpose(0,2,1)
        gap = np.maximum(px.min(1)-py.max(1),py.min(1)-px.max(1))
        return ((gap<=1.e-8).all(1)).sum()
    return visit(np.arange(len(a)),np.arange(len(b)))


def main():
    robot=ET.parse(OUT/'arm.urdf')
    joints=robot.findall('joint')
    links=robot.findall('link')
    assert [r.get('name') for r in links]==[f'Link{i}' for i in range(6)]+['gripper_fixed','gripper_moving']
    assert [j.get('name') for j in joints]==['J1','J2','J3','J4','J5','J6','grip']
    p=np.zeros(3)
    for i,j in enumerate(joints):
        assert j.find('parent').get('link')==links[i].get('name') and j.find('child').get('link')==links[i+1].get('name')
        axis=np.fromstring(j.find('axis').get('xyz'),sep=' ')
        assert np.isclose(np.linalg.norm(axis),1)
        offset=np.fromstring(j.find('origin').get('xyz'),sep=' ')*1000
        p+=offset
        print(j.get('name'),p.round(3))
    meshes={e.get('filename'):read_stl(OUT/e.get('filename')) for e in robot.findall('.//mesh')}
    assert max(abs(t).max() for t in meshes.values())<350
    def visual(i,material):
        return next(meshes[e.find('geometry/mesh').get('filename')] for e in links[i].findall('visual') if e.find('material').get('name')==material)
    fixed=visual(6,'fixed')
    moving=visual(7,'moving')
    motor=visual(6,'motor')
    wrist=np.fromstring(joints[5].find('axis').get('xyz'),sep=' ')
    grip_axis=np.fromstring(joints[6].find('axis').get('xyz'),sep=' ')
    grip_offset=np.fromstring(joints[6].find('origin').get('xyz'),sep=' ')*1000
    assert abs(wrist@grip_axis)<1e-6
    # Extract the two finger tips (not the fork or servo mount) in wrist coordinates.
    up=np.cross(wrist,-grip_axis)
    prev=-np.inf
    cfg=json.loads((ROOT/'gripper.json').read_text(encoding='utf8'))
    assert not overlap(fixed,motor)
    for q in np.linspace(0,cfg['preview_travel_deg'],61):
        m=moving@Rotation.from_rotvec(grip_axis*np.deg2rad(q)).as_matrix().T+grip_offset
        hits=overlap(fixed,m),overlap(motor,m)
        fixed_tip = (fixed@wrist).min(1) < -90
        moving_tip = (moving@wrist).min(1) < -67
        tip=fixed[fixed_tip].reshape(-1,3)
        end=m[moving_tip].reshape(-1,3)
        gap=(tip@up).min()-(end@up).max()
        if q % 5 == 0: print(f'{q:4.1f} deg: tip projection {gap:.3f} mm, intersecting pairs: {int(hits[0])}, {int(hits[1])}')
        assert hits==(0,0), (q,hits)
        assert gap > prev
        prev=gap

if __name__=='__main__': main()
