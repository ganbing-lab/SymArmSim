"""Build a kinematic URDF from the local CAD snapshots. Internally: mm, row vectors."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'model'
SRC = ROOT / 'source'
COLORS = {'frame':'#b8c8d5','motor':'#384955','tube':'#263a47','fixed':'#ef983c','moving':'#22a59a'}
NAMES = [f'Link{i}' for i in range(6)] + ['gripper_fixed','gripper_moving']


def rot(axis, angle):
    return Rotation.from_euler(axis, angle, degrees=True).as_matrix().T


def normal(t):
    return np.cross(t[:,1]-t[:,0], t[:,2]-t[:,0])


def write_stl(path,t):
    t = np.asarray(t,dtype='<f4')
    t = t[np.linalg.norm(normal(t),axis=1)>1e-15]
    data = np.zeros(len(t),dtype=[('n','<f4',3),('v','<f4',(3,3)),('attr','<u2')])
    n = normal(t)
    data['n'] = n / np.linalg.norm(n,axis=1)[:,None]
    data['v'] = t
    path.write_bytes(b'Arm-Sim'.ljust(80,b' ')+len(t).to_bytes(4,'little')+data.tobytes())


def hull(points, tolerance=.65):
    """Inscribed convex proxy: add the vertex farthest from the current hull."""
    v = np.unique(points.reshape(-1,3).round(4),axis=0)
    v = v[ConvexHull(v).vertices]
    take = np.unique(np.r_[v.argmin(0),v.argmax(0)]).tolist()
    if np.linalg.matrix_rank(v[take]-v[take[0]]) < 3:
        take = list(ConvexHull(v).simplices[0])
        take.append(np.argmax(abs(v@ConvexHull(v).equations[0,:3]+ConvexHull(v).equations[0,3])))
    while True:
        p = v[take]
        h = ConvexHull(p)
        distances = (v@h.equations[:,:3].T+h.equations[:,3]).max(1)
        if distances.max() <= tolerance: break
        take.append(distances.argmax())
    t = p[h.simplices]
    flip = (normal(t)*h.equations[:,:3]).sum(1)<0
    t[flip] = t[flip,::-1]
    return t


def box(lo,hi):
    grid = np.indices((2,2,2)).reshape(3,-1).T
    return hull(lo + grid*(np.array(hi)-lo))


def model():
    meta = json.loads((SRC/'sw.json').read_text(encoding='utf8'))
    options = json.loads((ROOT/'gripper.json').read_text(encoding='utf8'))
    meshes = dict(np.load(SRC/'sw.npz'))
    # Only use mates connecting adjacent links; legacy references to the root are obsolete.
    mates = {}
    for mate in meta['mates']:
        a,b = mate['refs']
        pair = [r['name'].split('-')[0] for r in (a,b)]
        if not all(x.startswith('Link') for x in pair): continue
        j = int(pair[1][4:])
        if pair[0]!=f'Link{j-1}' or j in mates: raise ValueError(pair)
        p,q = (np.array(r['params']) for r in (a,b))
        assert abs(p[3:6]@q[3:6]) > .999999 and np.linalg.norm(np.cross(p[:3]-q[:3],p[3:6]))<1e-6
        mates[j] = (p[:3]*1000,p[3:6],mate['name'])
    # Shoulder datum: project J2 onto the vertical J1 line in SW coordinates.
    p1, a1, _ = mates[1]
    shoulder = p1 + a1 * ((mates[2][0]-p1) @ a1)
    origins = [shoulder] + [mates[j][0] for j in range(1,7)]
    axes = [np.zeros(3)] + [mates[j][1] for j in range(1,7)]
    visual = [{} for _ in NAMES]
    proxies = [[] for _ in NAMES]
    def add(i,material,t,collision=None):
        visual[i].setdefault(material,[]).append(t)
        proxies[i].extend([hull(t)] if collision is None else collision)

    servos = {}
    source_faces = 0
    for name,row in sorted(meta['components'].items()):
        i = int(name[4])
        a = np.array(row['transform'])
        assert abs(a[12]-1)<1e-8
        R = a[:9].reshape(3,3)
        raw = meshes[row['mesh']].astype(float)*1000
        source_faces += len(raw)
        t = raw@R + a[9:12]*1000
        if '/SCS215_' in name:
            if 'CASE_' in name:
                key = name.split('/')[1]
                group = servos.setdefault((i,key),{})
                group[name.split('/')[-1]] = (R,t)
            continue
        if '/WJ-' in name:  # replace detailed horn machining with a smooth envelope
            t = hull(t,.25)
        add(i,'tube' if '碳管' in name else 'frame',t)
    if len(servos)!=6: raise ValueError('Expected six arm servos')
    for (i,key),cases in servos.items():
        assert len(cases)==3
        R = next(r for k,(r,_) in cases.items() if 'TOPCAB' in k)
        v = np.concatenate([t for r,t in cases.values()]).reshape(-1,3)@R.T
        block = box(v.min(0),v.max(0))@R
        add(i,'motor',block,[block])
        if i==5 and key.endswith('-2'): wrist = R
    # Fixed jaw's rear bore is along +X in the build plate. Coordinate zero is the low corner.
    assert wrist[1]@axes[6]>.999999
    basis = np.array([axes[6],-wrist[0],wrist[2]])
    mount = origins[6]+options['wrist_standoff_mm']*axes[6]
    def place(p): return (np.asarray(p)-[0,28,35.2])@basis+mount
    jaws = np.load(SRC/'jaws.npz')
    fixed = jaws['fixed'].astype(float)
    fixed -= fixed.min((0,1))
    moving = jaws['moving'].astype(float)@rot('z',-np.degrees(.015410155))
    moving -= moving.min((0,1))
    # Align the two coaxial bores, reverse the fork so the gripping faces oppose each other.
    moving -= [9.985,23.30,10.0]
    pivot = np.array(options['servo_pivot_mm'])
    origins.append(place(pivot))
    axes.append(-basis[1])
    def posed(p): return place(p@rot('x',180)@rot('y',options['closed_pitch_deg'])+pivot)
    for key,t in [('fixed',fixed),('moving',moving)]:
        write_stl(OUT/f'jaw_{key}_mm.stl',t)
    # Split housing, fingers and two fork ears so no convex volume bridges the grasp space.
    v = fixed.reshape(-1,3)
    add(6,'fixed',place(fixed),[hull(place(v[mask]),.35) for mask in (v[:,0]<=38.06,v[:,0]>=38.04)])
    # A plain bounding box clips the inside of the fork near both stops. Use a
    # relieved front corner on the illustrative motor, not a measured servo CAD.
    section = [(-12.25,-35),(11.5,-35),(11.5,6),(7.5,10),(-12.25,10)]
    motor = place(hull(pivot+np.array([[x,y,z] for x,z in section for y in (-14.5,14.5)]),.01))
    add(6,'motor',motor,[motor])
    v = moving.reshape(-1,3)
    masks = [(v[:,0]<16.5)&(v[:,1]*sign>16) for sign in (-1,1)] + [v[:,0]>=14.4]
    add(7,'moving',posed(moving),[hull(posed(v[mask]),.35) for mask in masks])
    # Apply J6 calibration *after* hull construction. Re-fitting the hull in
    # a different orientation would also change the contact and inertia model.
    clock = Rotation.from_rotvec(axes[6]*np.deg2rad(options['clocking_deg'])).as_matrix().T
    jaw_origin = origins[7]
    origins[7] = origins[6] + (jaw_origin-origins[6])@clock
    axes[7] = axes[7]@clock
    # Left shoulder: SW (X,Y,Z) -> robot (Y,-Z,-X), a proper rotation.
    # Robot +X forward, +Y left, +Z up. Choose upward positive yaw on J1.
    S = np.array([[0.,0.,-1.],[1.,0.,0.],[0.,-1.,0.]])
    assert np.isclose(np.linalg.det(S),1) and np.allclose(abs(a1 @ S), [0,0,1])
    axes[1] = np.array([-1.,0.,0.])
    # User calibration: these three logical positive directions were reversed.
    # Negate the exported joint axes, not the recorded angle values, so Arm's
    # state/action radians remain directly usable during replay.
    axis_signs = json.loads((ROOT/'sim_defaults.json').read_text(encoding='utf8'))['Link0'].get('joint_axis_signs', {})
    for joint_name, sign in axis_signs.items():
        jid = int(joint_name[1:])
        if jid not in range(1, 7) or sign not in (-1, 1):
            raise ValueError(f'Invalid joint axis sign: {joint_name}={sign}')
        axes[jid] *= sign
    def local(t,i):
        origin = jaw_origin if i==7 else origins[i]
        return (t-origin)@(clock if i>=6 else np.eye(3))@S
    links = []
    for i,name in enumerate(NAMES):
        links.append(dict(name=name,origin=(origins[i]-origins[0])@S,axis=axes[i]@S,
                          mate=mates[i][2] if 1<=i<=6 else None,
                          visual={k:local(np.concatenate(ts),i) for k,ts in visual[i].items()},
                          collision=[local(t,i) for t in proxies[i]]))
    print('SW triangles (excluding placeholder):',source_faces,'; jaw triangles:',len(fixed)+len(moving))
    return links,options


def vec(v): return ' '.join(f'{x:.10g}' for x in v)


def export(links,options):
    robot = ET.Element('robot',name='orca_left_arm')
    sub = ET.SubElement
    for key,color in COLORS.items():
        rgb = np.array(list(bytes.fromhex(color[1:])))/255
        sub(sub(robot,'material',name=key),'color',rgba=vec(rgb)+' 1')
    folder = OUT/'meshes'
    folder.mkdir(exist_ok=True)
    for i,row in enumerate(links):
        name = row['name']
        link = sub(robot,'link',name=name)
        for role,items in [('visual',row['visual'].items()),('collision',enumerate(row['collision']))]:
            for key,t in items:
                file = f'{name}_{key}.stl'
                write_stl(folder/file,t/1000)
                shape = sub(link,role)
                sub(sub(shape,'geometry'),'mesh',filename='meshes/'+file)
                if role=='visual': sub(shape,'material',name=key)
        if i:
            joint = sub(robot,'joint',name=f'J{i}' if i<7 else 'grip',type='continuous' if i<7 else 'revolute')
            sub(joint,'parent',link=links[i-1]['name'])
            sub(joint,'child',link=name)
            sub(joint,'origin',xyz=vec((row['origin']-links[i-1]['origin'])/1000))
            sub(joint,'axis',xyz=vec(row['axis']))
            if i==7: sub(joint,'limit',lower='0',upper=str(np.radians(options['preview_travel_deg'])),effort='0',velocity='1')
        print(name, 'visual',sum(map(len,row['visual'].values())), 'proxy',sum(map(len,row['collision'])))
    ET.indent(robot)
    ET.ElementTree(robot).write(OUT/'arm.urdf',encoding='utf-8',xml_declaration=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    links,options = model()
    export(links,options)
