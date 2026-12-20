"""Launch the native MuJoCo viewer, or run a headless actuator regression."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent


def load():
    m = mj.MjModel.from_xml_path(str(ROOT / 'model' / 'arm.xml'))
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key('home').id)
    mj.mj_forward(m, d)
    return m, d


def check(m, d):
    names = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'grip']
    assert m.nq == m.nv == m.nu == len(names)
    assert [m.actuator(i).name for i in range(m.nu)] == names
    assert [m.joint(i).name for i in range(m.njnt)] == names
    mesh = m.geom_type == mj.mjtGeom.mjGEOM_MESH
    assert mesh.sum() == m.nmesh == 41
    assert np.all(m.geom_contype[mesh] != 0) and np.all(m.geom_group[mesh] == 2)
    print(f'Simplified: {m.nmesh} shared meshes, {m.nmeshface} triangles')
    assert np.all(m.body_inertia[1:] > 0)
    assert d.ncon == 0
    home = d.qpos.copy()
    # Left shoulder: J1 is yaw; J6=0 is the calibrated former -90 degree pose.
    np.testing.assert_allclose(d.xaxis[m.joint('J1').id], [0,0,1], atol=1e-10)
    np.testing.assert_allclose([d.joint('J6').qpos[0], d.actuator('J6').ctrl[0]], [0,0])
    shoulder = d.body('Link0').xpos
    wrist = d.body('gripper_fixed').xpos
    np.testing.assert_allclose(wrist - shoulder, [.451855,.371007,-.015508], atol=1e-6)
    np.testing.assert_allclose(d.xaxis[m.joint('grip').id], [-.068489,-.995957,.058128], atol=1e-6)
    mj.mj_step(m, d, nstep=1000)
    np.testing.assert_allclose(d.qpos, home, atol=1e-8)
    # Exercise position servos, not direct writes to qpos. Test both jaw stops.
    for i, name in enumerate(names):
        for target in (np.deg2rad([-8,8]) if i < 6 else m.actuator_ctrlrange[i]):
            d.ctrl[:] = home
            d.ctrl[i] = target
            mj.mj_step(m, d, nstep=1500)
            err = np.max(np.abs(d.qpos - d.ctrl))
            assert np.isfinite(d.qvel).all() and err < .001, (name, target, d.qpos)
            assert not d.warning.number.any() and not d.ncon, (name, d.warning, d.ncon)
        print(f'{name}: pass')
    print(f'MuJoCo {mj.__version__}: {round(d.time/m.opt.timestep)} steps, no warnings')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='run without a window')
    args = parser.parse_args()
    model, data = load()
    if args.check:
        check(model, data)
    else:
        import mujoco.viewer
        mujoco.viewer.launch(model, data, show_left_ui=False, show_right_ui=True)
