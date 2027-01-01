"""Camera inertia, servo load and collision checks on the compiled model."""
import unittest

import mujoco as mj
import numpy as np

from twin.cameras import LENSES, calibration
from twin.engine import Twin


class PayloadTests(unittest.TestCase):
    def test_payload_properties_and_servo_response(self):
        torque, inertia, sag = [], [], []
        for grams in (20., 40.):
            twin = Twin(detailed=False, camera_mass_g=grams)
            m, d = twin.model, twin.data
            for name, params in calibration(d).items():
                props = params["dynamics"]
                self.assertAlmostEqual(props["mass_kg"], grams / 1000)
                self.assertAlmostEqual(m.body(name + "_mount").mass[0], grams * .00025)
                self.assertAlmostEqual(m.body(name + "_head").mass[0], grams * .00075)
                self.assertTrue((np.linalg.eigvalsh(props["inertia_com_parent_kg_m2"]) > 0).all())
                self.assertEqual(m.body(name + "_mount").weldid[0], m.body(params["parent"]).weldid[0])
            full_mass = np.empty((m.nv, m.nv))
            mj.mj_fullM(m, d, full_mass)
            inertia.append(full_mass.diagonal().copy())
            torque.append((d.qfrc_bias - d.qfrc_gravcomp)[:7].copy())
            self.assertAlmostEqual(torque[-1][6], 0., places=10)
            self.assertGreater(torque[-1][1], .03)
            target = d.qpos[:7].copy()
            # The script holds this pose by offsetting the position targets.
            np.testing.assert_allclose((d.ctrl - target) * m.actuator_gainprm[:, 0], torque[-1], atol=1e-11)
            for _ in range(twin.hz):
                twin.step(d.ctrl.copy())
            np.testing.assert_allclose(d.qpos[:7], target, atol=1e-8)
            # Raw commands must still experience the full load.
            for _ in range(twin.hz):
                twin.step(target)
            sag.append(np.linalg.norm(d.qpos[:6] - target[:6]))
        self.assertTrue(np.all(inertia[1][:6] > inertia[0][:6]))
        np.testing.assert_allclose(inertia[1][6:], inertia[0][6:])
        np.testing.assert_allclose(torque[1], 2 * torque[0], atol=1e-10)
        self.assertGreater(sag[1], 1.9 * sag[0])
        self.assertGreater(sag[0], 1e-4)
        for bad in (0, -1, np.inf, np.nan, True):
            with self.assertRaisesRegex(ValueError, "camera_mass_g"):
                Twin(camera_mass_g=bad)

    def test_glass_impacts_repel_the_object_and_fail_the_trial(self):
        twin = Twin(detailed=False)
        for name in LENSES:
            twin.reset()
            d = twin.data
            camera = d.cam(name)
            axes = camera.xmat.reshape(3, 3)
            normal = -axes[:, 2]
            # Overlap the edge of the glass by 0.75 mm, clear of the fingers.
            d.qpos[7:10] = d.geom(name + "_glass").xpos + .01935 * normal + .016 * axes[:, 1]
            mj.mju_mat2Quat(d.qpos[10:14], camera.xmat)
            mj.mj_forward(twin.model, d)
            twin.step(d.ctrl.copy())
            result = twin.result()
            pair = f"brick / {name}_glass"
            self.assertEqual(result["collisions"][pair], 0.)
            self.assertGreater(result["camera_peak_normal_n"][pair], 0.)
            self.assertGreater(normal @ d.qvel[7:10], 0.)
            self.assertFalse(twin.jaws)
            self.assertFalse(result["success"])
        twin.reset()
        self.assertFalse(twin.result()["camera_peak_normal_n"])

    def test_wrist_case_hits_table_without_a_finger_strike(self):
        twin = Twin()
        # In this pose only the camera housing touches the tabletop.
        pose = [.054904, -.737915, -.041443, -.923290, -.908851, .488217, .574385]
        twin.data.qpos[:7] = pose
        mj.mj_forward(twin.model, twin.data)
        twin.step(pose)
        pair = "table / wrist_case"
        self.assertEqual(twin.collisions, {pair: 0.})
        self.assertGreater(twin.camera_peak_normal_n[pair], 0.)
        self.assertFalse(twin.result()["success"])
