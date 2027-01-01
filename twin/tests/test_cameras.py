"""Registration, geometry, projection and display of the two virtual USB cameras."""
from concurrent.futures import Future
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np

from twin.cameras import LENSES, calibration, renderer_for
from twin.engine import Twin
from twin.live import frame_sensor, monitor_images, monitor_stream
from twin.motion import trajectory


class MountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.twin = Twin()

    def setUp(self):
        self.twin.reset()
        self.m, self.d = self.twin.model, self.twin.data

    def test_peripheral_slots_and_alignment_with_gripper(self):
        for name in LENSES:
            plate = self.m.geom(name + "_foot")
            body = self.d.body(name + "_mount")
            rot = body.xmat.reshape(3, 3)

            def hit(x, y):
                start = body.xpos + rot @ [x / 1000, y / 1000, .005]
                return mj.mj_rayMesh(self.m, self.d, plate.id, start, -rot[:, 2]) >= 0

            self.assertFalse(hit(0, 0))
            self.assertTrue(hit(4, 0))
            for sign in (-1, 1):
                self.assertFalse(hit(10 * sign, 0))
                self.assertFalse(hit(0, 10 * sign))
                self.assertTrue(hit(0, 7 * sign))
            for i, z in enumerate((-5., 3.1)):
                bolt = self.d.geom(f"{name}_bolt{i}")
                local = rot.T @ (bolt.xpos - body.xpos) * 1000
                self.assertLess(local[1], -9)
                for a in np.linspace(0, 2 * np.pi, 32, endpoint=False):
                    self.assertFalse(hit(*(local[:2] + 1.5 * np.array([np.cos(a), np.sin(a)]))))
                if name == "wrist":
                    jaw = self.d.body("gripper_fixed")
                    tool = jaw.xmat.reshape(3, 3) @ self.twin.kin.basis
                    on_face = bolt.xpos - rot[:, 2] * local[2] / 1000
                    np.testing.assert_allclose(tool.T @ (on_face - jaw.xpos) * 1000,
                                               (31.9, 24., z), atol=1e-5)
                else:
                    self.assertLess(abs(bolt.xpos[0] - self.d.geom("rail").xpos[0]), .0015)
                    self.assertAlmostEqual(body.xpos[2], self.d.geom("rail_lip1").xpos[2] + .002)

    def test_sensors_follow_the_hardware(self):
        before = calibration(self.d)
        initial = {k: self.d.cam(k).xpos.copy() for k in LENSES}
        light = Twin(detailed=False)
        for k, lens in LENSES.items():
            np.testing.assert_allclose(light.data.cam(k).xpos, initial[k])
            np.testing.assert_allclose(light.data.cam(k).xmat, self.d.cam(k).xmat)
            cam = self.m.camera(k)
            np.testing.assert_array_equal(self.m.cam_resolution[cam.id], (lens.width, lens.height))
            self.assertAlmostEqual(cam.fovy[0], lens.fovy)
            for suffix in ("case", "foot", "rim", "glass"):
                geom = self.m.geom(k + "_" + suffix)
                self.assertTrue(geom.contype[0] and geom.conaffinity[0])
                self.assertEqual(geom.group[0], 2)
                self.assertTrue(light.model.geom(geom.name).contype[0])
            direction = -self.d.cam(k).xmat.reshape(3, 3)[:, 2]
            delta = self.d.geom(k + "_glass").xpos - initial[k]
            np.testing.assert_allclose(delta, direction * .0114, atol=1e-7)
            self.assertGreater(self.m.vis.map.znear * self.m.stat.extent, .0115)
        np.testing.assert_allclose(self.m.body_mass, light.model.body_mass)
        self.assertGreater(LENSES["chest"].fovy, LENSES["wrist"].fovy)
        self.d.qpos[5] += .3
        mj.mj_forward(self.m, self.d)
        np.testing.assert_allclose(self.d.cam("chest").xpos, initial["chest"])
        self.assertGreater(np.linalg.norm(self.d.cam("wrist").xpos - initial["wrist"]), .01)
        for k, info in calibration(self.d).items():
            np.testing.assert_allclose(info["T_parent_camera"], before[k]["T_parent_camera"], atol=1e-10)
            for field, value in info["dynamics"].items():
                np.testing.assert_allclose(value, before[k]["dynamics"][field], atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(np.array(info["T_parent_camera"])[:3, :3]), 1.)

    def test_case_and_moving_jaw_clearance(self):
        pairs = [("chest_case", "torso"), ("chest_case", "Link1_3"),
                 ("wrist_foot", "gripper_moving_0"), ("wrist_rim", "table")]
        for _, action in trajectory(self.twin.kin, self.twin.layout):
            self.twin.step(action)
            for a, b in pairs:
                self.assertGreater(mj.mj_geomDistance(self.m, self.d, self.m.geom(a).id,
                                                      self.m.geom(b).id, .05, None), 0, (a, b))

    def test_recorded_wrist_silhouette_and_chest_tabletop(self):
        self.d.qpos[6] = .259243
        mj.mj_forward(self.m, self.d)
        with renderer_for(self.m) as renderer:
            obs = self.twin.observe(renderer)
        image = obs["observation.images.wrist"].astype(int)
        red, green, blue = image[479].T
        fixed = np.flatnonzero(red > green * 1.4)
        moving = np.flatnonzero((green > red * 1.5) & (green > blue))
        # Back-project the full sensor to row 213 of the old centred 640x480 crop.
        x = (np.array([fixed[-1], moving[0]]) - 960) / 2.25 + 320
        np.testing.assert_allclose(x, [247, 385], atol=12)
        with mj.Renderer(self.m, width=480, height=360) as small:
            with self.assertRaisesRegex(ValueError, "1920x1080"):
                self.twin.observe(small)
        chest = obs["observation.images.chest"]
        red, green, blue = chest[654:930, 660:1200].astype(float).transpose(2, 0, 1)
        self.assertGreater((red > 2 * green).sum(), 500)
        self.assertGreater((blue > 2 * red).sum(), 4000)

    def test_live_monitors_use_the_same_state_and_fit_the_viewport(self):
        before = self.d.qpos.copy()
        frame = ("overview", 20, 50, 1110, 730)
        with renderer_for(self.m) as renderer:
            images = monitor_images(frame, renderer, self.d)
            self.assertEqual(monitor_images((None, 0, 0, 10, 18), renderer, self.d), [])
        np.testing.assert_array_equal(self.d.qpos, before)
        self.assertEqual(len(images), 2)
        self.assertGreater(images[0][0].bottom, images[1][0].bottom + images[1][0].height)
        for rect, image in images:
            self.assertEqual(image.shape, (rect.height, rect.width, 3))
            self.assertEqual(rect.width * 9, rect.height * 16)
            self.assertGreater(image.std(), 15)
            self.assertGreaterEqual(rect.bottom, frame[2])
            self.assertLessEqual(rect.left + rect.width, frame[1] + frame[3])
            self.assertLessEqual(rect.bottom + rect.height, frame[2] + frame[4])

    @patch("twin.live.ThreadPoolExecutor")
    def test_monitor_discards_stale_frames_and_does_not_queue_during_a_stall(self, pool):
        worker = pool.return_value.__enter__.return_value
        stale, fresh = Future(), Future()
        worker.submit.side_effect = [Mock(), stale, fresh, Mock()]
        window = Mock()
        frame = ("overview", 0, 0, 900, 600)
        with monitor_stream(self.m) as refresh:
            refresh(window, frame, self.twin, paused=False, changed=True)
            frozen = worker.submit.call_args.args[-1]
            before = self.d.qpos.copy()
            for _ in range(6):
                self.twin.step(self.d.ctrl.copy())
                refresh(window, frame, self.twin, paused=False, changed=False)
            np.testing.assert_array_equal(frozen.qpos, before)
            self.assertNotEqual(self.d.time, frozen.time)
            self.assertEqual(worker.submit.call_count, 2)  # renderer and a single pair
            self.twin.reset()
            stale.set_result(["old"])
            refresh(window, frame, self.twin, paused=True, changed=True)
            window.set_images.assert_not_called()
            fresh.set_result(["new"])
            refresh(window, frame, self.twin, paused=True, changed=False)
            window.set_images.assert_called_once_with(["new"])
            self.assertEqual(worker.submit.call_count, 3)

    def test_live_view_keeps_sensor_aspect(self):
        window = SimpleNamespace(lock=nullcontext, cam=mj.MjvCamera(), set_images=Mock(), clear_images=Mock())
        window.cam.type = mj.mjtCamera.mjCAMERA_FIXED
        key = None
        for name, width, height in (("wrist", 1400, 690), ("chest", 900, 800)):
            window.viewport = mj.MjrRect(0, 0, width, height)
            window.cam.fixedcamid = self.m.camera(name).id
            key = frame_sensor(window, self.m, key)
            bars = window.set_images.call_args.args[0]
            w, h = LENSES[name].fit(width, height)
            self.assertEqual(w * h + sum(im.shape[0] * im.shape[1] for _, im in bars), width * height)
            f = height / (2 * np.tan(np.deg2rad(self.m.camera(name).fovy[0]) / 2))
            self.assertAlmostEqual(f * LENSES[name].height / h, LENSES[name].focal_px)
        window.cam.type = mj.mjtCamera.mjCAMERA_FREE
        frame_sensor(window, self.m, key)
        window.clear_images.assert_called_once()
        self.assertAlmostEqual(self.m.camera("chest").fovy[0], LENSES["chest"].fovy)
