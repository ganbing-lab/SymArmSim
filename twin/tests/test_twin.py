"""Integration tests using the real Arm-Sim assets and MuJoCo. No devices."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from twin.batch import run
from twin.engine import Twin
from twin.motion import trajectory
from twin.policy import rollout
from twin.scene import HALF, Layout, HZ


class TwinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = Twin(seed=0)
        cls.plan = list(trajectory(cls.sim.kin, cls.sim.layout))

    def setUp(self):
        self.sim.reset()

    def test_left_flank_and_front_worktop(self):
        m, d = self.sim.model, self.sim.data
        np.testing.assert_allclose(d.body("Link0").xmat.reshape(3, 3), np.eye(3), atol=1e-9)
        mount = d.geom("mount")
        np.testing.assert_allclose(mount.xmat.reshape(3, 3)[:, 1], [0, 1, 0])
        surface = mount.xpos[1] + m.geom("mount").size[1]
        # Both the visual and the physical bottom of Link0 must meet the belt.
        for name in ("Link0_frame", "Link0_1"):
            mesh = m.mesh(name)
            idx, = np.flatnonzero((m.geom_type == mj.mjtGeom.mjGEOM_MESH) & (m.geom_dataid == mesh.id))
            start = mesh.vertadr[0]
            points = (m.mesh_vert[start:start + mesh.vertnum[0]] @ d.geom_xmat[idx].reshape(3, 3).T
                      + d.geom_xpos[idx])
            self.assertAlmostEqual(points[:, 1].min(), surface, places=6)
            face = points[np.isclose(points[:, 1], surface, atol=1e-6)]
            np.testing.assert_allclose(np.ptp(face[:, [0, 2]], axis=0), [.080, .068], atol=1e-6)
        waist = d.body("waist").xpos
        self.assertGreater(surface, waist[1])
        self.assertAlmostEqual(waist[1], d.geom("table").xpos[1])
        self.assertGreater(d.geom("table").xpos[0] - m.geom("table").size[0], waist[0] + .14)
        self.assertEqual(m.neq, 0)
        self.assertEqual(m.joint("object").type[0], mj.mjtJoint.mjJNT_FREE)
        self.assertAlmostEqual(m.body("block").mass[0], .025)

    def test_kinematics_independent_and_calibrated(self):
        t = self.sim
        before = t.data.qpos.copy()
        for _, q in self.plan[::45]:
            p, rot = t.kin.forward(q[:6])
            solved = t.kin.inverse(p, rot, q[:6] + .05)
            np.testing.assert_allclose(solved, q[:6], atol=1e-5)
        np.testing.assert_array_equal(t.data.qpos, before)
        np.testing.assert_allclose(t.limits[1], np.array([-2048, 2047]) * 1.5708 / 4095)
        np.testing.assert_allclose(t.model.jnt_range[:7], t.limits)
        with self.assertRaises(ValueError):
            t.kin.inverse([8., 0., 1.])
        with self.assertRaises(ValueError):
            t.kin.inverse([0, 0, 0], -np.eye(3))

    def test_invalid_action_does_not_advance_time(self):
        for bad in ([0.] * 6, [0.] * 8, [None] * 7, [np.nan] * 7, [np.inf] * 7,
                    [0.] * 6 + [-.01], [0.] * 6 + [1.], [1.] + [0.] * 6):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.sim.step(bad)
        self.assertEqual(self.sim.data.time, 0)

    def test_repeatable_scene_and_fixed_start(self):
        self.assertEqual(Layout.sample(123), Layout.sample(123))
        self.assertNotEqual(Layout.sample(0), Layout.sample(1))
        other = Twin(seed=13, detailed=False)
        np.testing.assert_allclose(other.data.qpos[:7], self.sim.data.qpos[:7])
        self.assertFalse(np.array_equal(other.data.qpos[7:], self.sim.data.qpos[7:]))
        self.assertFalse(other.collisions)
        with self.assertRaises(ValueError):
            Layout.sample(-1)
        with TemporaryDirectory() as directory, self.assertRaisesRegex(FileNotFoundError, "arm-sim"):
            Twin(arm_sim=directory)

    def test_physical_lift_and_release(self):
        t = self.sim
        for phase, q in self.plan:
            t.step(q)
            if phase == "carry":
                self.assertEqual(len(t.jaws), 2)
                self.assertGreater(t.block.xpos[2] - t.layout.pick[2], .075)
        result = t.result()
        self.assertTrue(result["success"], result)
        self.assertEqual(list(result["events"]), ["grasp", "lift", "release", "settle"])
        self.assertFalse(result["collisions"])
        self.assertLess(result["error_xy_m"], .015)
        self.assertGreater(result["settled_s"], .5)
        self.assertAlmostEqual(t.data.time, len(self.plan) / HZ)
        t.reset()
        self.assertEqual(t.events, {})
        self.assertFalse(t.result()["success"])

    def test_contacts_reach_the_rendered_fingers_and_tray_before_release(self):
        t = self.sim
        m, d = t.model, t.data
        # Use the original display STLs here, independent of any collision hulls.
        meshes = []
        for name in ("gripper_fixed_fixed", "gripper_moving_moving"):
            mesh = m.mesh(name)
            index, = np.flatnonzero((m.geom_type == mj.mjtGeom.mjGEOM_MESH) & (m.geom_dataid == mesh.id))
            start = mesh.vertadr[0]
            meshes.append((d.geom(index), m.mesh_vert[start:start + mesh.vertnum[0]]))

        weight = -m.body("block").mass[0] * m.opt.gravity[2]
        self.assertAlmostEqual(t.block_normal_n["table"], weight, places=5)
        checked = 0
        for phase, action in self.plan:
            if phase == "release":
                self.assertGreater(t.block_normal_n["base"], 0.)
            t.step(action)
            if len(t.jaws) != 2:
                continue
            for geom, vertices in meshes:
                world = vertices @ geom.xmat.reshape(3, 3).T + geom.xpos
                local = (world - t.block.xpos) @ t.block.xmat.reshape(3, 3)
                # At least one visible vertex touches the oriented box within
                # 0.05 mm. Allow up to 0.25 mm of soft contact compression.
                gap = np.max(np.abs(local) - HALF, axis=1).min()
                self.assertLessEqual(gap, .00005, t.time)
                self.assertGreater(gap, -.00025, t.time)
            checked += 1
        self.assertGreater(checked, 200)
        self.assertAlmostEqual(t.block_normal_n["base"], weight, places=5)
        self.assertFalse(t.jaws)

    def test_continuous_support_at_physics_rate(self):
        t = self.sim
        m, d = t.model, t.data
        brick = m.geom("brick").id
        weight = -m.body("block").mass[0] * m.opt.gravity[2]
        contacts = t._contacts
        seen = set()
        wrench = np.empty(6)

        def observe_support(time):
            on_tray = contacts(time)
            seen.add(round(time / m.opt.timestep))
            if not on_tray and t.block_normal_n["table"] == 0.:
                self.assertEqual(len(t.jaws), 2, time)
                # Transform each contact force, including friction, into world Z.
                # The two lateral clamping forces cannot be summed as support.
                up = 0.
                for i, contact in enumerate(d.contact):
                    if contact.efc_address < 0 or brick not in contact.geom:
                        continue
                    mj.mj_contactForce(m, d, i, wrench)
                    sign = 1 if brick == contact.geom2 else -1
                    up += sign * (contact.frame.reshape(3, 3)[:, 2] @ wrench[:3])
                self.assertGreater(up, 0., time)
                self.assertAlmostEqual(up, weight + m.body("block").mass[0] * d.qacc[9],
                                       delta=weight * .01, msg=time)
            return on_tray

        with patch.object(t, "_contacts", observe_support):
            for _, action in self.plan:
                t.step(action)
        self.assertEqual(seen, set(range(len(self.plan) * t.substeps + 1)))

    def test_old_hollow_grasp_has_no_support(self):
        t = self.sim
        d = t.data
        for _, action in self.plan[:294]:
            t.step(action)
        # The previous single hull held the block at 0.377 rad despite
        # several millimetres of daylight on each side. It must fall freely.
        d.qpos[6] = .377
        d.qpos[7] += .0035
        d.qvel[:] = 0.
        mj.mj_forward(t.model, d)
        start_z = t.block.xpos[2]
        t.step(d.qpos[:7].copy())
        self.assertFalse(t.jaws)
        self.assertFalse(any(t.block_normal_n.values()))
        self.assertLess(t.block.xpos[2], start_z - .001)
        self.assertAlmostEqual(d.qvel[9], t.model.opt.gravity[2] / HZ, places=6)

    def test_open_gripper_early_drop_and_table_strike_fail(self):
        t = self.sim
        for failure in ("open", "drop", "strike"):
            with self.subTest(failure=failure):
                t.reset()
                for phase, action in self.plan:
                    q = action.copy()
                    if failure == "open" or (failure == "drop" and "lift" in t.events):
                        q[6] = .63
                    if failure == "strike" and phase == "descend":
                        q[1] -= .13
                    t.step(q)
                    if t.collisions:
                        break
                self.assertFalse(t.result()["success"])
                if failure == "open":
                    self.assertNotIn("lift", t.events)
                elif failure == "drop":
                    self.assertIn("release", t.events)
                    self.assertFalse(t.collisions)
                else:
                    self.assertTrue(any("table" in k for k in t.collisions))

    def test_closed_loop_inputs_and_cadence(self):
        times = []

        def policy(obs):
            self.assertEqual(set(obs), {"timestamp", "task", "observation.state", "observation.velocity"})
            self.assertTrue(np.isfinite(obs["observation.state"]).all())
            times.append(obs["timestamp"])
            action = obs["observation.state"].copy()
            obs["observation.state"][:] = np.nan
            return action

        result = rollout(lambda: policy, steps=5, images=False)
        self.assertFalse(result["success"])
        np.testing.assert_allclose(times, np.arange(5) / 25)
        self.assertAlmostEqual(result["seconds"], .2)
        times.clear()
        result = rollout(lambda: policy, steps=5, hz=20, images=False)
        np.testing.assert_allclose(times, np.arange(5) / 20)
        self.assertAlmostEqual(result["seconds"], .25)
        with self.assertRaises(ValueError):
            rollout(lambda: policy, hz=0)

    def test_headless_batch_and_replay(self):
        with TemporaryDirectory() as work, patch.dict("sys.modules", {"serial": None, "collect": None, "train": None}), \
                patch("cv2.VideoCapture", side_effect=AssertionError), \
                patch("mujoco.Renderer", side_effect=AssertionError):
            root = Path(work) / "states"
            report = run(root, seed=42, count=2, video=False, camera_mass_g=32.)
            self.assertEqual(report["successes"], 2)
            self.assertFalse((root / "raw").exists())
            self.assertEqual(json.loads((root / "summary.json").read_text(encoding="utf8"))["hz"], HZ)
            with np.load(root / "seed-42.npz", allow_pickle=False) as episode:
                self.assertTrue(episode["simulated"])
                self.assertEqual(report["camera_mass_g"], 32.)
                self.assertEqual(episode["camera_mass_g"], 32.)
                t = Twin(seed=42, detailed=False, camera_mass_g=float(episode["camera_mass_g"]))
                self.assertEqual(t.digest, str(episode["model_sha256"]))
                state = [t.data.qpos.copy()]
                np.testing.assert_array_equal(episode["support_names"],
                                              ["gripper_fixed", "gripper_moving", "table", "base"])
                forces = [list(t.block_normal_n.values())]
                for q in episode["action"]:
                    t.step(q)
                    state.append(t.data.qpos.copy())
                    forces.append(list(t.block_normal_n.values()))
                np.testing.assert_allclose(episode["block_normal_n"], forces)
                np.testing.assert_array_equal((episode["block_normal_n"][:, :2] > 0).sum(axis=1),
                                              episode["contacts"])
                np.testing.assert_allclose(state, np.column_stack([episode["state"], episode["object_pose"]]))
                np.testing.assert_allclose(episode["time"], np.arange(len(state)) / HZ)
                self.assertTrue(t.result()["success"])
            with self.assertRaises(FileExistsError):
                run(root, video=False)
            with patch("twin.batch.demonstrate", side_effect=OSError("disk full")), self.assertRaises(OSError):
                run(Path(work) / "interrupted", video=False)
            self.assertEqual(list(Path(work).iterdir()), [root])
