"""Fixed-step simulation, contact checks and policy interface. No device I/O."""
from dataclasses import asdict

import mujoco as mj
import numpy as np

from .cameras import DEFAULT_CAMERA_MASS_G, VIEWS, render_rgb
from .motion import HOME, Kinematics, OPEN
from .scene import BIN_RADIUS, HALF, HZ, SUBSTEPS, TASK, Layout, build

JAWS = ("gripper_fixed", "gripper_moving")
SUPPORTS = (*JAWS, "table", "base")


class Twin:
    def __init__(self, seed=0, arm_sim=None, *, detailed=True, hz=HZ, camera_mass_g=DEFAULT_CAMERA_MASS_G):
        if type(hz) is not int or hz not in (20, 25, 50):
            raise ValueError("expected 20, 25 or 50 Hz")
        self.hz = hz
        self.substeps = HZ * SUBSTEPS // hz
        self.layout = Layout.sample(seed)
        self.model, basis, self.config, self.digest = build(
            self.layout, arm_sim, detailed=detailed, camera_mass_g=camera_mass_g)
        self.camera_mass_g = camera_mass_g
        self.kin = Kinematics(self.model, basis)
        self.data = mj.MjData(self.model)
        self.limits = self.model.actuator_ctrlrange.copy()
        self.block = self.data.body("block")
        # Pool all the treads on one finger. Two contacts on the same side
        # cannot establish a pinch.
        self._support_by_id = {self.model.geom(k).id: k for k in ("table", "base")}
        for i in range(self.model.ngeom):
            geom = self.model.geom(i)
            for jaw in JAWS:
                if geom.name.startswith(jaw + "_tread_"):
                    self._support_by_id[i] = jaw
        self.reset()

    @property
    def time(self):
        return self.tick / self.hz

    @property
    def settled_s(self):
        return max(0, self.stable - 1) / self.hz

    def _target(self, action):
        values = np.asarray(action)
        if (values.shape != (7,) or values.dtype.kind not in "iuf" or not np.isfinite(values).all()
                or (values < self.limits[:, 0]).any() or (values > self.limits[:, 1]).any()):
            raise ValueError("expected seven finite absolute joint targets in calibrated ranges (rad)")
        return values

    def reset(self):
        initial = self.kin.inverse(HOME)
        home = self._target(np.append(initial, OPEN))
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = home
        self.data.ctrl[:] = np.append(self.kin.loaded_target(initial), OPEN)
        # Settle the free block on the table before the first sampled frame.
        mj.mj_step(self.model, self.data, nstep=round(.1 / self.model.opt.timestep))
        self.data.time = 0.
        mj.mj_forward(self.model, self.data)
        self.tick = self.stable = 0
        self.peak_lift = 0.
        self.collisions = {}
        self.camera_peak_normal_n = {}
        self.events = {}
        self._contacts(self.time)
        return self.observe()

    def observe(self, renderer=None):
        """No object ground truth, future commands or direct references to physics state."""
        obs = {"timestamp": self.time, "task": TASK,
               "observation.state": self.data.qpos[:7].astype(np.float32),
               "observation.velocity": self.data.qvel[:7].astype(np.float32)}
        if renderer is not None:
            for name in VIEWS:
                obs["observation.images." + name] = render_rgb(renderer, self.data, name)
        return obs

    def _contacts(self, time):
        self.block_normal_n = dict.fromkeys(SUPPORTS, 0.)
        wrench = np.empty(6)
        forces = {}
        for i, contact in enumerate(self.data.contact):
            if contact.efc_address < 0:
                continue
            a, b = self.model.geom(contact.geom1), self.model.geom(contact.geom2)
            if b.name == "brick":
                a, b = b, a
            if a.name == "brick":
                support = self._support_by_id.get(b.id)
                if support is not None:
                    mj.mj_contactForce(self.model, self.data, i, wrench)
                    self.block_normal_n[support] += float(wrench[0])
                    continue
                if b.name.startswith("rim"):
                    continue
            pair = " / ".join(sorted((a.name, b.name)))
            self.collisions.setdefault(pair, time)
            if a.name.startswith(("chest_", "wrist_")) or b.name.startswith(("chest_", "wrist_")):
                mj.mj_contactForce(self.model, self.data, i, wrench)
                forces[pair] = forces.get(pair, 0.) + float(wrench[0])
        for pair, force in forces.items():
            self.camera_peak_normal_n[pair] = max(force, self.camera_peak_normal_n.get(pair, 0.))
        self.jaws = {jaw for jaw in JAWS if self.block_normal_n[jaw] > 0}
        return self.block_normal_n["base"] > 0

    def _score(self, supported):
        pos = self.block.xpos
        lift = float(pos[2] - self.layout.pick[2])
        self.peak_lift = max(self.peak_lift, lift)
        if len(self.jaws) == 2:
            self.events.setdefault("grasp", self.time)
            if lift >= .055:
                self.events.setdefault("lift", self.time)
        # Check the complete oriented footprint and support, not just the centre point.
        extent = abs(self.block.xmat.reshape(3, 3)) @ HALF
        inside = (abs(pos[:2] - self.layout.goal[:2]) + extent[:2] <= BIN_RADIUS).all()
        if "lift" in self.events and not self.jaws and self.data.qpos[6] > .5:
            self.events.setdefault("release", self.time)
            if (supported and inside and np.linalg.norm(self.data.qvel[7:10]) < .015
                    and np.linalg.norm(self.data.qvel[10:]) < .4):
                self.stable += 1
                if self.settled_s >= .5:
                    self.events.setdefault("settle", self.time)
                return
        self.stable = 0

    def step(self, action):
        """Apply one absolute position target, checking contacts every 2 ms."""
        data = self.data
        data.ctrl[:] = self._target(action)
        for i in range(self.substeps):
            mj.mj_step(self.model, data)
            self._contacts((self.tick * self.substeps + i) * self.model.opt.timestep)
        self.tick += 1
        mj.mj_forward(self.model, data)
        if (data.warning.number.any() or not np.isfinite(data.qpos).all()
                or not np.isfinite(data.qvel).all()):
            raise RuntimeError("MuJoCo instability or resource limit")
        self._score(self._contacts(self.time))
        return self.observe()

    def result(self):
        return dict(success=self.settled_s >= .5 and not self.collisions,
                    layout=asdict(self.layout), model_sha256=self.digest, mujoco=mj.__version__,
                    seconds=self.time, events=dict(self.events), collisions=dict(self.collisions),
                    camera_mass_g=self.camera_mass_g, camera_peak_normal_n=dict(self.camera_peak_normal_n),
                    peak_lift_m=self.peak_lift, settled_s=self.settled_s,
                    final_xyz=self.block.xpos.tolist(),
                    error_xy_m=float(np.linalg.norm(self.block.xpos[:2] - self.layout.goal[:2])))
