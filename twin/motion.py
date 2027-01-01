"""Kinematics and a deterministic, privileged-state demonstration policy."""
import mujoco as mj
import numpy as np

from .scene import HALF

# Approach target in the tool basis, before closing on the 22 mm block.
TCP = np.array([.102, 0, .006])
# Lean toward the midline while keeping the closing direction parallel to X.
S, C = np.sin(.285), np.cos(.285)
DOWN = np.array([[0., 0, 1], [-S, C, 0], [-C, -S, 0]])
OPEN, CLOSE = .63, .19
HOME = np.array([.45, .05, .672])
INITIAL = [.6, .35, -.2, -1.25, -.5, 1.]


class Kinematics:
    """Use a separate data buffer so planning never moves the simulated arm."""

    def __init__(self, model, basis):
        self.model = model
        self.basis = basis
        self.data = mj.MjData(model)
        self.wrist = self.data.body("gripper_fixed")
        self.limits = model.jnt_range[:6].copy()

    def forward(self, joints):
        q = np.asarray(joints, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("six finite joint angles required")
        self.data.qpos[:6] = q
        mj.mj_kinematics(self.model, self.data)
        rot = self.wrist.xmat.reshape(3, 3) @ self.basis
        return self.wrist.xpos + rot @ TCP, rot

    def loaded_target(self, joints):
        """Bias script servo targets by the static wrist payload torque divided by kp."""
        self.forward(joints)
        mj.mj_comPos(self.model, self.data)
        mount = self.model.body("wrist_mount")
        jac = np.empty((3, self.model.nv))
        mj.mj_jacSubtreeCom(self.model, self.data, jac, mount.id)
        torque = -mount.subtreemass[0] * jac[:, :6].T @ self.model.opt.gravity
        return np.clip(joints + torque / self.model.actuator_gainprm[:6, 0], *self.limits.T)

    def inverse(self, point, rotation=DOWN, initial=INITIAL):
        """Damped least squares with position in metres and orientation in radians."""
        point, rotation = np.asarray(point, float), np.asarray(rotation, float)
        if (point.shape != (3,) or not np.isfinite(point).all() or rotation.shape != (3, 3)
                or not np.allclose(rotation.T @ rotation, np.eye(3)) or np.linalg.det(rotation) < 0):
            raise ValueError("expected a position and a proper rotation")
        q = np.asarray(initial, float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("six finite initial angles required")
        q = np.clip(q, *self.limits.T)
        jac = np.empty((6, self.model.nv))
        quat, angular = np.empty(4), np.empty(3)
        for _ in range(60):
            pos, rot = self.forward(q)
            mj.mju_mat2Quat(quat, (rotation @ rot.T).ravel())
            mj.mju_quat2Vel(angular, quat, 1.)
            error = np.concatenate((point - pos, .15 * angular))
            if np.linalg.norm(error) < 1e-7:
                return q
            mj.mj_comPos(self.model, self.data)
            mj.mj_jac(self.model, self.data, jac[:3], jac[3:], pos, self.wrist.id)
            jac[3:] *= .15
            j = jac[:, :6]
            delta = np.linalg.solve(j.T @ j + 5e-5 * np.eye(6), j.T @ error)
            q = np.clip(q + delta / max(1., np.max(abs(delta)) / .28), *self.limits.T)
        raise ValueError(f"IK did not converge within joint limits for {point}")


def trajectory(kin, layout):
    """Quintic Cartesian interpolants with pauses for the position servos to settle."""
    pick, goal = np.array(layout.pick), np.array(layout.goal)
    high = pick + [0, 0, .087]
    over = np.array([*goal[:2], high[2]])
    # The moving jaw seats the 22 mm block against the fixed tread at -7.9 mm.
    # Offset that shift and settle the weight on the tray before opening.
    held_center = HALF[0] - .0079
    drop = goal + [TCP[2] - held_center, 0., .0002]
    clear = drop + [-.006, 0, 0]
    stages = [
        ("approach", 15, HOME, OPEN),
        ("approach", 48, high, OPEN),
        ("approach", 18, high, OPEN),
        ("descend", 50, pick, OPEN),
        ("descend", 23, pick, OPEN),
        ("close", 23, pick, CLOSE),
        ("close", 13, pick, CLOSE),
        ("lift", 65, high, CLOSE),
        ("lift", 20, high, CLOSE),
        ("carry", 83, over, CLOSE),
        ("carry", 25, over, CLOSE),
        ("lower", 33, drop, CLOSE),
        ("lower", 18, drop, CLOSE),
        ("release", 20, drop, OPEN),
        ("release", 13, clear, OPEN),
        ("release", 12, clear, OPEN),
        ("retreat", 35, over, OPEN),
        ("retreat", 20, over, OPEN),
    ]
    start, grip = HOME, OPEN
    q = kin.inverse(HOME)
    for phase, ticks, end, opening in stages:
        moving = not np.array_equal(start, end)
        for tick in range(1, ticks + 1):
            u = tick / ticks
            t = u ** 3 * (10 - 15 * u + 6 * u ** 2)
            if moving:
                q = kin.inverse(start + t * (end - start), initial=q)
            yield phase, np.append(kin.loaded_target(q), grip + t * (opening - grip))
        start, grip = end, opening
