"""Run expert demonstrations and store standalone, simulation-only trajectories."""
from contextlib import nullcontext
from datetime import date
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .calibration import NAMES
from .cameras import DEFAULT_CAMERA_MASS_G
from .engine import SUPPORTS, Twin
from .files import save_json
from .motion import trajectory
from .raw import snapshot, write_episode
from .record import recording
from .scene import HZ, TASK


def demonstrate(twin, root, video, preview, number=1):
    """Each action[i] advances qpos[i] to qpos[i+1] by 20 ms of physics."""
    if twin.hz != HZ or twin.tick != 0:
        raise ValueError("demonstrations need a reset 50 Hz twin")
    qpos = [twin.data.qpos.copy()]
    velocity = [twin.data.qvel[:7].copy()]
    actions, phases, contact_count = [], [], [len(twin.jaws)]
    forces = [[twin.block_normal_n[k] for k in SUPPORTS]]
    episode = None
    if video:
        episode = f"episode_{date.today():%Y%m%d}_{number:03}"
        directory = root / "raw" / episode
        directory.mkdir(parents=True)
        config = snapshot(twin)
        context = recording(twin, directory, preview)
    else:
        context = nullcontext()
    with context as render:
        for phase, action in trajectory(twin.kin, twin.layout):
            if render:
                render()
            twin.step(action)
            actions.append(action)
            phases.append(phase)
            qpos.append(twin.data.qpos.copy())
            velocity.append(twin.data.qvel[:7].copy())
            contact_count.append(len(twin.jaws))
            forces.append([twin.block_normal_n[k] for k in SUPPORTS])
    result = twin.result()
    filename = f"seed-{twin.layout.seed}.npz"
    state = np.asarray(qpos)
    np.savez_compressed(root / filename, time=np.arange(len(state)) / HZ, joint_names=NAMES,
                        state=state[:, :7], velocity=velocity, object_pose=state[:, 7:],
                        contacts=contact_count, support_names=SUPPORTS, block_normal_n=forces,
                        action=actions, phase=phases, task=TASK,
                        goal=twin.layout.goal, seed=str(twin.layout.seed), model_sha256=twin.digest,
                        simulated=True, camera_mass_g=twin.camera_mass_g, success=result["success"])
    if video:
        write_episode(directory, config, result, state[:-1, :7], velocity[:-1], actions)
    result.update(trajectory=filename, episode=episode)
    return result


def run(output, seed=0, count=1, *, arm_sim=None, video=True, camera_mass_g=DEFAULT_CAMERA_MASS_G):
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    dest = Path(output).absolute()
    if os.path.lexists(dest):
        raise FileExistsError(f"不会覆盖已有目录 {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with TemporaryDirectory(dir=dest.parent, prefix=".twin-") as tmp:
        root = Path(tmp)
        for i in range(count):
            twin = Twin(seed + i, arm_sim, detailed=video, camera_mass_g=camera_mass_g)
            preview = root / "preview.mp4" if video and i == 0 else None
            result = demonstrate(twin, root, video, preview, i + 1)
            results.append(result)
            status = "成功" if result["success"] else "失败"
            print(f"[{i + 1}/{count}] seed={seed + i} {status}  "
                  f"提升 {result['peak_lift_m'] * 1000:.1f} mm  "
                  f"落点误差 {result['error_xy_m'] * 1000:.1f} mm", flush=True)
        summary = dict(task=TASK, simulated=True, policy="script", hz=HZ, camera_mass_g=camera_mass_g,
                       successes=sum(r["success"] for r in results), episodes=results)
        save_json(root, "summary.json", summary)
        if os.path.lexists(dest):
            raise FileExistsError(dest)
        root.rename(dest)
    return summary
