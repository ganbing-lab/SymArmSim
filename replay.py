"""Replay Arm training samples on the simplified left arm, without hardware access."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from queue import SimpleQueue
import sys
import time

import mujoco as mj
import numpy as np

from simulate import ROOT, load
from twin.calibration import JOINTS, NAMES, limits_from_snapshot

COLUMNS = NAMES


def _workspace(checkout):
    # A linked checkout points to its administrative directory. Git resolves
    # gitdir relative to the checkout and commondir relative to gitdir.
    link = checkout / '.git'
    if link.is_file():
        try:
            record = link.read_text(encoding='utf-8').strip()
            if record.startswith('gitdir: '):
                admin = checkout / record[len('gitdir: '):]
                common = (admin / 'commondir').read_text(encoding='utf-8').strip()
                git = (admin / common).resolve()
                if git.name == '.git' and git.is_dir():
                    return git.parent.parent
        except (OSError, ValueError, RuntimeError):
            pass
    return checkout.parent


def core_directory(root):
    sibling = root.parent / 'Arm-Core'
    if sibling.is_dir():
        return sibling
    parent = _workspace(root)
    core = parent / 'Arm-Core'
    legacy = parent / 'Arm'
    if not core.exists() and (legacy / 'train/convert/align.py').is_file():
        return legacy
    return core


ARM = core_directory(ROOT)
DEFAULT_DATA = ARM / 'dataset' / 'raw'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def recordings(folder):
    """Only published, training-eligible v2 episodes. Full validation runs at load."""
    for path in sorted(folder.glob('*/meta.json')):
        try:
            meta = read_json(path)
            if (meta.get('schema_version') == 2 and meta.get('training_candidate')
                    and meta.get('joint_sample_source') == 'encoder'
                    and read_json(path.parent/'quality.json').get('valid')):
                yield path.parent
        except (OSError, ValueError) as exc:
            print(f'Skipping {path.parent.name}: {exc}', file=sys.stderr)


@dataclass
class Episode:
    name: str
    times: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    bounds: np.ndarray
    fps: float

    @property
    def duration(self):
        return self.times[-1] + 1/self.fps

    @classmethod
    def read(cls, folder):
        # Reuse the exact training grid, camera matching, command lookahead and
        # validation from the sibling project, not an independent CSV resampler.
        if not (ARM/'train/convert/align.py').is_file():
            raise FileNotFoundError(f'Arm training converter not found under {ARM}')
        if str(ARM) not in sys.path:
            sys.path.append(str(ARM))
        from train.convert.align import training_rows
        rows = list(training_rows(folder))
        config = read_json(folder/'config.json')
        bounds = limits_from_snapshot(config)
        fps = float(read_json(folder/'meta.json')['fps'])
        def column(name):
            return np.asarray([row[name] for row in rows], dtype=float)
        t = column('timestamp')
        if not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError('Invalid training timestamps')
        def positions(key):
            q = column(key)
            if q.shape != (len(t),7) or not np.isfinite(q).all():
                raise ValueError(f'Invalid {key} samples')
            clipped = np.clip(q, bounds[:,0], bounds[:,1])
            if np.max(np.abs(q-clipped)) > 1e-6:
                raise ValueError(f'{key} exceeds recorded servo limits')
            return clipped  # tolerate only CSV round-off at an endpoint
        return cls(folder.name, t-t[0], positions('state'), positions('action'), bounds, fps)


class Playback:
    def __init__(self, model, data, episode, mode):
        self.m, self.d, self.ep, self.mode = model, data, episode, mode
        if ([model.joint(i).name for i in range(model.njnt)] != JOINTS or
                [model.actuator(i).name for i in range(model.nu)] != JOINTS):
            raise ValueError('MuJoCo joint/actuator order does not match Arm')
        if mode not in ('action', 'state'):
            raise ValueError(f'Unknown replay mode: {mode}')
        model.jnt_range[:] = model.actuator_ctrlrange[:] = episode.bounds
        self.dt = model.opt.timestep
        # Round absolute times, not each interval: no 30 Hz / 500 Hz drift.
        self.ticks = np.rint(np.r_[episode.times, episode.duration]/self.dt).astype(int)
        if np.any(np.diff(self.ticks) <= 0):
            raise ValueError('Training times are closer than the simulation timestep')
        self.reset()

    def reset(self):
        mj.mj_resetData(self.m, self.d)
        self.index = self.tick = 0
        self.d.qpos[:] = self.ep.states[0]
        self.d.ctrl[:] = self.ep.actions[0] if self.mode == 'action' else self.ep.states[0]
        mj.mj_forward(self.m, self.d)

    def advance(self, seconds):
        """Advance on the original time grid, holding the last value across gaps."""
        target = max(0, min(round(seconds/self.dt), self.ticks[-1]))
        if target < self.tick:
            self.reset()
        if self.mode == 'state':
            self.index = min(np.searchsorted(self.ticks, target, side='right')-1, len(self.ep.times)-1)
            self.d.qpos[:] = self.d.ctrl[:] = self.ep.states[self.index]
            self.d.qvel[:] = 0
            self.d.time = target*self.dt
            self.tick = target
        else:
            while self.tick < target:
                end = min(target, self.ticks[self.index+1])
                self.d.ctrl[:] = self.ep.actions[self.index]
                mj.mj_step(self.m, self.d, nstep=int(end-self.tick))
                self.tick = end
                if self.tick == self.ticks[self.index+1] and self.index+1 < len(self.ep.times):
                    self.index += 1
                    self.d.ctrl[:] = self.ep.actions[self.index]
        mj.mj_forward(self.m, self.d)
        if self.d.warning.number.any() or not np.isfinite(self.d.qpos).all():
            raise RuntimeError(f'MuJoCo warning at {self.ep.name}, sample {self.index}')


def run_headless(m, d, folders, mode):
    for folder in folders:
        ep = Episode.read(folder)
        player = Playback(m, d, ep, mode)
        for i,t in enumerate(ep.times):
            player.advance(t)
            if mode == 'state':
                np.testing.assert_array_equal(d.qpos, ep.states[i])
            else:
                np.testing.assert_array_equal(d.ctrl, ep.actions[i])
        player.advance(ep.duration)
        assert player.index == len(ep.times)-1
        assert abs(d.time-ep.duration) <= player.dt
        if mode == 'state':
            np.testing.assert_array_equal(d.qpos, ep.states[-1])
        else:
            np.testing.assert_array_equal(d.ctrl, ep.actions[-1])
        print(f'{ep.name} | {mode} | {len(ep.times)} samples | {d.time:.3f}s | OK')


def frame_camera(view, m, ep):
    sample = mj.MjData(m)
    points = []
    for q in ep.states[::max(1,len(ep.times)//50)]:
        sample.qpos[:] = q
        mj.mj_forward(m, sample)
        points.append(sample.geom_xpos[1:].copy())  # omit the ground plane
    points = np.concatenate(points)
    with view.lock():
        view.cam.lookat[:] = (points.min(0)+points.max(0))/2
        view.cam.distance = max(1.05, 1.45*np.linalg.norm(np.ptp(points,axis=0)))
        view.cam.azimuth, view.cam.elevation = 172, -22


def run_viewer(m, d, folders, mode, speed):
    import mujoco.viewer as viewer
    keys = SimpleQueue()
    index = 0
    paused = False
    elapsed = 0.
    ep = Episode.read(folders[index])
    player = Playback(m, d, ep, mode)
    with viewer.launch_passive(m, d, key_callback=keys.put, show_left_ui=False, show_right_ui=False) as view:
        frame_camera(view, m, ep)
        last = time.perf_counter()
        while view.is_running():
            now = time.perf_counter()
            if not paused:
                elapsed += (now-last)*speed
            last = now
            change = 0
            while not keys.empty():
                key = keys.get()
                if key == 32:
                    paused = not paused
                elif key in (ord('N'), ord('P')):
                    change = 1 if key == ord('N') else -1
                elif key == ord('R'):
                    elapsed = 0.
                    player.reset()
                elif key == ord('M'):
                    mode = 'state' if mode == 'action' else 'action'
                    player.mode = mode
                    player.reset()
                elif key in (ord('1'),ord('2'),ord('3')):
                    speed = (.5,1.,2.)[key-ord('1')]
            if elapsed >= ep.duration:
                player.advance(ep.duration)
                change = change or 1
            if change:
                index = (index+change) % len(folders)
                if ep.name != folders[index].name:
                    ep = Episode.read(folders[index])
                    frame_camera(view, m, ep)
                player = Playback(m, d, ep, mode)
                elapsed = 0.
                last = time.perf_counter()
            player.advance(elapsed)
            view.set_texts([
                (mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT,
                 f'{index+1}/{len(folders)}   {ep.name}   |   {mode.upper()}   {speed:g}x'
                 f'\n{elapsed:05.1f} / {ep.duration:.1f} s    {player.index+1}/{len(ep.times)}'
                 + ('   PAUSED' if paused else ''), ''),
                (mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                 'Space: pause   R: replay   P/N: prev/next   M: action/state   1/2/3: speed', '')])
            view.sync()
            time.sleep(max(.001, 1/60 - (time.perf_counter()-now)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATA, help='directory of raw episodes')
    parser.add_argument('--episode', help='one episode directory name; default: play all in order')
    parser.add_argument('--mode', choices=['action','state'], default='action')
    parser.add_argument('--speed', type=float, default=1., help='viewer speed, 0.1 to 4')
    parser.add_argument('--list', action='store_true', help='list eligible recordings')
    parser.add_argument('--headless', action='store_true', help='run once without the viewer')
    args = parser.parse_args()
    if not .1 <= args.speed <= 4:
        parser.error('speed must be between 0.1 and 4')
    folders = [p for p in recordings(args.dataset) if not args.episode or args.episode == p.name]
    if not folders:
        parser.error(f'No matching accepted training episodes in {args.dataset}')
    if args.list:
        for folder in folders:
            meta = read_json(folder/'meta.json')
            print(folder.name, meta.get('language',''), f"{meta['fps']} Hz", meta.get('duration_sec',''), 's')
        return
    m, d = load()
    if args.headless:
        run_headless(m, d, folders, args.mode)
    else:
        run_viewer(m, d, folders, args.mode, args.speed)


if __name__ == '__main__':
    try:
        main()
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        raise SystemExit(f'Replay failed: {exc}') from exc
