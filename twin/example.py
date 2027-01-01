"""Demonstrate sim-only imitation with and without a first-frame colour cue."""
from pathlib import Path

import cv2
import numpy as np

from .calibration import NAMES
from .cameras import DEFAULT_CAMERA_MASS_G, render_rgb, renderer_for
from .engine import Twin
from .policy import rollout
from .files import save_json
from .scene import HZ


def features(image):
    # The tabletop in the fixed 1920x1080 chest view, below the open jaws.
    roi = image[654:930, 660:1200]
    hue, sat, value = cv2.split(cv2.cvtColor(roi, cv2.COLOR_RGB2HSV))
    bright = (sat > 110) & (value > 32)
    blue = (hue >= 98) & (hue <= 120)
    block = bright & ~blue
    tray = bright & blue

    def centroid(mask):
        count, _, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if count < 2:
            raise ValueError("no coloured object in initial frame")
        return centres[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])]

    return np.concatenate([centroid(block), centroid(tray)])


def fit(states, targets, cues=None):
    """One regularized linear feedback rule per simulated tick."""
    # Shape: ticks, demonstrations, features. Scale pixels to the order of joint changes.
    if cues is not None:
        states = np.concatenate((states, np.broadcast_to(cues / 150, (*states.shape[:2], 4))), axis=2)
    x, y = states.mean(axis=1), targets.mean(axis=1)
    dx, dy = states - x[:, None], targets - y[:, None]
    xt = dx.transpose(0, 2, 1)
    gains = np.linalg.solve(xt @ dx + .01 * np.eye(x.shape[-1]), xt @ dy)
    low, high = targets.min(axis=1), targets.max(axis=1)

    def factory():
        initial = None

        def step(obs):
            nonlocal initial
            i = round(obs["timestamp"] * HZ)
            values = obs["observation.state"]
            if cues is not None:
                if initial is None:
                    initial = features(obs["observation.images.chest"]) / 150
                values = np.concatenate((values, initial))
            target = y[i] + (values - x[i]) @ gains[i]
            return np.clip(target, low[i], high[i])

        return step

    return factory


def compare(dataset, output, seed, count, arm_sim=None, camera_mass_g=DEFAULT_CAMERA_MASS_G):
    """Re-render only the starting observations from a state-only batch."""
    root = Path(dataset)
    if seed < 0 or count < 1 or not root.is_dir() or Path(output).exists():
        raise ValueError("expected an input directory, new output, nonnegative seed and positive count")
    paths = sorted(root.glob("seed-*.npz"))
    if len(paths) < 2:
        raise ValueError("need at least two successful --no-video demonstrations")
    options = dict(arm_sim=arm_sim, camera_mass_g=camera_mass_g)
    train, traces, cues = set(), [], []
    test = range(seed, seed + count)
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            key = int(f["seed"])
            if key in test or key in train:
                raise ValueError(f"duplicate or held-out training seed {key}")
            train.add(key)
            if (not bool(f["simulated"]) or not bool(f["success"])
                    or not np.array_equal(f["joint_names"], NAMES)
                    or not np.array_equal(f["time"], np.arange(len(f["state"])) / HZ)
                    or f["model_sha256"].item() != Twin(key, detailed=False, **options).digest):
                raise ValueError(f"{path}: require successful --no-video data from this simulator")
            traces.append(np.column_stack([f["state"][:-1], f["action"]]))
        sim = Twin(key, **options)
        with renderer_for(sim.model) as renderer:
            cues.append(features(render_rgb(renderer, sim.data, "chest")))

    dataset = np.stack(traces, axis=1)
    report = dict(simulated=True, hz=HZ, train=sorted(train), test=list(test), policies={})
    for name, images in (("state", False), ("first_rgb", "initial")):
        factory = fit(dataset[:, :, :7], dataset[:, :, 7:], np.asarray(cues) if images else None)
        runs = [rollout(factory, seed=s, steps=len(dataset), hz=HZ, images=images, **options)
                for s in test]
        successes = sum(r["success"] for r in runs)
        report["policies"][name] = dict(successes=successes, runs=runs)
        print(f"{name}  {successes}/{count}", flush=True)
    Path(output).mkdir(parents=True, exist_ok=False)
    save_json(output, "comparison.json", report)
    return report
