"""Closed-loop evaluation of one policy instance against fresh simulated observations."""
from contextlib import nullcontext
from time import perf_counter

import numpy as np

from .cameras import DEFAULT_CAMERA_MASS_G, renderer_for
from .engine import Twin


def rollout(factory, *, seed=0, arm_sim=None, steps=300, hz=25, images=True,
            camera_mass_g=DEFAULT_CAMERA_MASS_G):
    """Call factory() once per episode. Its callable returns one absolute 7-vector in rad.

    At 20 Hz, hold each target for 25 MuJoCo physics steps. Physics is paused
    during inference. Set images="initial" for just the first RGB pair.
    Images are HWC uint8 RGB, vectors are float32 in SI units.
    """
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if images not in (True, False, "initial"):
        raise ValueError("images must be True, False or initial")
    twin = Twin(seed, arm_sim, detailed=bool(images), hz=hz, camera_mass_g=camera_mass_g)
    policy = factory()
    elapsed = []
    context = renderer_for(twin.model) if images else nullcontext()
    with context as renderer:
        for i in range(steps):
            obs = twin.observe(None if i and images == "initial" else renderer)
            start = perf_counter()
            action = policy(obs)
            elapsed.append((perf_counter() - start) * 1000)
            twin.step(action)
    return dict(twin.result(), hz=hz, steps=steps, images=images,
                callback_p95_ms=float(np.percentile(elapsed, 95)))
