"""RAW v2 adapter for a fixed-rate simulated episode. No Arm installation required."""
import csv
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
from uuid import uuid4

import av
import mujoco as mj
import numpy as np

from .calibration import NAMES, limits_from_snapshot
from .cameras import LENSES, VIEWS, calibration
from .files import revision, save_json
from .scene import HZ, TASK

FPS = HZ // 2
CONTROLLERS = tuple(range(11, 18))
MAX_STEP = .8


def snapshot(twin):
    return dict(
        **twin.config,
        virtual_hardware=True, serial={"port": "virtual"}, simulation={"enabled": False},
        controller_servos=dict(ids=CONTROLLERS),
        cameras={name: dict(device_id=i, width=lens.width, height=lens.height, fps=FPS,
                            rotate_180=False, auto_resolution=False)
                 for i, (name, lens) in enumerate(LENSES.items())},
        recording=dict(output_dir="raw", fps=FPS, mirror_hz=HZ, max_step_rad=MAX_STEP,
                       read_executor_feedback=True),
        twin=dict(layout=asdict(twin.layout), model_sha256=twin.digest, mujoco=mj.__version__,
                  cameras=calibration(twin.data), current_load="unavailable, filled with zeros",
                  controller="script target with wrist gravity feedforward"),
    )


def _csv(path, header, rows):
    with path.open("x", newline="", encoding="utf8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def _stream(count, rate, duration):
    span = (count - 1) / rate
    return dict(count=count, start_sec=0., span_sec=span, max_gap_sec=1 / rate,
                end_lag_sec=duration - span, mean_hz=rate)


def _verify_video(directory, name, count):
    lens = LENSES[name]
    with av.open(str(directory / f"{name}.mp4")) as video:
        stream = video.streams.video[0]
        if ((stream.cctx.width, stream.cctx.height) != (lens.width, lens.height)
                or stream.frames != count or stream.average_rate != FPS):
            raise ValueError(f"{name} video dimensions, rate or frame count mismatch")
        # The encoder may reorder frames. Match presentation timestamps, not packet order.
        times = sorted(p.pts * p.time_base for p in video.demux(stream) if p.pts is not None)
        if len(times) != count or any(t * FPS != i for i, t in enumerate(times)):
            raise ValueError(f"{name} video is off the simulation clock")


def write_episode(directory, config, result, joints, velocities, actions):
    """Publish metadata only after checking both closed streams and the NPZ sample grid."""
    count = len(actions)
    frames = len(range(0, count, HZ // FPS))
    duration = count / HZ
    if frames < 2 or duration != result["seconds"]:
        raise ValueError("incomplete simulated episode")
    limits = limits_from_snapshot(config)
    for name, table in (("joints", joints), ("velocity", velocities), ("commands", actions)):
        values = np.asarray(table)
        if values.shape != (count, len(NAMES)) or not np.isfinite(values).all():
            raise ValueError(f"invalid simulated {name}")
        if name != "velocity" and ((values < limits[:, 0] - 1e-6).any()
                                   or (values > limits[:, 1] + 1e-6).any()
                                   or (np.abs(np.diff(values, axis=0)) > MAX_STEP).any()):
            raise ValueError(f"simulated {name} outside RAW limits")
    for name in VIEWS:
        _verify_video(directory, name, frames)
        _csv(directory / f"{name}_frames.csv", ["frame_index", "timestamp"],
             ((i, i / FPS) for i in range(frames)))
    _csv(directory / "joints.csv", ["timestamp", *NAMES],
         ((i / HZ, *row) for i, row in enumerate(joints)))
    # RAW has controller and target columns. In simulation both contain the scripted target.
    _csv(directory / "motion.csv",
         ["timestamp", "command_timestamp", *(f"command_{n}" for n in NAMES),
          "controller_timestamp", *(f"controller_{sid}" for sid in CONTROLLERS)],
         ((i / HZ, i / HZ, *row, i / HZ, *row) for i, row in enumerate(actions)))
    fields = ("velocity_rad_s", "current_ma", "load_pct")
    _csv(directory / "telemetry.csv", ["timestamp", *(f"{n}_{f}" for n in NAMES for f in fields)],
         ((i / HZ, *(x for v in row for x in (v, 0., 0.))) for i, row in enumerate(velocities)))

    save_json(directory, "config.json", config)
    streams = dict(joints=_stream(count, HZ, duration))
    for name in VIEWS:
        streams[name] = dict(**_stream(frames, FPS, duration), nominal_hz=FPS, coverage=1.)
    span = (frames - 1) / FPS
    save_json(directory, "quality.json", dict(
        valid=True, errors=[], streams=streams, duration_sec=duration, common_range_sec=[0., span],
        common_span_sec=span, training_rows=frames - 1, telemetry_count=count))
    # The legacy encoder field describes feedback alignment. Always tag its simulated origin.
    save_json(directory, "meta.json", dict(
        schema_version=2, config_sha256=sha256((directory / "config.json").read_bytes()).hexdigest(),
        git_commit=revision(), software_version=f"Arm-Sim / MuJoCo {mj.__version__}",
        episode_id=directory.name, recording_id=uuid4().hex, operator="MuJoCo",
        display_name=f"{directory.name}【MuJoCo 合成示教】", notes="仿真关节与速度，电流和负载补零，非实机数据",
        date=datetime.strptime(directory.name.split("_")[1], "%Y%m%d").date().isoformat(),
        task="pick_place", language=TASK, success=result["success"], motion_file="motion.csv",
        telemetry_file="telemetry.csv", joint_sample_source="encoder", telemetry_source="simulated",
        test_only=True, training_candidate=True, num_frames=count, duration_sec=(count - 1) / HZ,
        fps=FPS, cameras=VIEWS, frame_counts=dict.fromkeys(VIEWS, frames),
        timestamp_files={name: f"{name}_frames.csv" for name in VIEWS}))
