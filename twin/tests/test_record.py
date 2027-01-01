"""Requires an offscreen OpenGL context, not physical cameras or a serial port."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import av
import cv2
import numpy as np

from twin.batch import run
from twin.example import compare
from twin.policy import rollout
from twin.raw import FPS, _verify_video
from twin.scene import HZ


class CameraTests(unittest.TestCase):
    def test_policy_sees_current_rgb_views(self):
        def policy(obs):
            chest = obs["observation.images.chest"]
            wrist = obs["observation.images.wrist"]
            self.assertEqual(chest.shape, (1080, 1920, 3))
            self.assertEqual(wrist.shape, (1080, 1920, 3))
            for frame in (chest, wrist):
                self.assertEqual(frame.dtype, np.uint8)
                self.assertGreater(frame.std(), 15)
            self.assertFalse(any(k in obs for k in ("action", "goal", "object_pose")))
            return obs["observation.state"]

        self.assertFalse(rollout(lambda: policy, steps=2)["success"])

    def test_comparison_rejects_overlap_and_uses_unseen_seeds(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            data, output = root / "training", root / "scores"
            run(data, count=2, video=False)
            with self.assertRaisesRegex(ValueError, "held-out"):
                compare(data, output, 0, 1)
            self.assertFalse(output.exists())
            report = compare(data, output, 5, 1)
            self.assertEqual(report["train"], [0, 1])
            self.assertEqual(report["test"], [5])
            self.assertEqual(report["policies"]["first_rgb"]["runs"][0]["images"], "initial")
            self.assertFalse(report["policies"]["state"]["runs"][0]["images"])
            self.assertTrue((output / "comparison.json").is_file())

    def test_dual_camera_export_and_time_grid(self):
        with TemporaryDirectory() as work, patch.dict("sys.modules", {"serial": None, "collect": None, "train": None}), \
                patch("cv2.VideoCapture", side_effect=AssertionError):
            root = Path(work) / "demo"
            result = run(root)
            episode, = result["episodes"]
            directory = root / "raw" / episode["episode"]
            meta = json.loads((directory / "meta.json").read_text(encoding="utf8"))
            quality = json.loads((directory / "quality.json").read_text(encoding="utf8"))
            snapshot = (directory / "config.json").read_bytes()
            config = json.loads(snapshot)
            self.assertEqual(sha256(snapshot).hexdigest(), meta["config_sha256"])
            self.assertIs(meta["test_only"], True)
            self.assertIs(meta["success"], True)
            self.assertIs(config["virtual_hardware"], True)
            self.assertEqual(meta["telemetry_source"], "simulated")
            self.assertEqual(config["twin"]["model_sha256"], episode["model_sha256"])
            self.assertEqual(meta["cameras"], ["chest", "wrist"])
            self.assertTrue(quality["valid"])

            def table(file, columns):
                with (directory / file).open(encoding="utf8", newline="") as stream:
                    rows = csv.reader(stream)
                    self.assertEqual(next(rows), columns)
                    return np.asarray(list(rows), dtype=float)

            names = ["j1", "j2", "j3", "j4", "j5", "j6", "gripper"]
            signals = ["velocity_rad_s", "current_ma", "load_pct"]
            joints = table("joints.csv", ["timestamp", *names])
            telemetry = table("telemetry.csv", ["timestamp", *(f"{n}_{s}" for n in names for s in signals)])
            commands = table("motion.csv", ["timestamp", "command_timestamp", *(f"command_{n}" for n in names),
                                            "controller_timestamp", *(f"controller_{i}" for i in range(11, 18))])
            with np.load(root / episode["trajectory"], allow_pickle=False) as data:
                ts = data["time"][:-1]
                self.assertEqual(meta["num_frames"], len(ts))
                self.assertEqual(quality["telemetry_count"], len(ts))
                for clock in (joints[:, 0], telemetry[:, 0], commands[:, 0], commands[:, 1], commands[:, 9]):
                    np.testing.assert_array_equal(clock, ts)
                np.testing.assert_array_equal(joints[:, 1:], data["state"][:-1])
                np.testing.assert_array_equal(telemetry[:, 1::3], data["velocity"][:-1])
                self.assertFalse(telemetry[:, 2::3].any() or telemetry[:, 3::3].any())
                np.testing.assert_array_equal(commands[:, 2:9], data["action"])
                np.testing.assert_array_equal(commands[:, 10:], data["action"])
                times = ts[::HZ // FPS]
                self.assertEqual(quality["training_rows"], len(times) - 1)
                for name in ("chest", "wrist"):
                    self.assertEqual(meta["frame_counts"][name], len(times))
                    frames = table(meta["timestamp_files"][name], ["frame_index", "timestamp"])
                    np.testing.assert_array_equal(frames[:, 0], np.arange(len(times)))
                    np.testing.assert_array_equal(frames[:, 1], times)

            with self.assertRaisesRegex(ValueError, "frame count"):
                _verify_video(directory, "wrist", len(times) - 1)
            with av.open(str(root / "grasp.mp4")) as inspection:
                stamps = []
                for frame in inspection.decode(video=0):
                    self.assertEqual((frame.width, frame.height), (1920, 1080))
                    stamps.append(frame.time)
                np.testing.assert_allclose(stamps, times)
            with av.open(str(root / "preview.mp4")) as video:
                stamps, keyframes = [], {}
                for i, frame in enumerate(video.decode(video=0)):
                    stamps.append(frame.time)
                    if i in (0, 90):
                        keyframes[i] = frame.to_ndarray(format="rgb24")
                np.testing.assert_allclose(stamps, times)
                first = keyframes[0]
                self.assertEqual(first.shape, (1080, 1920, 3))
                shape = (1080, 1920)
                for name, region in (("chest", first[:540, 960:]), ("wrist", first[540:, 960:])):
                    params = config["twin"]["cameras"][name]
                    self.assertEqual(params["model"], "estimated_pinhole")
                    self.assertEqual((params["height"], params["width"]), shape)
                    self.assertAlmostEqual(params["dynamics"]["mass_kg"], episode["camera_mass_g"] / 1000)
                    self.assertEqual([params["K"][i][2] for i in (0, 1)], [960, 540])
                    self.assertFalse(config["cameras"][name]["rotate_180"])
                    with av.open(str(directory / f"{name}.mp4")) as source:
                        frames = source.decode(video=0)
                        first_sensor = next(frames)
                        head = first_sensor.to_ndarray(format="rgb24")
                        np.testing.assert_allclose([first_sensor.time, *(f.time for f in frames)], times)
                        self.assertEqual(head.shape[:2], shape)
                        self.assertEqual(source.streams.video[0].frames, len(times))
                        small = cv2.resize(head, region.shape[1::-1], interpolation=cv2.INTER_AREA)
                        self.assertLess(np.mean(np.abs(small[40:].astype(float) - region[40:])), 6)
                self.assertGreater(np.mean(np.abs(first.astype(float) - keyframes[90])), 5)
