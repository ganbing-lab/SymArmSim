"""The twin must start outside this checkout without Arm or its capture dependencies."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from twin.batch import run
from twin.engine import Twin
from twin.raw import snapshot, write_episode


class StandaloneTests(unittest.TestCase):
    def test_isolated_interpreter_and_unrelated_working_directory(self):
        root = Path(__file__).resolve().parents[2]
        script = """
import sys
sys.path.insert(0, sys.argv[1])
for name in ('collect', 'train', 'serial', 'yaml'):
    sys.modules[name] = None
from twin.batch import run
from twin.example import compare
from twin.live import view
from twin.engine import Twin

t = Twin(detailed=False)
assert t.model.nq == 14
assert set(t.config) == {'executor_servos', 'servo_calibration'}
assert t.block_normal_n['table'] > 0.
"""
        with TemporaryDirectory() as other:
            subprocess.run([sys.executable, "-I", "-B", "-c", script, str(root)],
                           cwd=other, check=True, timeout=90)
            self.assertFalse(list(Path(other).iterdir()))

    def test_raw_rejects_invalid_samples_before_publishing(self):
        t = Twin(detailed=False)
        controls = np.tile(t.data.ctrl, (6, 1))
        with TemporaryDirectory() as work:
            root = Path(work)
            for value in (np.nan, 9.):
                joints = controls.copy()
                joints[3, 1] = value
                with self.assertRaisesRegex(ValueError, "joints"):
                    write_episode(root, snapshot(t), {"seconds": .12}, joints, np.zeros_like(joints), controls)
            self.assertFalse(list(root.iterdir()))

    def test_failed_render_never_publishes_partial_dataset(self):
        with TemporaryDirectory() as work, patch("twin.record.render_rgb", side_effect=RuntimeError("render failed")):
            root = Path(work)
            with self.assertRaisesRegex(RuntimeError, "render failed"):
                run(root / "incomplete")
            self.assertFalse(list(root.iterdir()))

    def test_calibration_matches_simulated_endpoint_order(self):
        t = Twin(detailed=False)
        cfg = json.loads(json.dumps(snapshot(t)))
        self.assertEqual(cfg["executor_servos"]["ids"], list(range(1, 8)))
        for sid in range(1, 8):
            cal = cfg["servo_calibration"][str(sid)]
            scale = cal["range_rad"] / cal["range_enc"] * (-1 if cal["reverse"] else 1)
            expected = sorted((cal[key] - cal["zero_pos"]) * scale for key in ("min_enc", "max_enc"))
            np.testing.assert_allclose(t.limits[sid - 1], expected)
