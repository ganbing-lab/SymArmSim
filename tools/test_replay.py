"""Offline regression tests: no window, recordings or hardware required."""
from contextlib import nullcontext
from pathlib import Path
import unittest
from unittest.mock import patch
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay import Episode, Playback, limits_from_snapshot, load, run_viewer, COLUMNS


def example(name='demo'):
    positions = np.zeros((3,7))
    positions[:,1] = [.2, .25, .15]
    positions[:,5] = [-.15, -.1, .05]
    bounds = np.array([[-1.,1.]]*6 + [[0.,.9]])
    return Episode(name, np.array([0, 1/30, 3/30]), positions, positions+.02, bounds, 30.)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.m, self.d = load()
        self.ep = example()

    def test_snapshot_sign_and_state_gap(self):
        config = dict(executor_servos=dict(ids=list(range(1,8)),joint_names=COLUMNS),
                      servo_calibration={str(i):dict(min_enc=0, max_enc=3, zero_pos=1,
                         range_rad=1, range_enc=4, reverse=i==2) for i in range(1,8)})
        bounds = limits_from_snapshot(config)
        np.testing.assert_array_equal(bounds[:2], [[-.25,.5],[-.5,.25]])
        p = Playback(self.m, self.d, self.ep, 'state')
        np.testing.assert_array_equal(self.m.actuator_ctrlrange, self.ep.bounds)
        np.testing.assert_array_equal(self.m.jnt_range, self.ep.bounds)
        for t,i in [(0,0),(.04,1),(.09,1),(.11,2),(0,0)]:
            p.advance(t)
            np.testing.assert_array_equal(self.d.qpos, self.ep.states[i])

    def test_action_timing_and_rewind(self):
        p = Playback(self.m, self.d, self.ep, 'action')
        np.testing.assert_array_equal(self.d.qpos, self.ep.states[0])
        np.testing.assert_array_equal(self.d.ctrl, self.ep.actions[0])
        p.advance(.09)
        np.testing.assert_array_equal(self.d.ctrl, self.ep.actions[1])
        self.assertFalse(np.allclose(self.d.qpos, self.ep.states[1]))
        p.advance(self.ep.duration)
        end = self.d.qpos.copy()
        p.advance(0)
        p.advance(self.ep.duration)
        np.testing.assert_allclose(self.d.qpos, end, atol=1e-10)
        self.assertLessEqual(abs(self.d.time-self.ep.duration), .001)

    def test_viewer_keys_and_wrap(self):
        # Fake only window I/O and the wall clock. MuJoCo steps a real model.
        overlays = []
        frames = iter([None,32,ord('N'),ord('P'),ord('M'),ord('3'),ord('R'),32,None,None])
        def window(m,d,key_callback,**kwargs):
            class View:
                def is_running(self):
                    key = next(frames, -1)
                    if key == -1: return False
                    if key is not None: key_callback(key)
                    return True
                def set_texts(self,texts): overlays.append(texts[0][2])
                def sync(self): pass
            return nullcontext(View())
        with patch('mujoco.viewer.launch_passive', window), patch('replay.frame_camera'), \
             patch('replay.Episode.read', side_effect=lambda f: example(f.name)), \
             patch('replay.time.sleep'), patch('replay.time.perf_counter', side_effect=np.arange(100)*.025):
            run_viewer(self.m, self.d, [Path('first'),Path('second')], 'action', 1.)
        self.assertIn('PAUSED', overlays[1])
        self.assertIn('second', overlays[2])
        self.assertIn('first', overlays[3])
        self.assertIn('STATE', overlays[4])
        self.assertIn('2x', overlays[5])
        self.assertIn('1/3', overlays[6])
        self.assertIn('second', overlays[-1])


if __name__ == '__main__':
    unittest.main()
