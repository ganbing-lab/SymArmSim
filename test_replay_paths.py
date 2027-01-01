"""Check RAW replay discovery independently of the local checkout path."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from replay import core_directory


class ReplayPaths(unittest.TestCase):
    def test_missing_core_reports_current_layout(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertEqual(core_directory(base / 'Arm-Sim'), base / 'Arm-Core')

    def test_worktree_and_regular_checkout_prefer_core_over_legacy(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / 'moved workspace'
            legacy = base / 'Arm/train/convert/align.py'
            legacy.parent.mkdir(parents=True)
            legacy.touch()
            roots = [base / 'Arm-Sim', base / 'Arm-Sim-worktrees/task']
            for root in roots:
                self.assertEqual(core_directory(root), base / 'Arm')
            (base / 'Arm-Core').mkdir()
            for root in roots:
                self.assertEqual(core_directory(root), base / 'Arm-Core')
