"""Check RAW replay discovery independently of the local checkout path."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from replay import core_directory


def linked_checkout(base):
    root = base / '任意目录' / 'nested tasks' / 'checkout'
    admin = base / 'main checkout' / '.git' / 'worktrees' / 'task'
    root.mkdir(parents=True)
    admin.mkdir(parents=True)
    (root / '.git').write_text('gitdir: ../../../main checkout/.git/worktrees/task\n', encoding='utf-8')
    (admin / 'commondir').write_text('../..\n', encoding='utf-8')
    return root


class ReplayPaths(unittest.TestCase):
    def test_missing_core_reports_current_layout(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertEqual(core_directory(base / 'Arm-Sim'), base / 'Arm-Core')

    def test_worktree_and_regular_checkout_prefer_core_over_legacy(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve() / 'moved workspace'
            legacy = base / 'Arm/train/convert/align.py'
            legacy.parent.mkdir(parents=True)
            legacy.touch()
            roots = [base / 'Arm-Sim', linked_checkout(base)]
            for root in roots:
                self.assertEqual(core_directory(root), base / 'Arm')
            (base / 'Arm-Core').mkdir()
            for root in roots:
                self.assertEqual(core_directory(root), base / 'Arm-Core')
            local = roots[1].parent / 'Arm-Core'
            local.mkdir()
            self.assertEqual(core_directory(roots[1]), local)

    def test_missing_worktree_metadata_falls_back_to_sibling(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'checkout'
            root.mkdir()
            (root / '.git').write_text('gitdir: missing')
            self.assertEqual(core_directory(root), root.parent / 'Arm-Core')
