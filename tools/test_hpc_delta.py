import copy
import tempfile
import unittest
from pathlib import Path

from tools import hpc_delta as sync


class DeltaTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for package in sync.PACKAGES:
            (self.root / package).mkdir()
            (self.root / package / "pyproject.toml").write_bytes(b"old\r\n")
        self.old = self.root / "mat-core/pyproject.toml"
        self.new = self.root / "mlip-kit/src/new.py"
        self.before = sync.scan(self.root)
        self.old.write_bytes(b"new\n")
        self.new.parent.mkdir()
        self.new.write_bytes(b"value = 1\n")
        self.bundle = sync.delta(self.root, self.before, "synthetic")
        self.old.write_bytes(b"old\n")
        self.new.unlink()

    def test_check_restart_and_repeat(self):
        sync.install(self.root, self.bundle)
        self.assertEqual(sync.scan(self.root), self.before)
        self.old.write_bytes(b"new\n")
        for _ in range(2):
            sync.install(self.root, self.bundle, True)
            self.assertEqual(sync.scan(self.root), self.bundle["after"])

    def test_conflict_or_corruption_stops_before_writing(self):
        broken = copy.deepcopy(self.bundle)
        broken["changes"]["mlip-kit/src/new.py"] = "bad"
        with self.assertRaises(ValueError):
            sync.install(self.root, broken, True)
        self.new.write_bytes(b"unrelated")
        with self.assertRaises(ValueError):
            sync.install(self.root, self.bundle, True)
        self.assertEqual(self.old.read_bytes(), b"old\n")

    def test_scope_and_remote_extras(self):
        for path in ["../a.py", "mat-core/src/../../a.py", "mat-core/build/lib/a.py",
                     "mat-core/src/.env", "mlip-kit/src/model.pt"]:
            self.assertFalse(sync.allowed(path))
        with self.assertRaises(ValueError):
            sync.delta(self.root, self.bundle["after"], "synthetic")

    def test_replace_and_add(self):
        sync.install(self.root, self.bundle, True)
        self.assertEqual(self.old.read_bytes(), b"new\n")
        self.assertEqual(self.new.read_bytes(), b"value = 1\n")
