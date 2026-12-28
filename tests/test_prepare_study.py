import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import yaml
from src.prepare_study import partition, PATHS, ROOT


class StudyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.periods = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf8"))["temporal"]
        self.rows = []
        for split, day in zip(("train", "val", "test", "transfer"),
                              ("2022-07-10", "2024-05-01", "2024-07-10", "2024-07-10")):
            row = dict(split=split, event_id=day, basin_id="B" if split == "transfer" else "A", date=day)
            for key in PATHS:
                row[key] = split + key
                (self.base / row[key]).touch()
            self.rows.append(row)

    def test_split(self):
        groups = partition(self.rows, self.periods, self.base)
        self.assertEqual([len(g) for g in groups.values()], [1, 1, 1, 1])

    def test_reject_leakage(self):
        for key, value in [("event_id", "2022-07-10"), ("basin_id", "A"),
                           ("stack_path", "trainstack_path"), ("date", "2023-05-10")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                rows = [dict(r) for r in self.rows]
                rows[-1][key] = value
                partition(rows, self.periods, self.base)
