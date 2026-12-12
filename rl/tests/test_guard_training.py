import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import psutil

from rl.guard_training import sample, stop_reason


class GuardTests(unittest.TestCase):
    def test_alarms(self):
        good = dict(
            headroom_gib=800,
            anon_gib=1.3,
            children=8,
            descendants=23,
            cpu=28,
            load=28,
            threads=48,
        )
        self.assertIsNone(stop_reason(good, {}, 0))
        for key, value in (
            ("headroom_gib", 191),
            ("anon_gib", 8),
            ("children", 17),
            ("descendants", 48),
            ("threads", 99),
        ):
            self.assertIsNotNone(stop_reason({**good, key: value}, {}, 0))
        for key, value, seconds in (
            ("cpu", 97, 10),
            ("cpu", 91, 30),
            ("descendants", 32, 12),
            ("load", 115, 30),
        ):
            since = {}
            bad = {**good, key: value}
            self.assertIsNone(stop_reason(bad, since, 0))
            self.assertIsNone(stop_reason(good, since, seconds))
            self.assertIsNone(stop_reason(bad, since, seconds + 1))
            self.assertIsNotNone(stop_reason(bad, since, 2 * seconds + 1))

    def test_live_sample(self):
        self.assertIn("mapped_gib", sample(psutil.Process()))

    def test_stop_scoped_to_job_including_new_sessions(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            child = "import subprocess,time; subprocess.Popen(['sleep','60'],start_new_session=True);time.sleep(60)"
            guard = Path(__file__).resolve().parents[1] / "guard_training.py"
            job = subprocess.Popen(
                [
                    sys.executable,
                    str(guard),
                    folder,
                    folder,
                    "--",
                    sys.executable,
                    "-c",
                    child,
                ],
                env={**os.environ, "RAY_TMPDIR": folder},
            )
            try:
                for _ in range(50):
                    procs = psutil.Process(job.pid).children(recursive=True)
                    if len(procs) >= 2:
                        break
                    time.sleep(0.05)
                self.assertEqual(len(procs), 2)
                (d / "STOP").touch()
                self.assertEqual(job.wait(timeout=20), 75)
                self.assertEqual(
                    json.loads((d / "shutdown.json").read_text())["remaining"], []
                )
                self.assertTrue(all(not p.is_running() for p in procs))
            finally:
                if job.poll() is None:
                    job.terminate()
                    job.wait(timeout=20)
