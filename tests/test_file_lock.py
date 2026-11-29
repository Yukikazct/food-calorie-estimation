from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from foodcal.file_lock import lock_exclusive


ROOT = Path(__file__).resolve().parents[1]
TRY_LOCK = """
import sys
from foodcal.file_lock import lock_exclusive

with open(sys.argv[1], "a") as handle:
    print("attempt", flush=True)
    try:
        lock_exclusive(handle, wait=(sys.argv[2] == "wait"))
    except BlockingIOError:
        print("busy", flush=True)
    else:
        print("acquired", flush=True)
"""


class FileLockTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.lock_path = Path(directory.name) / "task.lock"

    def command(self, mode):
        return [sys.executable, "-X", "utf8", "-c", TRY_LOCK, str(self.lock_path), mode]

    def test_lock_excludes_another_process_until_close(self):
        with self.lock_path.open("a+") as holder:
            lock_exclusive(holder)
            holder.write("owner")
            holder.flush()
            result = subprocess.run(self.command("nowait"), cwd=ROOT, capture_output=True,
                                    encoding="utf-8", check=True, timeout=5)
            self.assertEqual(result.stdout.splitlines(), ["attempt", "busy"])
        result = subprocess.run(self.command("nowait"), cwd=ROOT, capture_output=True,
                                encoding="utf-8", check=True, timeout=5)
        self.assertEqual(result.stdout.splitlines(), ["attempt", "acquired"])
        self.assertEqual(self.lock_path.read_text(encoding="utf-8"), "owner")

    def test_wait_acquires_after_the_owner_closes(self):
        with self.lock_path.open("a") as holder:
            lock_exclusive(holder)
            with subprocess.Popen(self.command("wait"), cwd=ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, encoding="utf-8") as process:
                try:
                    with self.assertRaises(subprocess.TimeoutExpired):
                        process.communicate(timeout=.4)
                    holder.close()
                    out, err = process.communicate(timeout=5)
                    self.assertEqual(process.returncode, 0, err)
                    self.assertEqual(out.splitlines(), ["attempt", "acquired"])
                finally:
                    if process.poll() is None:
                        process.kill()
