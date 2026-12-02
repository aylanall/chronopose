"""Cached disk diagnostics; never query the filesystem from the health endpoint."""
import shutil
import threading
import time
from pathlib import Path

from src.backup import BUNDLE


class DiskProbe:
    def __init__(self, path, backup_directory=None):
        self.path = Path(path)
        self.backup_directory = Path(backup_directory) if backup_directory else None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._last = {}
        self._at = None
        self.check_once()
        self._thread = threading.Thread(target=self._run, name="disk-probe", daemon=True)
        self._thread.start()

    def check_once(self):
        try:
            usage = shutil.disk_usage(self.path)
            result = {"free_bytes": usage.free, "free_ratio": usage.free / usage.total,
                      "status": "low" if usage.free < 256 * 1024 ** 2 or usage.free / usage.total < .1 else "healthy"}
        except (OSError, ZeroDivisionError):
            result = {"status": "unknown"}
        if self.backup_directory is not None:
            # Published manifest exists only after the snapshot was validated and synced.
            try:
                latest = max((p.stat().st_mtime for p in self.backup_directory.glob("journal-*/manifest.json")
                              if BUNDLE.fullmatch(p.parent.name) and not p.parent.is_symlink()), default=None)
                result["backup_age_s"] = max(0, time.time() - latest) if latest is not None else -1
            except OSError:
                result["backup_age_s"] = -1
        with self._lock:
            self._last = result
            self._at = time.monotonic()

    def _run(self):
        while not self._stop.wait(15):
            self.check_once()

    def snapshot(self):
        with self._lock:
            result = dict(self._last)
            if self._at is None or time.monotonic() - self._at > 45:
                result["status"] = "unknown"
            return result

    def close(self):
        self._stop.set()
        self._thread.join(timeout=.2)
