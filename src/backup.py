"""Online backup and non-destructive restore of the durable event journal."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import tempfile
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)
BUNDLE = re.compile(r"journal-\d{8}T\d{6}Z-[0-9a-f]{12}")
TABLES = {"journal_events", "journal_delivery", "journal_trace"}


def readonly(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=2)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def validate(path):
    with closing(readonly(path)) as db:
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("SQLite integrity check failed")
        if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise ValueError("journal foreign key check failed")
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not TABLES <= tables:
            raise ValueError("not a supported Chronopose journal")
        return {
            "events": db.execute("SELECT COUNT(*) FROM journal_events").fetchone()[0],
            "pending": db.execute("SELECT COUNT(*) FROM journal_delivery WHERE delivered=0").fetchone()[0],
            "traces": db.execute("SELECT COUNT(*) FROM journal_trace").fetchone()[0],
        }


def sync_file(path):
    with Path(path).open("r+b") as stream:
        os.fsync(stream.fileno())


def sync_directory(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def verify(bundle):
    bundle = Path(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    db = bundle / "journal.db"
    if not isinstance(manifest, dict) or manifest.get("version") != 1 or manifest.get("sha256") != digest(db):
        raise ValueError("backup checksum or format mismatch")
    if manifest.get("counts") != validate(db):
        raise ValueError("backup record counts mismatch")
    return manifest


def backup(source, directory, *, timeout=120):
    source, directory = Path(source).resolve(), Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    name = "journal-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:12]
    stage = Path(tempfile.mkdtemp(prefix=".partial-", dir=directory))
    target = directory / name
    try:
        db = stage / "journal.db"
        deadline = time.monotonic() + timeout

        def progress(status, remaining, total):
            if time.monotonic() > deadline:
                raise TimeoutError("online backup deadline exceeded")

        with closing(readonly(source)) as live, closing(sqlite3.connect(db)) as snapshot:
            live.backup(snapshot, pages=128, progress=progress, sleep=0.1)
            snapshot.execute("PRAGMA journal_mode=DELETE")
        db.chmod(0o600)
        manifest = {"version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                    "sha256": digest(db), "counts": validate(db)}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        sync_file(db)
        sync_file(stage / "manifest.json")
        sync_directory(stage)
        stage.rename(target)
        sync_directory(directory)
        return target
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def restore(bundle, destination):
    bundle, destination = Path(bundle).resolve(), Path(destination).absolute()
    manifest = verify(bundle)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if any(p.exists() or p.is_symlink() for p in (destination, Path(str(destination) + "-wal"),
                                                Path(str(destination) + "-shm"),
                                                Path(str(destination) + "-journal"))):
        raise FileExistsError("restore requires a new file without SQLite sidecars")
    fd, filename = tempfile.mkstemp(prefix=".restore-", dir=destination.parent)
    os.close(fd)
    stage = Path(filename)
    try:
        shutil.copyfile(bundle / "journal.db", stage)
        if digest(stage) != manifest["sha256"] or validate(stage) != manifest["counts"]:
            raise ValueError("copied journal failed verification")
        sync_file(stage)
        # Atomic no-overwrite publication, on a filesystem supporting hard links.
        os.link(stage, destination)
        sync_directory(destination.parent)
    finally:
        stage.unlink(missing_ok=True)
    return manifest


def prune(directory, keep):
    if keep < 1:
        raise ValueError("keep must be positive")
    bundles = (p for p in Path(directory).iterdir()
               if BUNDLE.fullmatch(p.name) and p.is_dir() and not p.is_symlink())
    # Only delete old recognized verified backups, never partial/foreign files.
    valid = []
    for path in bundles:
        try:
            manifest = verify(path)
            created = datetime.fromisoformat(manifest["created_utc"])
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
            log.warning("invalid backup retained for inspection: %s", path.name)
        else:
            valid.append((created.timestamp(), path))
    for _, path in sorted(valid, reverse=True)[keep:]:
        shutil.rmtree(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("create", "run"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--source", required=True)
        cmd.add_argument("--directory", required=True)
        cmd.add_argument("--keep", type=int, default=24)
        if action == "run":
            cmd.add_argument("--interval", type=int, default=3600)
    cmd = sub.add_parser("verify")
    cmd.add_argument("bundle")
    cmd = sub.add_parser("restore")
    cmd.add_argument("bundle")
    cmd.add_argument("destination")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.action == "verify":
        print(json.dumps(verify(args.bundle)))
    elif args.action == "restore":
        print(json.dumps(restore(args.bundle, args.destination)))
    else:
        if args.keep < 1 or getattr(args, "interval", 60) < 60:
            parser.error("keep >= 1 and interval >= 60 seconds required")
        while True:
            try:
                path = backup(args.source, args.directory)
                log.info("verified backup: %s", path.name)
                prune(args.directory, args.keep)
            except Exception:
                if args.action == "create":
                    raise
                log.exception("backup failed")
                time.sleep(min(args.interval, 60))
                continue
            if args.action == "create":
                return
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
