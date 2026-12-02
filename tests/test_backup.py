import sqlite3
from pathlib import Path

import pytest

from src.alerts.generator import make_alert
from src.backup import backup, prune, restore, verify
from src.contracts import Event
from src.disk_probe import DiskProbe
from src.outbox import EventJournal


def test_online_backup_and_restore(tmp_path):
    source = tmp_path / "live.db"
    journal = EventJournal(source)
    try:
        ev = Event(id="before", t_start=1, t_confirmed=2, confidence=.9)
        journal.record([(ev, make_alert(ev))], ("storage", "bus"))
        with journal.conn:
            journal.conn.execute("INSERT INTO journal_trace VALUES (?, ?)", ("before", "trace-test"))
        journal.finish("storage", ev.id, 0, success=True)
        bundle = backup(source, tmp_path / "backups")
        assert verify(bundle)["counts"] == {"events": 1, "pending": 1, "traces": 1}
        later = ev.model_copy(update={"id": "after"})
        journal.record([(later, make_alert(later))], ("storage",))
        target = tmp_path / "recovered.db"
        restore(bundle, target)
        with pytest.raises(FileExistsError):
            restore(bundle, target)
        recovered = EventJournal(target)
        try:
            assert recovered.get("before")["id"] == "before"
            assert recovered.get("after") is None
            assert recovered.next_job("storage") is None
            assert recovered.next_job("bus")[0].id == "before"
            assert recovered.trace_for("before") == "trace-test"
        finally:
            recovered.close()
        assert journal.get("after") is not None
    finally:
        journal.close()


def test_tampered_backup_never_restores(tmp_path):
    source = tmp_path / "live.db"
    journal = EventJournal(source)
    try:
        bundle = backup(source, tmp_path / "backups")
        with (bundle / "journal.db").open("ab") as stream:
            stream.write(b"corruption")
        with pytest.raises(ValueError, match="checksum"):
            restore(bundle, tmp_path / "recovered.db")
        assert not (tmp_path / "recovered.db").exists()
    finally:
        journal.close()


def test_unrelated_database_and_missing_source_rejected(tmp_path):
    source = tmp_path / "unrelated.db"
    with sqlite3.connect(source) as db:
        db.execute("CREATE TABLE unrelated (id INTEGER)")
    with pytest.raises(ValueError, match="supported"):
        backup(source, tmp_path / "backups")
    with pytest.raises(sqlite3.Error):
        backup(tmp_path / "missing.db", tmp_path / "backups")
    assert not list((tmp_path / "backups").iterdir())


def test_retention_preserves_foreign_files(tmp_path):
    source = tmp_path / "live.db"
    journal = EventJournal(source)
    try:
        directory = tmp_path / "backups"
        for _ in range(3):
            backup(source, directory)
        other = directory / "manual-backup"
        other.mkdir()
        (other / "notes").write_text("keep")
        partial = directory / ".partial-test"
        partial.mkdir()
        prune(directory, 2)
        assert len(list(directory.glob("journal-*"))) == 2
        assert (other / "notes").exists() and partial.exists()
    finally:
        journal.close()


def test_disk_probe_and_missing_backup(tmp_path, monkeypatch):
    import shutil

    monkeypatch.setattr(shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(1000, 950, 50))
    probe = DiskProbe(tmp_path, tmp_path)
    try:
        assert probe.snapshot()["status"] == "low"
        assert probe.snapshot()["backup_age_s"] == -1
        directory = tmp_path / "journal-20261202T080000Z-000000000001"
        directory.mkdir()
        (directory / "manifest.json").write_text("{}")
        probe.check_once()
        assert 0 <= probe.snapshot()["backup_age_s"] < 5
    finally:
        probe.close()


def test_restore_refuses_stale_sidecars(tmp_path):
    journal = EventJournal(tmp_path / "live.db")
    try:
        bundle = backup(tmp_path / "live.db", tmp_path / "backups")
        target = tmp_path / "new.db"
        Path(str(target) + "-wal").touch()
        with pytest.raises(FileExistsError):
            restore(bundle, target)
        assert not target.exists()
    finally:
        journal.close()
