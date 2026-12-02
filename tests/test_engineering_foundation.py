import ast
import asyncio
import base64
import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from scripts.benchmark_integrity import validate_dataset, validate_recording
from scripts.eval_gate import check
from scripts.experiment_manifest import build_manifest, verify
from src.api.app import Context, create_app
from src.api.security import OperatorBoundary
from src.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]


def test_operator_auth_and_probes(monkeypatch):
    password = "local-testing-only-123"
    monkeypatch.setenv("CHRONOPOSE_OPERATOR_PASSWORD", password)
    app = create_app(Context(Pipeline()))
    with TestClient(app) as client:
        for path in ("/", "/api/people", "/api/events", "/health/components", "/docs"):
            assert client.get(path).status_code == 401
        assert client.get("/health/live").status_code == 200
        assert set(client.get("/health/ready").json()) == {"ok", "status"}
        assert client.get("/metrics").status_code == 200
        response = client.get("/api/events", auth=("operator", password))
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-frame-options"] == "DENY"
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/events"):
                pass
        auth = "Basic " + base64.b64encode(f"operator:{password}".encode()).decode()
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/events", headers={"authorization": auth, "origin": "http://evil.test"}):
                pass
        headers = {"authorization": auth, "origin": "http://testserver"}
        with client.websocket_connect("/ws/events", headers=headers) as ws:
            assert ws.receive_json()["type"] == "hello"


def test_stream_limit_releases_after_failure():
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def handler(scope, receive, send):
            entered.set()
            await release.wait()
            raise RuntimeError("stream ended")

        app = OperatorBoundary(handler, max_streams=1)
        scope = {"type": "http", "path": "/api/cameras/cam/stream", "headers": []}
        messages = []

        async def send(msg):
            messages.append(msg)

        first = asyncio.create_task(app(scope, None, send))
        await entered.wait()
        await app(scope, None, send)
        assert messages[0]["status"] == 503
        release.set()
        with pytest.raises(RuntimeError):
            await first
        assert app._streams == 0

    asyncio.run(run())


def test_benchmark_rejects_missing_modified_and_invalid(tmp_path):
    source = ROOT / "eval/recordings/fall_with_imu.jsonl"
    record = tmp_path / source.name
    record.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"version": 1, "recordings": {
        record.name: hashlib.sha256(record.read_text(encoding="utf-8").encode()).hexdigest()}}))
    assert validate_dataset(tmp_path, manifest)["falls"] == 1
    extra = tmp_path / "extra.jsonl"
    extra.touch()
    with pytest.raises(ValueError, match="file set"):
        validate_dataset(tmp_path, manifest)
    extra.unlink()
    record.write_text('{"meta":{"name":"bad","hop_s":0.5,"synthetic":true,"falls":[]}}\n'
                      '{"t":1,"p_fall":NaN,"imu_peak":null}\n')
    with pytest.raises(ValueError, match="checksum"):
        validate_dataset(tmp_path, manifest)
    with pytest.raises(ValueError, match="observation"):
        validate_recording(record)
    record.unlink()
    with pytest.raises(ValueError, match="file set"):
        validate_dataset(tmp_path, manifest)
    base = {"recordings": 5, "falls": 4, "recall": 1.0, "false_alarms": 0, "latency_max_s": 1.5}
    assert check({**base, "recordings": 4, "falls": 3}, base)


def test_model_manifest_detects_changes(tmp_path):
    paths = [tmp_path / name for name in ("model.pt", "dataset.npz", "report.json")]
    for p in paths:
        p.write_bytes(b"fixture")
    manifest = build_manifest(*paths, seed=7, origin="synthetic", model_kind="test", config={})
    verify(manifest, *paths)
    paths[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="model"):
        verify(manifest, *paths)


def test_domain_modules_do_not_import_infrastructure():
    for path in [ROOT / "src/contracts.py", *list((ROOT / "src/events").glob("*.py")),
                 *list((ROOT / "src/fusion").glob("*.py")), *list((ROOT / "src/models").glob("*.py"))]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            modules = ([node.module or ""] if isinstance(node, ast.ImportFrom)
                       else [item.name for item in node.names] if isinstance(node, ast.Import) else [])
            for module in modules:
                assert not any(module == bad or module.startswith(bad + ".") for bad in (
                    "src.api", "src.app", "src.pipeline", "src.bus", "src.storage", "src.outbox", "fastapi", "psycopg"
                )), f"{path.name}: forbidden dependency {module}"
