"""Проверяет две независимые IP-камеры через MJPEG, настоящий конвейер и HTTP API."""
import argparse
import json
import multiprocessing
import socket
import threading
import time
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from src.app import main as run_app


def check(root, model, device, weights):
    interrupted = threading.Event()
    sources = {f"/C{cam}": sorted((root / "Image_subsets" / f"C{cam}").glob("*.jpg")) for cam in (1, 2)}
    if not all(sources.values()):
        raise ValueError("Нужны кадры обеих камер WILDTRACK")

    class Stream(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            files = sources.get(self.path)
            if not files or (self.path == "/C1" and interrupted.is_set()):
                self.send_error(503)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace;boundary=frame")
            self.end_headers()
            i = 0
            try:
                while self.path != "/C1" or not interrupted.is_set():
                    jpeg = files[i % len(files)].read_bytes()
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    i += 1
                    time.sleep(0.12)
            except OSError:
                return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Stream)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    feed = f"http://127.0.0.1:{server.server_port}"

    def read(path):
        with urlopen(base + path, timeout=3) as response:
            return response.read()

    def cameras():
        return json.loads(read("/api/cameras"))

    def wait_for(probe):
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if proc.exitcode is not None:
                raise RuntimeError(f"Приложение завершилось с кодом {proc.exitcode}")
            try:
                result = probe()
                if result:
                    return result
            except (URLError, TimeoutError):
                pass
            time.sleep(0.2)
        raise TimeoutError("Проверка камер не достигла ожидаемого состояния")

    with ExitStack() as cleanup:
        cleanup.callback(server.server_close)
        cleanup.callback(server.shutdown)
        command = ["--host", "127.0.0.1", "--port", str(port),
                   "--camera", feed + "/C1", "--extra-camera", "cam_02=" + feed + "/C2",
                   "--model", model, "--vision-device", device, "--db", "sqlite:///:memory:"]
        if weights:
            command += ["--reid-weights", weights, "--topology", "config/topology.yaml"]
        proc = multiprocessing.get_context("spawn").Process(target=run_app, args=(command,))
        proc.start()
        try:
            for name in ("cam_01", "cam_02"):
                wait_for(lambda name=name: read(f"/api/cameras/{name}/snapshot.jpg").startswith(b"\xff\xd8"))
            people = wait_for(lambda: json.loads(read("/api/people")))
            interrupted.set()
            wait_for(lambda: [cam["connected"] for cam in cameras()] == [False, True])
            before = read("/api/cameras/cam_02/snapshot.jpg")
            wait_for(lambda: read("/api/cameras/cam_02/snapshot.jpg") != before)
            interrupted.clear()
            wait_for(lambda: read("/api/cameras/cam_01/snapshot.jpg").startswith(b"\xff\xd8"))
            return {"cameras": 2, "source": "WILDTRACK MJPEG loopback", "device": device,
                    "snapshot_each": True, "observed_people": len(people),
                    "second_advanced_during_outage": True, "first_reconnected": True}
        finally:
            proc.terminate()
            proc.join(timeout=10)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/wildtrack"))
    p.add_argument("--model", default="models/yolo26n-pose.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--reid", default="data/osnet_x0_25_msmt17.onnx")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    report = check(args.root, args.model, args.device, args.reid)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
