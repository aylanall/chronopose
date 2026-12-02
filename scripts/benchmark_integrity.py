"""Validate the frozen event-engine benchmark; LF-normalized UTF-8 SHA-256."""
import hashlib
import json
import math
from pathlib import Path


def finite_number(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate_recording(path):
    lines = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) < 2:
        raise ValueError(f"{path.name}: empty recording")
    meta = lines[0]["meta"]
    if not isinstance(meta.get("name"), str) or type(meta.get("synthetic")) is not bool:
        raise ValueError(f"{path.name}: invalid metadata")
    hop = meta.get("hop_s")
    if not finite_number(hop) or hop <= 0:
        raise ValueError(f"{path.name}: invalid hop")
    last = -math.inf
    for row in lines[1:]:
        t, p = row.get("t"), row.get("p_fall")
        if (not finite_number(t) or t <= last or not finite_number(p) or not 0 <= p <= 1
                or "imu_peak" not in row or not (row["imu_peak"] is None or type(row["imu_peak"]) is bool)):
            raise ValueError(f"{path.name}: invalid observation")
        last = t
    falls = meta.get("falls")
    if (not isinstance(falls, list) or not all(finite_number(t) and lines[1]["t"] <= t <= last for t in falls)
            or falls != sorted(set(falls))):
        raise ValueError(f"{path.name}: invalid fall annotation")
    return meta


def validate_dataset(directory, manifest):
    expected = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if expected.get("version") != 1 or not expected.get("recordings"):
        raise ValueError("invalid or empty benchmark manifest")
    paths = {p.name: p for p in Path(directory).glob("*.jsonl")}
    if paths.keys() != expected["recordings"].keys():
        raise ValueError("benchmark file set differs from manifest")
    synthetic = real = falls = 0
    for name, path in paths.items():
        data = path.read_text(encoding="utf-8").encode("utf-8")
        if hashlib.sha256(data).hexdigest() != expected["recordings"][name]:
            raise ValueError(f"{name}: benchmark checksum mismatch")
        meta = validate_recording(path)
        synthetic += int(meta["synthetic"])
        real += int(not meta["synthetic"])
        falls += len(meta["falls"])
    if falls == 0:
        raise ValueError("benchmark has no annotated falls")
    return {"synthetic": synthetic, "real": real, "falls": falls}
