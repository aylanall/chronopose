"""Portable metadata for experiments and model artifacts; no raw data or credentials."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact(path):
    path = Path(path)
    return {"name": path.name, "sha256": sha256(path), "bytes": path.stat().st_size}


def git_state():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return {"sha": sha, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"sha": "unknown", "dirty": None}


def build_manifest(model, dataset, report, *, seed, origin, model_kind, config, source=None):
    packages = {}
    for name in ("numpy", "torch", "scikit-learn", "joblib", "mlflow"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"version": 1, "model_kind": model_kind, "data_origin": origin, "seed": seed,
            "source": source if source is not None else git_state(),
            "python": platform.python_version(), "platform": platform.system(),
            "packages": packages, "config": config,
            "model": artifact(model), "dataset": artifact(dataset), "report": artifact(report)}


def verify(manifest, model, dataset, report):
    if manifest.get("version") != 1:
        raise ValueError("unsupported experiment manifest")
    for key, path in (("model", model), ("dataset", dataset), ("report", report)):
        if artifact(path) != manifest[key]:
            raise ValueError(f"{key} does not match manifest")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["create", "verify"])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--origin", choices=["synthetic", "real", "mixed"])
    parser.add_argument("--kind")
    parser.add_argument("--config", type=Path, help="JSON configuration without secrets")
    args = parser.parse_args()
    if args.action == "verify":
        verify(json.loads(args.manifest.read_text(encoding="utf-8")), args.model, args.dataset, args.report)
    else:
        if args.seed is None or not args.origin or not args.kind or not args.config:
            parser.error("create requires seed, origin, kind and config")
        manifest = build_manifest(args.model, args.dataset, args.report, seed=args.seed, origin=args.origin,
                                  model_kind=args.kind, config=json.loads(args.config.read_text(encoding="utf-8")))
        with args.manifest.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
