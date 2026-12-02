"""Concurrent HTTP smoke on a local synthetic server (not a capacity benchmark)."""
import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen


def run(base, requests=120, workers=8):
    if not 1 <= workers <= 32 or not 1 <= requests <= 10000:
        raise ValueError("invalid load parameters")
    endpoints = ("/health/live", "/health/ready", "/api/events?limit=10", "/api/people", "/metrics")

    def get(index):
        start = time.perf_counter()
        try:
            with urlopen(base + endpoints[index % len(endpoints)], timeout=5) as response:
                response.read()
                ok = response.status == 200
        except Exception:
            ok = False
        return ok, time.perf_counter() - start

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(get, range(requests)))
    elapsed = time.perf_counter() - start
    durations = sorted(t for _, t in results)
    return {"requests": requests, "workers": workers, "errors": sum(not ok for ok, _ in results),
            "p95_s": durations[math.ceil(.95 * requests) - 1],
            "p99_s": durations[math.ceil(.99 * requests) - 1], "max_s": durations[-1],
            "requests_per_second": requests / elapsed, "scope": "synthetic HTTP smoke"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-p95", type=float, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run(args.base.rstrip("/"), args.requests, args.workers)
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return int(report["errors"] > 0 or report["p95_s"] > args.max_p95)


if __name__ == "__main__":
    raise SystemExit(main())
