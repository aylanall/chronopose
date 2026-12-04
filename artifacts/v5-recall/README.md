# V5 recall snapshot

Frozen copy of the best development-validation version (V5, `EventAware`) of the
ChronoPose fall-event model. Created 2026-12-04 from
`data/research/pose-runs/yolo26l-pose-ad33da8a29ea/`.

Detailed report: `docs/reports/v5-recall.md`.
Architecture comparison: `docs/reports/architecture-comparison.md`.

Status: **development validation only**. The 95% recall target was not met; no
independent test was run. CAUCAFall was not used at any stage.

## Why this snapshot exists

The V5 code and artifacts are untracked in git. This folder is a self-contained,
checksummed copy of the weights, results, provenance and code needed to audit or
re-run inference for V5, so the version cannot be lost with a working directory.

## Contents

| Path | What it is |
|---|---|
| `weights/recall-v5-best.pt` | Selected V5 checkpoint (epoch 6, event weight 1.0). 94,788 params. |
| `weights/init-dual-one-euro.pt` | Pretrained `DualPoseConvGRU` checkpoint V5 was fine-tuned from. |
| `weights/selected-model.pt` | Selected model of the real-adaptation stage (archive copy). |
| `results/results.json` | Final calibrated metrics and full 30-entry sweep history. |
| `results/progress.json` | Per-epoch progress written during training. |
| `results/train.log` | Raw training/validation log. |
| `config.json` | Machine-readable configuration, hashes, data counts and metrics. |
| `provenance/real-manifest.json` | Real development cohort (384 records: 226 train / 85 val / 73 diagnostic). |
| `provenance/selection.json` | Real-adaptation model selection report. |
| `provenance/adaptation-results.json` | Real-adaptation training results. |
| `provenance/pose-run-status.json` | Isolated pose run identity and status. |
| `provenance/upgrade-queue.json` | Shows the planned X1280 stage paused for V6. |
| `provenance/recall-v5-upgrade.md` | Original V5 benchmark note. |
| `code/research_recall_v5.py` | Exact V5 training/calibration script. |
| `code/run_recall_upgrade.ps1` | V5 → X1280 queue runner. |
| `code/test_recall_v5.py` | V5 unit tests. |
| `SHA256SUMS.txt` | Checksums for every payload file. |
| `manifest.json` | Snapshot manifest with sizes and hashes. |
| `README.md` | This file. |

## Headline result (development validation)

Real: 60/69 events = **86.96% recall**, 10 unmatched alarms (30.63/h),
0/24 negative clips with an alert, precision 0.857, mean delay 0.844 s.
Synthetic: 172/205 = **83.90% recall**, 62 unmatched alarms (37.2/h),
49/995 negative clips with an alert (4.92%), precision 0.735, mean delay 0.779 s.

Selected operating point: threshold 0.75, confirmation 0.2 s, recovery 0.4 s,
support 0, low 0.65.

## Verify the copy

```powershell
Get-Content SHA256SUMS.txt | ForEach-Object {
  $h,$p = $_ -split '  ',2
  $a = (Get-FileHash -Algorithm SHA256 -LiteralPath $p).Hash.ToLower()
  if ($a -ne $h) { throw "MISMATCH $p" }
}
```

## Reproduce inference

The model expects 159 pose features per frame (`dual-one-euro`: 91 raw + 68
smoothed) at 10 Hz. Load with the original module:

```python
import torch
from scripts.research_recall_v5 import EventAware
ck = torch.load("artifacts/v5-recall/weights/recall-v5-best.pt", map_location="cpu", weights_only=True)
model = EventAware()
model.load_state_dict(ck["model_state_dict"], strict=True)
model.eval()
```

The pose detector must be `yolo26l-pose.pt` with
SHA-256 `ad33da8a29ea5772318c4c980844e47b56792d2b63815ad4e8e09c078c7d1abf`,
input 640, sampled at 10 Hz. Other detectors or resolutions change the features
and invalidate the checkpoint.

Full retraining also needs the pose caches in the original run folder
(`real-adaptation/poses`, `omnifall/poses`); they are not duplicated here
(about 120 MB) because they are reproducible from the verified manifests.

## Caveats

- The validation cohort has only 69 real events and 24 real negative clips; one
  event is 1.45 percentage points of recall.
- This validation was used repeatedly for model and threshold selection, so the
  numbers are optimistic and are not an independent estimate.
- Alarms/hour are extrapolated from short, enriched clips and count every
  unmatched alarm, including duplicates and alarms outside annotated windows.
- Staged falls are not clinical outcomes. This is not a medical device and must
  not be used for care decisions.
