# External-data pilot — RTX 4070 (2026-12-02)

Status: research pilot; **fall-detection quality gate NOT met**. No thresholds were tuned against this cohort.
Baseline project revision before these benchmark changes: `10ff91c`.

## Data and scope

- [Le2i](https://www.kaggle.com/datasets/tuyenldvn/falldataset-imvia), mirror v2: four annotated staged falls. Initially selected the first three numerically named clips in Coffee_room_01 and Home_01. Home_01 clips 2 and 3 had identical video SHA-256 but differing onset annotations; both were excluded before inference.
- [GMDCSA24](https://www.kaggle.com/datasets/ambatipallisahasra/gmdcsa24), mirror v1: the first Fall and ADL clip from each of four subjects (8 clips). Original dataset DOI: https://doi.org/10.5281/zenodo.11489420. Clip labels only; no onset latency is estimated for this subset.
- [Falls vs Normal Activities](https://www.kaggle.com/datasets/enricogrimaldi/falls-vs-normal-activities), v1: 242 complete 400-sample trials at 20 Hz (96,800 samples). `fall`, `rfall`, `lfall`, `light` map to fall; `sit`, `walk`, `step` map to ADL. One block mixed two positive subtypes. Trials are not necessarily statistically independent subjects.

Videos and sensor data are local-only; no raw recordings, model weights, or identities are committed. The frozen manifest `eval/external/kaggle-pilot-v1.json` contains relative paths, labels, and SHA-256 checksums. These are staged recordings, not clinical or accidental falls. Independent video and IMU datasets cannot establish synchronized fusion quality.

## Hardware and execution

Windows, Ryzen 5 5600 (6 cores / 12 threads), 32 GB RAM, GeForce RTX 4070 (12 GB), driver 610.88. DXGI adapter 0 is RTX 4070; adapter 1 is Microsoft Basic Render Driver. Python 3.12.10, ONNX Runtime DirectML 1.24.4, Ultralytics 8.4.220, PyTorch 2.11.0+cpu, OpenCV 4.14.0. CPU backend: four ORT intra-op threads; DML: two; inter-op: one. Both use identical preprocessing and tracking. Separate environment under `data/venv-dml`. CUDA wheel download stalled; CUDA FP16 and TensorRT were not tested. No driver, clock, fan, power-limit or system-setting changes.

Official YOLO26n-pose weights SHA-256: `eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9`. Static ONNX exports: batch=1, opset=17, simplify=False, FP32. 640 export SHA-256: `57b51d1b456c77aa159695fde4396fabcc72feac9cd35ac1ba4e7da7529e9faa`; 320 export: `bb443d69f3ea61fd07ac788b9d3f0f28a07f80d86e3844d1deec34345fd42d2f`. A separate ORT profiling run recorded one fused Node execution on DmlExecutionProvider, none on CPUExecutionProvider. This confirms GPU execution for that probe.

## Results

All three profiles decoded 2,893 frames and selected 1,563 for analysis (15 source-time FPS, 104.20 s video). They used the shipping RuleClassifier, 2 s windows, 0.5 s hop, existing FallEngine and no IMU. The timer includes decoding, preprocessing, pose estimation, tracking, observation pipeline and journal commits; it excludes model load/warm-up and final delivery drain/reopen checks. Thermal samples are periodic, not a continuous peak measurement.

| Profile | Wall time (s) | Processed FPS | Detected falls / 8 | False alerts on 4 ADL clips | Frames with tracked person |
|---|---:|---:|---:|---:|---:|
| CPU ONNX 640 | 75.79 | 20.62 | 3 | 0 | 93.67% |
| RTX 4070 DML 640 | 15.69 | 99.63 | 3 | 0 | 93.67% |
| RTX 4070 DML 320 | 11.12 | 140.56 | 1 | 0 | 87.59% |

640 CPU and GPU matched the same three Le2i events with source-time delays 1.44, 1.80 and 1.75 s. All four GMDCSA24 falls were missed. 320 retained just one true alert; do not make it the default fall-detection profile. All generated event IDs were verified in the durable journal, test storage, confirmed in-memory bus, and reopened journal. Real MQTT, HTTP, rendering, synchronized IMU and hardware actuators were not tested. Four negative clips cannot establish a dependable false-alarm rate. No clinical safety or multi-camera capacity claim follows.

IMU receiver: default impact threshold 12 m/s², causal 2 s windows, 0.5 s hop; 139/139 positive trials contained impact, 48/103 ADL trials also contained impact, 55/103 ADL did not. Sensitivity 100%, specificity 53.40% for **impact corroboration**, not standalone fall detection. CSV SHA-256 `6321f75de811facf10bef706c637461e90e0fbd36a37a9cabee9e132471380f7`. No rejected or missing samples. Do not join these trials to unrelated video clips.

## Reproduce (PowerShell, from repository root)

Use the isolated environment and the data layout in the manifest. Obtain source datasets from the links above, retain exact annotations, and check terms before reuse. No downloads are required for normal CI. The output directory must be new for each run.

```powershell
$env:YOLO_CONFIG_DIR = Join-Path (Get-Location) 'data\yolo-config'
$env:YOLO_AUTOINSTALL = 'false'
$env:YOLO_OFFLINE = 'true'
$py = '.\data\venv-dml\Scripts\python.exe'
& $py -m scripts.benchmark_video --root data/kaggle --manifest eval/external/kaggle-pilot-v1.json --model data/models/yolo26n-pose.onnx --device dml:0 --imgsz 640 --fps 15 --output data/benchmarks/repeat-gpu
& $py -m scripts.benchmark_video --root data/kaggle --manifest eval/external/kaggle-pilot-v1.json --model data/models/yolo26n-pose.onnx --device onnx-cpu --imgsz 640 --fps 15 --output data/benchmarks/repeat-cpu
& $py -m scripts.benchmark_kaggle_imu data/kaggle/enricogrimaldi-falls-vs-normal-activities-v1/acc_gyr.csv --output data/benchmarks/repeat-imu.json
```

Reproduce the ONNX export from verified official weights using `YOLO(...).export(format='onnx', imgsz=640, batch=1, dynamic=False, simplify=False, opset=17, device='cpu')`. For 320 use a separately named copy of the weights and export to a separate file. Benchmark guards reject a busy/hot GPU and abort if periodic samples reach 82°C. Never disable thermal protection to improve a result.

## Architecture decision and next validation

Use 640 FP32 DirectML as the measured research profile on this PC, not an accepted production safety profile. The ONNX preprocessing reuses a fixed canvas and float buffer; CPU and DML share the exact same path. Native YOLO exposes optional FP16 and bounded chronological single-camera batches, but those modes require separate validation. The native result extraction reduces GPU-to-CPU copies to two backing tensors; the contribution of that micro-optimization was not measured independently.

Prioritize recall: inspect missed clips with pose coverage, track continuity, feature vectors, rule probabilities and state transitions; train a temporal classifier on labeled skeleton sequences. Freeze subject-disjoint training/validation/test splits before fitting, and keep a separate external holdout. Measure event recall, precision, false alerts per hour, latency distribution and pose coverage by dataset and activity. Proposed research acceptance: >=90% event recall and <=4 s onset-to-alert on an adequately sized annotated holdout; set false-alarm limits with stakeholders. The present 37.5% recall fails that proposed gate.

For scaling, prototype one shared GPU inference worker with bounded latest-frame queues per camera and independent tracking/state per stream. Use a latency-bounded scheduler, CPU decode/preprocess overlap, and never drop accepted alerts or reuse one camera's tracker for another. Validate NVDEC codec support and CUDA/TensorRT FP16 with equal-quality A/B tests before selecting them. Keep durable journal commits intact; do not trade durability for FPS. Capacity at 15 FPS per camera must be measured under real concurrent load, including rendering and transport; division of offline FPS by 15 is not a capacity certification.
