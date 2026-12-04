# Recall V5 and high-resolution pose upgrade

Updated goal: at least 95% event recall on both grouped real and OF-Syn validation
with at most 5% negative clips generating an alert in either domain.
This is a research gate, not a deployment acceptance criterion. The
independent CAUCAFall cohort remains untouched; validation has been used
repeatedly and is not an independent evaluation.

The matched resolution comparison uses seven selected validation recordings,
1,107 frames and 108 annotated fall frames (six events), including two hard
MCFD camera views. All six configurations used batch 8, CUDA FP16 and
the same 10 Hz timestamps. Fall torso coverage / fall joint coverage /
inference plus tracking FPS:

| Model | Input | Torso | Joints | FPS |
|---|---:|---:|---:|---:|
| Large | 640 | 69.44% | 55.99% | 58.49 |
| Extra Large | 640 | 68.52% | 55.12% | 49.42 |
| Large | 960 | 72.22% | 57.68% | 42.73 |
| Extra Large | 960 | 76.85% | 63.34% | 29.82 |
| Large | 1280 | 81.48% | 65.90% | 33.16 |
| Extra Large | 1280 | 85.19% | 69.17% | 21.59 |

These are confidence-based coverage proxies, not verified landmark accuracy,
identity correctness, or event recall. X1280 peak PyTorch reserved memory
was 4172 MiB. Full-video throughput also includes decoding and cache I/O.

V5 fine-tunes the best existing DualPoseConvGRU with a separate causal
incident head, an auxiliary three-class phase loss, focal hard-example
weighting, hard negative maximum-score penalty, multiple-instance positive
window supervision, balanced positive/negative window sampling and limb
occlusion augmentation. Incident supervision is limited to annotated frames
from onset to the earlier of onset + 3.8 s or event end + 0.8 s.
Inference uses a recovery latch; calibration compares the event head with
probability mixtures of the original One Euro checkpoint. Candidate rank
prioritizes the 5% negative clip constraint and minimum of the two recalls,
then fewer unmatched alarms/hour. No claim is made that this controls
long-duration false alarm rates. Existing weights are not overwritten.

V5 output: isolated Large run / recall-v5, with progress, checkpoint, logs
and final report. The local PowerShell queue waits for this training process
to finish without concurrent GPU contention. If V5 does not pass its
validation gate, it launches the full uniform X1280 run with separate
resolution-keyed pose caches, the standard adaptation suite, and V5.
If V5 fails rather than finishes, the queue stops for diagnosis.
If V5 passes its validation gate, the queue stops without automatically
claiming a verified external result.

High-resolution configuration propagates to both real and synthetic
decoders, inference, cache fingerprint and training checks. Legacy 640
cache behavior is preserved. X1280 full extraction has not yet been
verified; the six-configuration matched benchmark passed. All 24 focused
unit tests passed, including three event-aware tests. V5 CUDA optimizer
smoke completed with finite loss. PowerShell parser and isolated
resolution environment checks passed.
