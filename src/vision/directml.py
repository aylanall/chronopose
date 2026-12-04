"""YOLO26-pose ONNX с явным DXGI-адаптером и тем же ByteTrack, что у PyTorch."""
import cv2
import numpy as np

from src.contracts import PersonPose


class DirectMLPoseTracker:
    def __init__(self, model, adapter, imgsz=640):
        import onnxruntime as ort
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml

        if adapter is not None and "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("Для dml нужен onnxruntime-directml")
        options = ort.SessionOptions()
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = 4 if adapter is None else 2
        options.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"] if adapter is None else [("DmlExecutionProvider", {"device_id": adapter})]
        self.session = ort.InferenceSession(model, options, providers=providers)
        if self.session.get_providers()[0] != ("CPUExecutionProvider" if adapter is None else "DmlExecutionProvider"):
            raise RuntimeError("ONNX Runtime не активировал DirectML")
        inp = self.session.get_inputs()[0]
        shape = self.session.get_outputs()[0].shape
        self.raw = len(shape) == 3 and shape[1] == 56
        if inp.shape != [1, 3, imgsz, imgsz] or (not self.raw and shape[-1] != 57):
            raise ValueError("Ожидается статический экспорт YOLO-pose, COCO-17, batch=1, размер --imgsz")
        self.name, self.size = inp.name, imgsz
        self.tracker = BYTETracker(IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml"))))
        # One estimator belongs to one camera thread. Reuse bounded buffers.
        self._canvas = np.empty((imgsz, imgsz, 3), dtype=np.uint8)
        self._blob = np.empty((1, 3, imgsz, imgsz), dtype=np.float32)

    def reset(self):
        self.tracker.reset()

    def __call__(self, frame, t):
        from ultralytics.engine.results import Boxes

        h, w = frame.shape[:2]
        gain = min(self.size / w, self.size / h)
        nw, nh = round(w * gain), round(h * gain)
        left, top = (self.size - nw) // 2, (self.size - nh) // 2
        image = self._canvas
        image.fill(114)
        image[top:top+nh, left:left+nw] = cv2.resize(frame, (nw, nh))
        np.copyto(self._blob[0], image[:, :, ::-1].transpose(2, 0, 1))
        np.divide(self._blob, np.float32(255), out=self._blob)
        rows = self.session.run(None, {self.name: self._blob})[0][0]
        if self.raw:
            det = rows.T[rows[4] >= 0.1].copy()
            det[:, :2] -= det[:, 2:4] / 2
            keep = np.asarray(cv2.dnn.NMSBoxes(det[:, :4].tolist(), det[:, 4].tolist(), 0.1, 0.7),
                              dtype=int).ravel()[:300]
            det = det[keep]
            det[:, 2:4] += det[:, :2]
            selected = np.insert(det, 5, 0, axis=1)
        else:
            selected = rows[(rows[:, 4] >= 0.1) & (rows[:, 5] == 0)].copy()
        boxes = selected[:, :6].copy()
        boxes[:, :4] = np.clip((boxes[:, :4] - [left, top, left, top]) / gain, 0, [w, h, w, h])
        points = selected[:, 6:].reshape(-1, 17, 3)
        points[:, :, :2] = np.clip((points[:, :, :2] - [left, top]) / gain, 0, [w, h])
        tracks = self.tracker.update(Boxes(boxes, (h, w)), frame)
        return [PersonPose(track_id=int(row[4]), bbox=tuple(row[:4]), score=float(row[5]),
                           keypoints=points[int(row[-1])].tolist()) for row in tracks]
