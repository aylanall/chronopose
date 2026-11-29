"""RTMPose-s на выбранном DXGI-адаптере Windows, с проверкой размещения узлов ONNX."""
import argparse
import ctypes as ct
import json
import uuid
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from rtmlib import RTMPose

from scripts.bench_pose import crops


def adapters():
    # Индексы DML device_id соответствуют IDXGIFactory::EnumAdapters.
    guid = (ct.c_byte * 16).from_buffer_copy(uuid.UUID("7b7166ec-21c7-44ae-b21a-c9ae321ae369").bytes_le)
    factory = ct.c_void_p()
    create = ct.WinDLL("dxgi").CreateDXGIFactory
    create.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
    if create(ct.byref(guid), ct.byref(factory)) != 0:
        raise RuntimeError("CreateDXGIFactory")

    class Desc(ct.Structure):
        _fields_ = [("name", ct.c_wchar * 128), ("ids", ct.c_uint * 4), ("dedicated", ct.c_size_t),
                    ("system", ct.c_size_t), ("shared", ct.c_size_t), ("luid", ct.c_byte * 8)]

    def call(obj, slot, result, *types):
        table = ct.cast(obj, ct.POINTER(ct.POINTER(ct.c_void_p)))[0]
        return ct.WINFUNCTYPE(result, ct.c_void_p, *types)(table[slot])

    devices = []
    try:
        for index in range(32):
            adapter = ct.c_void_p()
            hr = call(factory, 7, ct.c_long, ct.c_uint, ct.POINTER(ct.c_void_p))(factory, index, ct.byref(adapter))
            if hr != 0:
                break
            try:
                desc = Desc()
                if call(adapter, 8, ct.c_long, ct.POINTER(Desc))(adapter, ct.byref(desc)) != 0:
                    raise RuntimeError("IDXGIAdapter::GetDesc")
                devices.append((index, desc.name, desc.dedicated // 2**20))
            finally:
                call(adapter, 2, ct.c_ulong)(adapter)
    finally:
        call(factory, 2, ct.c_ulong)(factory)
    return devices


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", default="RTX 2050")
    p.add_argument("--model", default="data/rtmpose.onnx")
    p.add_argument("--root", type=Path, default=Path("data/wildtrack"))
    p.add_argument("--output", type=Path, default=Path("data/gpu-directml.json"))
    args = p.parse_args()
    devices = adapters()
    index, name, mib = next(d for d in devices if args.adapter.lower() in d[1].lower())
    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("Установите onnxruntime-directml в отдельное окружение")
    cpu = RTMPose(args.model, backend="onnxruntime")
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_profiling = True
    options.profile_file_prefix = str(args.output.parent / "dml-profile")
    gpu = ort.InferenceSession(args.model, options, providers=[("DmlExecutionProvider", {"device_id": index})])
    input_name = gpu.get_inputs()[0].name
    times, errors = [], []
    for n, crop in enumerate(crops(args.root)):
        image, center, scale = cpu.preprocess(crop, [0, 0, crop.shape[1], crop.shape[0]])
        inputs = {input_name: image.transpose(2, 0, 1)[None].astype(np.float32)}
        if n == 0:
            gpu.run(None, inputs)
        start = perf_counter()
        logits = gpu.run(None, inputs)
        times.append((perf_counter() - start) * 1000)
        if n < 10:
            xy, _ = cpu.postprocess(logits, center, scale)
            cpu_xy, _ = cpu.postprocess(cpu.session.run(None, inputs), center, scale)
            errors.extend(np.linalg.norm(xy - cpu_xy, axis=-1).ravel().tolist())
    profile = Path(gpu.end_profiling())
    nodes = Counter(e.get("args", {}).get("provider") for e in json.loads(profile.read_text()) if e["cat"] == "Node")
    if not nodes.get("DmlExecutionProvider"):
        raise RuntimeError("Профиль не подтвердил исполнение на DirectML")
    result = {"model": "RTMPose-s", "adapter": name, "adapter_index": index, "adapter_memory_MiB": mib,
              "runtime": ort.__version__, "frames": len(times), "input": [1, 3, 256, 192],
              "p50_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
              "fps_model": float(1000 / np.mean(times)), "profile_nodes": {k: v for k, v in nodes.items() if k},
              "cpu_agreement_joints": len(errors), "cpu_delta_px_p95": float(np.percentile(errors, 95))}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
