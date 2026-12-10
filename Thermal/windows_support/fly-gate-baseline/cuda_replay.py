"""Cache causal YOLO26n and tracker replay plus simulated fly-gate activity."""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics import YOLO, __version__ as ultralytics_version

from pack_captures import read_order
from train_gate import FEATURE_CHANNELS, Gate


GRID_ROWS, GRID_COLS = 4, 6
NORMAL_CONFIDENCE = 0.25
RECOVERY_CONFIDENCE = 0.05


def feature_cell(x, y):
    col = min(GRID_COLS - 1, max(0, int(x * GRID_COLS / 160)))
    row = min(GRID_ROWS - 1, max(0, int(y * GRID_ROWS / 120)))
    return row * GRID_COLS + col


class ThermalPackets:
    """Deterministic engineering mapping from recorded thermal and track state."""

    def __init__(self):
        self.previous_centers = {}

    def step(self, frame, row, router):
        result = np.zeros((GRID_ROWS * GRID_COLS, len(FEATURE_CHANNELS)), dtype=np.float32)
        smooth = cv2.GaussianBlur(frame, (5, 5), 0)
        contrast = smooth - cv2.GaussianBlur(smooth, (0, 0), sigmaX=5)
        is_peak = (smooth == cv2.dilate(smooth, np.ones((5, 5), np.uint8))) & (
            contrast >= 0.45
        ) & (smooth >= np.median(frame) + 0.8)
        yy, xx = np.nonzero(is_peak)
        for x, y in zip(xx, yy):
            result[feature_cell(x, y), 0] += min(float(contrast[y, x]), 1.5)

        centers = {}
        timestamp = float(row["time"])
        for track in row["observed"]:
            x, y, w, h = track["bbox"]
            cx, cy = x + w / 2, y + h / 2
            cell = feature_cell(cx, cy)
            ident = int(track["id"])
            centers[ident] = (cx, cy, timestamp)
            result[cell, 1] += 1
            if float(track["conf"] or 0) < 0.45 or track["source"] == "recovery":
                result[cell, 2] += 1
            if ident in self.previous_centers:
                ox, oy, then = self.previous_centers[ident]
                elapsed = timestamp - then
                if 0 < elapsed <= 0.5:
                    result[cell, 3] += min(float(np.hypot(cx - ox, cy - oy)) / (elapsed * 48), 1.5)
        self.previous_centers = centers
        if router.mode == "faster":
            for region in row["regions"]:
                if int(region["id"]) not in centers:
                    result[feature_cell(region["cx"], region["cy"]), 2] += 1
        else:
            for track in router.precise.tracks:
                if track.id not in centers and track.hits >= router.config.min_hits:
                    result[feature_cell(*track.x[:2]), 2] += 1
            for track in router.precise.occluded:
                if track["id"] not in centers:
                    result[feature_cell(track["x"], track["y"]), 2] += 1
        result[:, 0] = np.minimum(result[:, 0], 5.0)
        return result


def replay(dataset, graph, checkpoint, source, output, batch_size, only=None, weights=None):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA replay requires a CUDA-enabled PyTorch and an NVIDIA device")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.cuda.reset_peak_memory_stats()
    sys.path.insert(0, str(source.resolve()))
    from crowd_detector import CrowdDetector, decode, thermal_image
    from faster_k import FastConfig, clean_detections
    from integrated_launcher_v2 import TrackingSession
    from tracker import KalmanTrack

    class BatchedDetector(CrowdDetector):
        """Batch the unchanged full-frame pass. Recovery still follows the tracker."""

        def preload(self, frames):
            images = [thermal_image(frame) for frame in frames]
            results = self.model.predict(images, conf=self.conf, **self.kw)
            if len(results) != len(images):
                raise RuntimeError("CUDA detector returned the wrong batch size")
            self.pending = deque(clean_detections(decode(result), (160, 120)) for result in results)
            torch.cuda.synchronize()
            return self.model.predictor.model.device.type == "cuda"

        def base(self, _image):
            return self.pending.popleft()

    bundle = json.loads((dataset / "bundle.json").read_text(encoding="utf-8"))
    captures = {row["id"]: row for row in bundle["captures"]}
    order = read_order(dataset / bundle["order_file"], captures)
    if only is not None:
        if only not in order:
            raise ValueError(f"Unknown capture {only}")
        order = [only]
    with np.load(graph / "activity-projections.npz", allow_pickle=False) as projection:
        stage = projection["stage"]
        basis = projection["basis"]
    if weights is None:
        weights = source / "models" / "v5" / "best.pt"
    model = YOLO(str(weights))
    detector = BatchedDetector(model, NORMAL_CONFIDENCE, RECOVERY_CONFIDENCE, 640, "cuda:0")
    output.mkdir(parents=True, exist_ok=False)
    notes = {"gpu": torch.cuda.get_device_name(0), "device": "cuda:0",
             "torch": torch.__version__, "cuda": torch.version.cuda, "ultralytics": ultralytics_version,
             "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
             "gate_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
             "projection_sha256": hashlib.sha256((graph / "activity-projections.npz").read_bytes()).hexdigest(),
             "normal_confidence": NORMAL_CONFIDENCE, "recovery_confidence": RECOVERY_CONFIDENCE,
             "tracker_policy": "auto", "batch_size": batch_size,
             "gate_checkpoint": "v0 trained on synthetic data", "captures": []}
    started = perf_counter()
    for ident in order:
        source_capture = dataset / "captures" / ident
        frames = np.load(source_capture / "thermal.npy", mmap_mode="r", allow_pickle=False)
        times = np.load(source_capture / "time_s.npy", mmap_mode="r", allow_pickle=False)
        module = ThermalPackets()
        gate = Gate(checkpoint)
        KalmanTrack._next_id = 1
        session = TrackingSession(detector, config=FastConfig(low_conf=RECOVERY_CONFIDENCE), mode="auto")
        packets, scores, actions, parts = [], [], [], []
        timer = perf_counter()
        cuda_batch_seconds = 0.0
        modes = {}
        destination = output / ident
        destination.mkdir()
        with (destination / "tracker.jsonl").open("w", encoding="utf-8") as log:
            for begin in range(0, len(frames), batch_size):
                end = min(begin + batch_size, len(frames))
                batch_start = perf_counter()
                if not detector.preload(frames[begin:end]):
                    raise RuntimeError("YOLO did not run on CUDA")
                cuda_batch_seconds += perf_counter() - batch_start
                for i in range(begin, end):
                    row = session.process(frames[i], float(times[i]))
                    packet = module.step(frames[i], row, session.router)
                    score, action = gate.step(packet)
                    activation = packet.T @ basis
                    parts.append([activation[:, stage == level].mean(axis=-1) for level in range(4)])
                    packets.append(packet)
                    scores.append(score)
                    actions.append(action)
                    modes[row["mode"]] = modes.get(row["mode"], 0) + 1
                    row["index"] = i
                    log.write(json.dumps(row, default=scalar) + "\n")
        np.savez_compressed(destination / "viewer.npz", packets=np.array(packets, dtype=np.float32),
                            time_s=np.asarray(times), score=np.array(scores, dtype=np.float32),
                            request=np.asarray(actions, dtype=bool), parts=np.array(parts, dtype=np.float32),
                            threshold=np.array(gate.threshold),
                            thermal_hash=captures[ident]["thermal_pixels_sha256"])
        result = {"capture": ident, "frames": len(frames), "seconds": round(perf_counter() - timer, 3),
                  "base_batch_seconds": round(cuda_batch_seconds, 3), "tracker_modes": modes}
        notes["captures"].append(result)
        print(json.dumps(result), flush=True)
    notes["seconds"] = round(perf_counter() - started, 3)
    notes["cuda_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    (output / "replay.json").write_text(json.dumps(notes, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cuda_verified": True, "seconds": notes["seconds"],
                      "cuda_peak_allocated_mib": notes["cuda_peak_allocated_mib"]}), flush=True)


def scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("graph", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--only")
    parser.add_argument("--weights", type=Path, help="Override the Thermal/models/v5 checkpoint")
    args = parser.parse_args()
    replay(args.dataset, args.graph, args.checkpoint, args.source, args.output, args.batch, args.only, args.weights)
