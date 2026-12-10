"""Pack thermal captures into memory-mapped arrays and verify the result."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np


FRAME_SHAPE = (120, 160)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows=()):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_order(path, expected):
    order = [line for raw in path.read_text(encoding="utf-8-sig").splitlines()
             if (line := raw.partition("#")[0].strip())]
    if len(order) != len(expected) or set(order) != set(expected):
        raise ValueError(f"{path.name} must contain every capture ID exactly once")
    return order


def pack_capture(entry, ident, selection, thermal, output):
    source = thermal / entry["path_from_thermal"]
    timeline = source / "manifest.csv"
    if file_hash(timeline) != entry["timing_sha256"]:
        raise ValueError(f"{ident} source timeline changed")
    rows = read_csv(timeline)
    raw = sorted((source / "npy").glob("*.npy"))
    by_stem = {Path(row["file"]).stem: row["timestamp"] for row in rows}
    if len(rows) != len(raw) or len(raw) != entry["frames"] or set(by_stem) != {f.stem for f in raw}:
        raise ValueError(f"{ident} source timeline and frames differ")
    stamps = [datetime.fromisoformat(by_stem[path.stem]) for path in raw]
    times = np.array([(stamp - stamps[0]).total_seconds() for stamp in stamps], dtype="<f8")
    if not np.all(np.diff(times) > 0):
        raise ValueError(f"{ident} time must advance with every frame")

    eligible = None
    if "eligible_frames_csv" in entry:
        ledger = selection / entry["eligible_frames_csv"]
        if file_hash(ledger) != entry["eligible_frames_sha256"]:
            raise ValueError(f"{ident} review ledger changed")
        reviewed = read_csv(ledger)
        eligible = {row["original_frame"] for row in reviewed}
        if len(reviewed) != len(eligible) or len(eligible) != entry["eligible_frames"]:
            raise ValueError(f"{ident} review ledger contains duplicate or missing entries")
        for row in reviewed:
            if row["visible_people"] != "0" or by_stem.get(row["original_frame"]) != row["timestamp"]:
                raise ValueError(f"{ident} review ledger has a count or timestamp mismatch")

    dest = output / "captures" / ident
    dest.mkdir(parents=True)
    shape = (len(raw), *FRAME_SHAPE)
    frames = np.lib.format.open_memmap(dest / "thermal.npy", mode="w+", shape=shape, dtype="<f4")
    frame_rows = []
    for index, path in enumerate(raw):
        frame = np.load(path, allow_pickle=False)
        if frame.shape != FRAME_SHAPE or frame.dtype != np.dtype("<f4") or not np.isfinite(frame).all():
            raise ValueError(f"{path} is not a finite 160 by 120 float32 Celsius frame")
        frames[index] = frame
        selected = eligible is None or path.stem in eligible
        frame_rows.append({
            "index": index, "stem": path.stem, "timestamp": by_stem[path.stem],
            "elapsed_s": format(times[index], ".6f"), "eligible": int(selected),
            "known_count": "0" if selected and eligible is not None else "",
        })
    frame_hash = hashlib.sha256(memoryview(frames).cast("B")).hexdigest()
    frames.flush()
    del frames
    np.save(dest / "time_s.npy", times, allow_pickle=False)
    write_csv(dest / "frames.csv", list(frame_rows[0]), frame_rows)

    return {
        "id": ident, "name": entry["capture"], "session_group": entry["session_group"],
        "split": entry["split"], "frames": len(raw), "eligible_frames": sum(row["eligible"] for row in frame_rows),
        "known_zero_frames": len(eligible) if eligible is not None else 0,
        "duration_s": float(times[-1]), "maximum_gap_s": float(np.max(np.diff(times))),
        "source_timeline_sha256": entry["timing_sha256"], "thermal_pixels_sha256": frame_hash,
        "assets": {name: file_hash(dest / name) for name in ("thermal.npy", "time_s.npy", "frames.csv")},
    }


def pack(selection, thermal, output):
    plan = json.loads((selection / "training-captures.json").read_text(encoding="utf-8"))
    entries = {row["capture"].rsplit("_", 1)[-1]: row for row in plan["captures"]}
    if len(entries) != len(plan["captures"]):
        raise ValueError("Duplicate capture IDs in training plan")
    order = read_order(selection / plan["order_file"], entries)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        root = Path(staging) / output.name
        root.mkdir()
        captures = [pack_capture(entries[ident], ident, selection, thermal, root) for ident in order]
        bundle = {
            "schema_version": 1, "device": "thermal", "units": "Celsius",
            "frame_shape": list(FRAME_SHAPE), "dtype": "<f4", "order_file": "training-order.txt",
            "captures": captures,
        }
        (root / "bundle.json").write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        shutil.copyfile(selection / plan["order_file"], root / "training-order.txt")
        (root / "annotations").mkdir()
        verify(root)
        root.rename(output)
    return verify(output)


def verify(root):
    bundle = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
    if (bundle["schema_version"], bundle["units"], bundle["frame_shape"], bundle["dtype"]) != (
        1, "Celsius", list(FRAME_SHAPE), "<f4",
    ):
        raise ValueError("Unsupported thermal training bundle")
    captures = {row["id"]: row for row in bundle["captures"]}
    if len(captures) != len(bundle["captures"]):
        raise ValueError("Duplicate capture IDs in bundle")
    order = read_order(root / bundle["order_file"], captures)
    total, eligible, zeros = 0, 0, 0
    for ident in order:
        item = captures[ident]
        dest = root / "captures" / ident
        for name, digest in item["assets"].items():
            if file_hash(dest / name) != digest:
                raise ValueError(f"{ident} checksum mismatch for {name}")
        frames = np.load(dest / "thermal.npy", mmap_mode="r", allow_pickle=False)
        times = np.load(dest / "time_s.npy", mmap_mode="r", allow_pickle=False)
        rows = read_csv(dest / "frames.csv")
        frame_count = item["frames"]
        if (frames.shape, frames.dtype, times.shape, times.dtype, len(rows)) != (
            (frame_count, *FRAME_SHAPE), np.dtype("<f4"), (frame_count,), np.dtype("<f8"), frame_count,
        ):
            raise ValueError(f"{ident} array shape, dtype or frame index mismatch")
        if not np.isfinite(times).all() or times[0] != 0 or not np.all(np.diff(times) > 0):
            raise ValueError(f"{ident} invalid recorded times")
        if len({row["stem"] for row in rows}) != frame_count:
            raise ValueError(f"{ident} duplicate source frame names")
        for i, row in enumerate(rows):
            if int(row["index"]) != i or abs(float(row["elapsed_s"]) - times[i]) > 0.00000051:
                raise ValueError(f"{ident} metadata time/index mismatch at frame {i}")
            if row["eligible"] not in {"0", "1"} or row["known_count"] not in {"", "0"}:
                raise ValueError(f"{ident} invalid label at frame {i}")
            if row["known_count"] == "0" and row["eligible"] != "1":
                raise ValueError(f"{ident} context-only frame has a training label")
        selected = sum(row["eligible"] == "1" for row in rows)
        known = sum(row["known_count"] == "0" for row in rows)
        if (selected, known) != (item["eligible_frames"], item["known_zero_frames"]):
            raise ValueError(f"{ident} label counts differ from the manifest")
        if hashlib.sha256(memoryview(frames).cast("B")).hexdigest() != item["thermal_pixels_sha256"]:
            raise ValueError(f"{ident} decoded pixels differ")
        total += frame_count
        eligible += selected
        zeros += known
    return {"order": order, "captures": len(order), "replay_frames": total,
            "eligible_frames": eligible, "reviewed_zero_frames": zeros}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    packing = sub.add_parser("pack")
    packing.add_argument("selection", type=Path)
    packing.add_argument("thermal", type=Path)
    packing.add_argument("output", type=Path)
    sub.add_parser("verify").add_argument("output", type=Path)
    args = parser.parse_args()
    result = pack(args.selection, args.thermal, args.output) if args.command == "pack" else verify(args.output)
    print(json.dumps(result, indent=2))
