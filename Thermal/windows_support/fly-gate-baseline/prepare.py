"""Package local captures or fetch the public data for the Fly Gate Baseline."""

import argparse
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from pack_captures import file_hash, pack, read_csv


SOURCE_HASHES = {
    "optic-neurons.csv": "8d1de464db0ce17906d5c224d6c1c0db7d4d43259be58a82a8393842d10e4e28",
    "joined_avp_table.xlsx": "087722dc35c99efc3f177d4b3299a060c61fd4ec26b5d6e78240bd0bfed3d956",
    "connections_princeton.csv.gz": "445f996bf6c4b1803b9ba186189138a3061ff8623aa94c0abcf38af30a5bd48b",
}


def import_captures(output, captures):
    entries, order = [], []
    for path in captures:
        folder = path.resolve(strict=True)
        name = folder.name
        ident = name.rsplit("_", 1)[-1]
        if not re.fullmatch(r"[A-Za-z0-9-]+", ident) or ident in order:
            raise ValueError(f"Expected a unique alphanumeric ID at the end of the folder name: {name}")
        timeline = folder / "manifest.csv"
        if not timeline.is_file() or not (folder / "npy").is_dir():
            raise ValueError(f"{folder} must contain manifest.csv and npy/")
        rows = read_csv(timeline)
        if len(rows) < 2 or not {"file", "timestamp"} <= rows[0].keys():
            raise ValueError(f"{timeline} needs at least two frames with file and timestamp columns")
        entries.append({"capture": name, "path_from_thermal": str(folder), "session_group": name,
                        "split": "train", "frames": len(rows), "timing_sha256": file_hash(timeline)})
        order.append(ident)
    with TemporaryDirectory() as sandbox:
        selection = Path(sandbox)
        (selection / "training-captures.json").write_text(
            json.dumps({"captures": entries, "order_file": "training-order.txt"}), encoding="utf-8"
        )
        (selection / "training-order.txt").write_text("\n".join(order) + "\n", encoding="utf-8")
        return pack(selection, Path.cwd(), output)


def download(path, url, expected):
    if path.exists():
        if file_hash(path) != expected:
            raise ValueError(f"{path} exists with a different SHA-256. Move it aside before retrying.")
        return
    pending = path.with_suffix(path.suffix + ".part")
    try:
        with urlopen(url, timeout=60) as source, pending.open("wb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
        if file_hash(pending) != expected:
            raise ValueError(f"{path.name} did not match the baseline's SHA-256")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def prepare_assets(workspace, include_anatomy):
    from build_graph import SOURCE_FILES, build, save_activity_projections
    from train_gate import main as train

    data, graph = workspace / "source-data", workspace / "graph"
    data.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCE_FILES.items():
        print(f"Checking {name}", flush=True)
        download(data / name, url, SOURCE_HASHES[name])
    if not graph.exists():
        with TemporaryDirectory(dir=workspace) as staging:
            ready = Path(staging) / "graph"
            print(json.dumps(build(data, ready), indent=2), flush=True)
            save_activity_projections(data, ready, ready / "activity-projections.npz")
            ready.rename(graph)
    if not (graph / "activity-projections.npz").exists():
        save_activity_projections(data, graph, graph / "activity-projections.npz")

    checkpoint = workspace / "results-v0"
    if not checkpoint.exists():
        with TemporaryDirectory(dir=workspace) as staging:
            ready = Path(staging) / "results-v0"
            train(graph, ready)
            ready.rename(checkpoint)
    if not (checkpoint / "fly_gate.npz").is_file():
        raise ValueError(f"The existing checkpoint directory is incomplete: {checkpoint}")

    if include_anatomy:
        from fetch_anatomy import fetch

        anatomy = graph / "anatomy-v783.npz"
        metadata = anatomy.with_suffix(".json")
        complete = metadata.is_file() and json.loads(metadata.read_text(encoding="utf-8"))["missing"] == []
        if not anatomy.is_file() or not complete:
            fetch(graph / "nodes.csv", anatomy, data / "skeleton-cache", workers=16)
        missing = json.loads(metadata.read_text(encoding="utf-8"))["missing"]
        if missing:
            print(f"{len(missing)} skeletons are missing. Rerun assets --anatomy to retry them.", flush=True)
    print(f"Baseline assets are ready in {workspace.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    packing = sub.add_parser("pack", help="Import your own timestamped capture folders")
    packing.add_argument("output", type=Path)
    packing.add_argument("capture", nargs="+", type=Path)
    assets = sub.add_parser("assets", help="Rebuild the graph and synthetic checkpoint")
    assets.add_argument("workspace", type=Path)
    assets.add_argument("--anatomy", action="store_true", help="Also fetch the selected EM neuron skeletons")
    args = parser.parse_args()
    if args.command == "pack":
        print(json.dumps(import_captures(args.output, args.capture), indent=2))
    else:
        prepare_assets(args.workspace, args.anatomy)


if __name__ == "__main__":
    main()
