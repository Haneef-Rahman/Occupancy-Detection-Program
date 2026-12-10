"""Extract only the selected neurons from the public FAFB v783 skeleton layer."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
from pathlib import Path
import struct
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import mmh3
import numpy as np


SOURCE = "https://storage.googleapis.com/flywire_v141_m783/skeletons_mip_1"
VOXEL_UM = 1.0
MAX_SHARD_BYTES = 24 * 1024 * 1024


def get(url, maximum):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=13) as response:
                data = response.read(maximum + 1)
                if len(data) > maximum:
                    raise ValueError(f"Unexpectedly large object: {url}")
                return data
        except (HTTPError, URLError, TimeoutError) as error:
            if attempt == 2 or isinstance(error, HTTPError) and error.code in {403, 404}:
                raise
            time.sleep(0.3 * (attempt + 1))


def shard_keys(neuron, spec):
    key = struct.pack("<Q", neuron >> spec["preshift_bits"])
    hashed = mmh3.hash64(key, x64arch=False, signed=False)[0]
    bits = spec["minishard_bits"]
    mini = hashed & ((1 << bits) - 1)
    shard_bits = spec["shard_bits"]
    shard = (hashed >> bits) & ((1 << shard_bits) - 1)
    return f"{shard:0{(shard_bits + 3) // 4}x}.shard", mini


def locate(data, mini, index_size):
    start, end = struct.unpack_from("<QQ", data, 16 * mini)
    if start == end:
        return {}
    table = np.frombuffer(gzip.decompress(data[index_size + start:index_size + end]),
                          dtype="<u8").reshape(3, -1)
    labels = np.cumsum(table[0])
    sizes = table[2]
    offsets = index_size + np.cumsum(table[1]) + np.r_[np.uint64(0), np.cumsum(sizes[:-1])]
    return {int(n): (int(pos), int(size)) for n, pos, size in zip(labels, offsets, sizes)}


def simplify(data, transform):
    vertex_count, edge_count = struct.unpack_from("<II", data)
    bytes_used = 8 + 12 * vertex_count + 8 * edge_count
    if len(data) != bytes_used + 8 * vertex_count or not vertex_count or not edge_count:
        raise ValueError("Unexpected skeleton record layout")
    points = np.frombuffer(data, "<f4", vertex_count * 3, offset=8).reshape(-1, 3)
    edges = np.frombuffer(data, "<u4", edge_count * 2, offset=8 + points.nbytes).reshape(-1, 2)
    if int(edges.max()) >= len(points) or not np.isfinite(points).all():
        raise ValueError("Skeleton contains invalid vertices or edges")
    xyz = (points @ transform[:, :3].T + transform[:, 3]) / 1000.0
    bins = np.rint(xyz / VOXEL_UM).astype(np.int32)
    _, first, inverse = np.unique(bins, axis=0, return_index=True, return_inverse=True)
    edges = inverse[edges]
    edges = np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1)
    edges = np.unique(edges, axis=0)
    if not len(edges):
        raise ValueError("Skeleton is empty after display downsampling")
    return np.asarray(xyz[first][edges], dtype=np.float32)


def fetch(nodes, output, cache, workers, limit=None):
    info_bytes = get(f"{SOURCE}/info", 32_768)
    info = json.loads(info_bytes)
    spec = info["sharding"]
    attrs = [(a["id"], a["data_type"], a["num_components"]) for a in info["vertex_attributes"]]
    if (spec["hash"], spec["data_encoding"], spec["minishard_index_encoding"], attrs) != (
        "murmurhash3_x86_128", "gzip", "gzip",
        [("radius", "float32", 1), ("cross_sectional_area", "float32", 1)],
    ):
        raise ValueError("Unexpected public skeleton metadata")
    with nodes.open(encoding="utf-8", newline="") as stream:
        cells = list(csv.DictReader(stream))[:limit]
    cache.mkdir(parents=True, exist_ok=True)
    transform = np.asarray(info["transform"], dtype=np.float32).reshape(3, 4)
    index_size = 16 << spec["minishard_bits"]
    groups = {}
    for row in cells:
        ident = int(row["root_id"])
        if not (cache / f"{ident}.npy").is_file():
            shard, mini = shard_keys(ident, spec)
            groups.setdefault(shard, {}).setdefault(mini, []).append(ident)

    def download(job):
        shard, minis = job
        data = get(f"{SOURCE}/{shard}", MAX_SHARD_BYTES)
        for mini, ids in minis.items():
            offsets = locate(data, mini, index_size)
            for ident in ids:
                start, size = offsets[ident]
                segments = simplify(gzip.decompress(data[start:start + size]), transform)
                np.save(cache / f"{ident}.npy", segments, allow_pickle=False)

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        from concurrent.futures import as_completed
        jobs = {pool.submit(download, job): job[0] for job in groups.items()}
        for i, done in enumerate(as_completed(jobs), start=1):
            try:
                done.result()
            except (HTTPError, URLError, OSError, ValueError, KeyError) as error:
                failures.append((jobs[done], str(error)))
            if i % 200 == 0:
                print(f"{i}/{len(jobs)} shards checked, {len(failures)} errors", flush=True)

    xyz, owners, ids, stages, types = [], [], [], [], []
    missing = []
    for row in cells:
        ident = int(row["root_id"])
        path = cache / f"{ident}.npy"
        if not path.is_file():
            missing.append(ident)
            continue
        segments = np.load(path, allow_pickle=False)
        owners.append(np.full(len(segments), len(ids), dtype=np.uint16))
        xyz.append(segments)
        ids.append(ident)
        stages.append(int(row["stage"]))
        types.append(row["cell_type"])
    if not ids:
        raise RuntimeError(f"No morphology retrieved. First failures: {failures[:5]}")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, xyz=np.concatenate(xyz), owner=np.concatenate(owners),
                        root_ids=np.asarray(ids, dtype=np.int64), stage=np.asarray(stages, np.uint8),
                        cell_type=np.asarray(types), units="micrometers")
    record = {"source": SOURCE, "release": "FAFB v783", "units": "micrometers",
              "display_voxel_um": VOXEL_UM, "selected_neurons": len(cells),
              "geometry_neurons": len(ids), "by_stage": np.bincount(stages, minlength=4).tolist(),
              "segments": sum(len(x) for x in xyz), "missing": missing, "retrieval_errors": failures}
    output.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in record.items() if k not in {"missing", "retrieval_errors"}}))
    if failures:
        print(f"{len(failures)} shard errors. Examples: {failures[:4]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nodes", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    fetch(args.nodes, args.output, args.cache, args.workers, args.limit)
