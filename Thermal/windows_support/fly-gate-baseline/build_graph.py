"""Extract a directed visual pathway from the public FAFB v783 tables."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


VISUAL_INPUT_TYPES = {"Mi1", "Mi4", "Mi9", "Mi15", "Sm16", "Dm2", "Tm1", "Tm2", "Tm3", "Tm4", "Tm9"}
PATHWAY = {"MeTu1": 1, "TuBu08": 2, "ER4d": 3}
REGIONS = ("ME", "AOTU", "BU")
GRID = (4, 6)
SOURCE_FILES = {
    "optic-neurons.csv": "https://raw.githubusercontent.com/murthylab/visual-system-parts-list/0d8574d46627ce7fadd968a3c5d602e837325373/data/neuron_table.csv",
    "joined_avp_table.xlsx": "https://raw.githubusercontent.com/sungsoo-ucsb/GarnerKindLai_MeTu/645717469b7d6ec99f89731b4597b61aedec5b1f/EM-Analyses/Python/flycode/Readable/joined_avp_table.xlsx",
    "connections_princeton.csv.gz": "https://storage.googleapis.com/flywire-data/codex/data/fafb/783/connections_princeton.csv.gz",
}


def read_nodes(data):
    nodes = {}
    with (data / "optic-neurons.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            name = row["resolved type"]
            if name in VISUAL_INPUT_TYPES and row["category"] in {"left intrinsic", "right intrinsic"}:
                cell = int(row["cell ID"])
                side = row["category"][0].upper()
                nodes[cell] = (0, name, side, None)

    workbook = load_workbook(data / "joined_avp_table.xlsx", read_only=True, data_only=True)
    try:
        rows = workbook["Sheet1"].values
        header = next(rows)
        for values in rows:
            row = dict(zip(header, values))
            name = row["type"]
            if name in PATHWAY and row["seg_id"] is not None:
                # Excel floats cannot represent the 18-digit root IDs exactly.
                cell_text = row["seg_id"]
                if not isinstance(cell_text, (int, str)):
                    raise ValueError(f"Non-exact Excel root ID for {name}")
                cell = int(cell_text)
                # The authors' post-switch side matches v783 neuropil names.
                side = row["post_switch_hemisphere"]
                if side not in {"L", "R"}:
                    raise ValueError(f"Unexpected hemisphere for {name}: {side}")
                stage = PATHWAY[name]
                coord = tuple(float(row[f"voxel_raw_{axis}"]) for axis in "xyz") if stage == 1 else None
                if cell in nodes and nodes[cell] != (stage, name, side, coord):
                    raise ValueError(f"Conflicting annotations for root ID {cell}")
                nodes[cell] = (stage, name, side, coord)
    finally:
        workbook.close()
    return nodes


def read_edges(path, nodes):
    candidates = [[], [], []]
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        header = next(csv.reader(source))
        if header[:4] != ["pre_root_id", "post_root_id", "neuropil", "syn_count"]:
            raise ValueError(f"Unexpected connection header: {header}")
        for pre, post, region, count, *_ in csv.reader(source):
            source_node = nodes.get(int(pre))
            if source_node is None or source_node[0] == 3:
                continue
            stage, _, hemisphere, _ = source_node
            if region != f"{REGIONS[stage]}_{hemisphere}":
                continue
            target_node = nodes.get(int(post))
            if target_node is None or target_node[0] != stage + 1 or target_node[2] != hemisphere:
                continue
            count = int(count)
            if count >= (2 if stage == 0 else 5):
                candidates[stage].append((int(pre), int(post), region, count))

    # Keep only cells and edges that belong to a complete input-to-ER4d path.
    forward = [{cell for cell, node in nodes.items() if node[0] == 0}]
    for edge_list in candidates:
        forward.append({post for pre, post, _, _ in edge_list if pre in forward[-1]})
    kept = [[], [], []]
    backward = forward[-1]
    for stage in reversed(range(3)):
        kept[stage] = [edge for edge in candidates[stage] if edge[0] in forward[stage] and edge[1] in backward]
        backward = {edge[0] for edge in kept[stage]}
    if not all(kept) or {nodes[post][2] for _, post, _, _ in kept[-1]} != {"L", "R"}:
        raise ValueError("The extract needs complete pathways in both hemispheres")
    return kept


def stage_projections(nodes, kept):
    ledgers = [sorted({edge[0] for edge in kept[0]})]
    ledgers.extend(sorted({edge[1] for edge in group}) for group in kept)
    matrices = []
    for left, right, edges in zip(ledgers, ledgers[1:], kept):
        x = {cell: i for i, cell in enumerate(left)}
        y = {cell: i for i, cell in enumerate(right)}
        weight = np.zeros((len(left), len(right)), dtype=np.float32)
        for pre, post, _, count in edges:
            weight[x[pre], y[post]] += np.log1p(count)
        matrices.append(weight / weight.sum(axis=0, keepdims=True))

    # Use MeTu seed coordinates for a reproducible engineering input map.
    # These locations are anatomical, and are not measured thermal receptive fields.
    coordinates = np.array([nodes[cell][3] for cell in ledgers[1]], dtype=np.float32)
    normalized = np.empty((len(coordinates), 2), dtype=np.float32)
    for side, offset in (("L", 0), ("R", 1)):
        subset = np.array([nodes[cell][2] == side for cell in ledgers[1]])
        xy = coordinates[subset, :2]
        xy = (xy - xy.min(axis=0)) / np.maximum(np.ptp(xy, axis=0), 1)
        if side == "L":
            xy[:, 0] = 1 - xy[:, 0]
        xy[:, 0] = (xy[:, 0] + offset) / 2
        normalized[subset] = xy
    yy, xx = np.meshgrid((np.arange(GRID[0]) + 0.5) / GRID[0],
                         (np.arange(GRID[1]) + 0.5) / GRID[1], indexing="ij")
    positions = np.column_stack((xx.ravel(), yy.ravel()))
    dist2 = ((positions[:, None, :] - normalized[None, :, :]) ** 2).sum(axis=2)
    metu_map = np.exp(-dist2 / (2 * 0.14 ** 2))
    metu_map /= metu_map.sum(axis=0, keepdims=True)
    upstream = matrices[0] / matrices[0].sum(axis=1, keepdims=True)
    input_map = metu_map @ upstream.T
    bases = [input_map.astype(np.float32)]
    for weight in matrices:
        bases.append(bases[-1] @ weight)
    for basis in bases:
        if not np.allclose(basis.sum(axis=0), 1) or not np.isfinite(basis).all():
            raise ValueError("Invalid projection")
    return ledgers, bases


def save_activity_projections(data, graph, output):
    """Recover per-stage activity without modifying the trained gate or graph."""
    nodes = read_nodes(data)
    positions = {region: i for i, region in enumerate(REGIONS)}
    kept = [[], [], []]
    with (graph / "edges.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            pre, post = int(row["pre_root_id"]), int(row["post_root_id"])
            region = row["neuropil"]
            kept[positions[region.split("_")[0]]].append((pre, post, region, int(row["syn_count"])))
    ledgers, bases = stage_projections(nodes, kept)
    with np.load(graph / "visual_basis.npz", allow_pickle=False) as original:
        np.testing.assert_array_equal(ledgers[-1], original["readout_ids"])
        np.testing.assert_allclose(bases[-1], original["basis"], atol=2e-7)
    np.savez_compressed(output, basis=np.concatenate(bases, axis=1),
                        root_ids=np.concatenate(ledgers),
                        stage=np.repeat(np.arange(4, dtype=np.uint8), list(map(len, ledgers))))


def build(data, output):
    nodes = read_nodes(data)
    kept = read_edges(data / "connections_princeton.csv.gz", nodes)
    ledgers, bases = stage_projections(nodes, kept)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "nodes.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(("root_id", "stage", "cell_type", "hemisphere"))
        for cells in ledgers:
            writer.writerows((cell, *nodes[cell][:3]) for cell in cells)
    with (output / "edges.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(("pre_root_id", "post_root_id", "neuropil", "syn_count"))
        for group in kept:
            writer.writerows(sorted(group))
    np.savez_compressed(output / "visual_basis.npz", basis=bases[-1], readout_ids=ledgers[-1])
    provenance = {}
    for name, url in SOURCE_FILES.items():
        with (data / name).open("rb") as source:
            provenance[name] = {"url": url, "sha256": hashlib.file_digest(source, "sha256").hexdigest()}
    summary = {
        "release": "FlyWire FAFB v783",
        "stages": ["intrinsic optic lobe", "MeTu1", "TuBu08", "ER4d"],
        "cells_by_stage": list(map(len, ledgers)),
        "edges_by_stage": list(map(len, kept)),
        "cells_by_type": dict(Counter(nodes[cell][1] for cells in ledgers for cell in cells)),
        "synapses": sum(edge[3] for group in kept for edge in group),
        "input_grid": GRID,
        "sources": provenance,
    }
    (output / "graph.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.data, args.output), indent=2))
