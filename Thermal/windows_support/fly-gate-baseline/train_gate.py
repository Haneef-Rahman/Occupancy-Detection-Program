"""Train and evaluate a thermal-only review gate in a contextual bandit."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np


ROWS, COLS = 4, 6
CELLS = ROWS * COLS
FEATURE_CHANNELS = ("thermal_peak_mass", "confirmed_tracks", "weak_tracks", "track_motion")
REVIEW_COST = 0.35
REVIEW_RESIDUAL = 0.20
PACKET_HZ = 8
EMA_UPDATE = 0.15


def scene_batch(episodes, ticks, seed, shifted=False):
    """Emit causal thermal/tracker packets and independent synthetic count errors."""
    rng = np.random.default_rng(seed)
    slots = 9
    shape = (episodes, slots)
    index = np.broadcast_to(np.arange(episodes)[:, None], shape)
    xy = rng.uniform(0, 1, (*shape, 2))
    speed = rng.normal(0, 0.016, xy.shape)
    last_xy = xy.copy()
    people = rng.random(shape) < rng.uniform(0.12, 0.74, (episodes, 1))
    tracked = np.zeros(shape, dtype=np.int8)
    occluded = np.zeros(shape, dtype=np.int8)
    thermal_strength = rng.uniform(0.65, 1.35, shape)
    bias = rng.uniform(0.76, 1.35 if shifted else 1.13, (episodes, 1))
    artifact_cells = rng.integers(CELLS, size=(episodes, 3))
    artifact_strength = rng.uniform(0.05, 1.0 if shifted else 0.66, (episodes, 3))
    packets = np.empty((episodes, ticks, CELLS, len(FEATURE_CHANNELS)), dtype=np.float32)
    errors = np.empty((episodes, ticks), dtype=np.int8)
    persistence = rng.integers(2, 7 if shifted else 5, (episodes, 1), dtype=np.int8)

    for tick in range(ticks):
        event = rng.random(shape)
        people = np.where(people, event > 0.010, event < 0.009)
        speed = np.clip(0.93 * speed + rng.normal(0, 0.006, xy.shape), -0.055, 0.055)
        xy += speed
        speed[(xy < 0) | (xy >= 1)] *= -1
        xy = np.clip(xy, 0, 0.9999)
        occluded = np.maximum(0, occluded - 1)
        occluded = np.where(rng.random(shape) < (0.047 if shifted else 0.030),
                            rng.integers(2, 14, shape), occluded)
        faint = (rng.random(shape) < (0.085 if shifted else 0.04)) & people
        hits = people & (occluded == 0) & ~faint & (rng.random(shape) > 0.045)
        tracked = np.where(hits, persistence, np.maximum(0, tracked - 1))
        last_xy = np.where(hits[..., None], xy, last_xy)
        active = tracked > 0
        low_score = hits & (rng.random(shape) < (0.19 if shifted else 0.13))
        ghosts = rng.random((episodes, 3)) < (artifact_strength * (0.16 if shifted else 0.09))
        errors[:, tick] = np.abs(people.sum(axis=1) - active.sum(axis=1) - ghosts.sum(axis=1))

        grid = np.zeros((episodes, CELLS, len(FEATURE_CHANNELS)), dtype=np.float32)
        person_cell = (xy[..., 1] * ROWS).astype(int) * COLS + (xy[..., 0] * COLS).astype(int)
        track_cell = (last_xy[..., 1] * ROWS).astype(int) * COLS + (last_xy[..., 0] * COLS).astype(int)
        heat = people * thermal_strength * bias * np.where(occluded > 0, 0.78, 1.0)
        heat *= np.where(faint, 0.47, 1.0)
        np.add.at(grid[:, :, 0], (index, person_cell), heat)
        artifact_index = np.arange(episodes)[:, None]
        np.add.at(grid[:, :, 0], (artifact_index, artifact_cells), artifact_strength)
        np.add.at(grid[:, :, 1], (index, track_cell), active)
        np.add.at(grid[:, :, 1], (artifact_index, artifact_cells), ghosts)
        np.add.at(grid[:, :, 2], (index, track_cell), (active & ~hits) | low_score)
        np.add.at(grid[:, :, 2], (artifact_index, artifact_cells), ghosts * 0.65)
        np.add.at(grid[:, :, 3], (index, track_cell), hits * np.linalg.norm(speed, axis=-1) * 20)
        grid[:, :, 0] = np.maximum(0, grid[:, :, 0] + rng.normal(0, 0.065, (episodes, CELLS)))
        packets[:, tick] = grid
    return packets, errors


class Encoder:
    """Project a spatial packet onto ER4d readouts and keep a bounded trace."""

    def __init__(self, basis):
        self.basis = np.asarray(basis, dtype=np.float32)
        if self.basis.ndim != 2 or self.basis.shape[0] != CELLS or not np.isfinite(self.basis).all():
            raise ValueError("Invalid spatial projection")
        self.trace = None

    def step(self, packet):
        if packet.shape[-2:] != (CELLS, len(FEATURE_CHANNELS)):
            raise ValueError("Expected a 24-cell thermal-only packet with four channels")
        response = packet.swapaxes(-1, -2) @ self.basis
        heat, tracked, weak, motion = np.moveaxis(response, -2, 0)
        residual = heat - tracked
        current = np.stack((heat, tracked, weak, motion, residual, np.abs(residual)), axis=-2)
        if self.trace is None:
            self.trace = current.copy()
        delta = current - self.trace
        self.trace += EMA_UPDATE * delta
        return np.concatenate((current, delta), axis=-2).reshape(*packet.shape[:-2], -1)


def encode(packets, basis):
    encoder = Encoder(basis)
    return np.stack([encoder.step(packets[:, t]) for t in range(packets.shape[1])], axis=1)


def rewards(error):
    severity = np.minimum(error, 3).astype(np.float32)
    return -severity, -REVIEW_COST - REVIEW_RESIDUAL * severity


def sigmoid(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -24, 24)))


def train(features, counts, seed, steps=1800, batch=256):
    """Sample actions, then update the policy using only the sampled reward."""
    rng = np.random.default_rng(seed)
    x = features.reshape(-1, features.shape[-1])
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 0.025)
    x = np.clip((x - mean) / scale, -8, 8)
    skip, review = rewards(counts.ravel())
    weights = np.zeros(x.shape[-1] + 1, dtype=np.float32)
    first_moment = np.zeros_like(weights)
    second_moment = np.zeros_like(weights)
    baseline = 0.0
    learning_curve = []
    running = []
    for step in range(1, steps + 1):
        idx = rng.integers(len(x), size=batch)
        sample = x[idx]
        prob = sigmoid(sample @ weights[:-1] + weights[-1])
        action = rng.random(batch) < prob
        reward = np.where(action, review[idx], skip[idx])
        factor = (reward - baseline) * (action - prob)
        gradient = np.append(sample.T @ factor / batch - 0.0006 * weights[:-1], factor.mean())
        first_moment = 0.9 * first_moment + 0.1 * gradient
        second_moment = 0.999 * second_moment + 0.001 * gradient ** 2
        weights += 0.006 * (first_moment / (1 - 0.9 ** step)) / (
            np.sqrt(second_moment / (1 - 0.999 ** step)) + 1e-8
        )
        baseline += 0.04 * (float(reward.mean()) - baseline)
        running.append(float(reward.mean()))
        if step % 300 == 0:
            learning_curve.append(round(float(np.mean(running)), 6))
            running.clear()
    return weights, mean, scale, learning_curve


def scores(features, weights, mean, scale):
    standardized = np.clip((features - mean) / scale, -8, 8)
    return sigmoid(standardized @ weights[:-1] + weights[-1])


def threshold_for(values, error):
    skip, review = rewards(error)
    grid = np.r_[-np.inf, np.quantile(values, np.linspace(0, 1, 101)), np.inf]
    reward = [np.where(values >= threshold, review, skip).mean() for threshold in grid]
    return float(grid[np.argmax(reward)])


def metrics(action, error):
    mismatch = error > 0
    skip, review = rewards(error)
    per_episode = np.where(action, review, skip).mean(axis=1)
    return {
        "reward": round(float(per_episode.mean()), 6),
        "review_rate": round(float(action.mean()), 6),
        "count_error_prevalence": round(float(mismatch.mean()), 6),
        "review_recall_when_count_wrong": round(float(action[mismatch].mean()), 6),
        "review_rate_when_count_correct": round(float(action[~mismatch].mean()), 6),
    }, per_episode


def fit_and_evaluate(basis, data, seed):
    (training, training_error), (validation, validation_error), *tests = data
    w, mean, scale, curve = train(encode(training, basis), training_error, seed)
    val_scores = scores(encode(validation, basis), w, mean, scale)
    threshold = threshold_for(val_scores, validation_error)
    assessments, episode_rewards = {}, {}
    for test_name, (packets, error) in zip(("nominal", "shifted"), tests):
        action = scores(encode(packets, basis), w, mean, scale) >= threshold
        assessments[test_name], episode_rewards[test_name] = metrics(action, error)
    return (w, mean, scale, threshold), curve, assessments, episode_rewards


class Gate:
    """Streaming CPU gate. Start a fresh instance at a recording boundary."""

    def __init__(self, checkpoint):
        with np.load(checkpoint, allow_pickle=False) as artifact:
            self.encoder = Encoder(artifact["basis"])
            self.weights = artifact["weights"]
            self.mean = artifact["mean"]
            self.scale = artifact["scale"]
            self.threshold = float(artifact["threshold"])

    def step(self, packet):
        packet = np.asarray(packet, dtype=np.float32)
        if packet.shape != (CELLS, len(FEATURE_CHANNELS)) or not np.isfinite(packet).all():
            raise ValueError("Expected one finite 24-cell thermal/tracker packet")
        value = float(scores(self.encoder.step(packet), self.weights, self.mean, self.scale))
        return value, value >= self.threshold


def main(graph, output):
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    with np.load(graph / "visual_basis.npz", allow_pickle=False) as source:
        basis = source["basis"]
    design = ((480, 62101), (100, 62102), (120, 62103), (120, 62104))
    data = [scene_batch(size, 84, seed, shifted=i == 3) for i, (size, seed) in enumerate(design)]
    results = {}
    episodes = {}
    for name, matrix in (("fly_visual", basis), ("raw_grid", np.eye(CELLS, dtype=np.float32))):
        print(f"Training {name}", flush=True)
        runs = [fit_and_evaluate(matrix, data, seed) for seed in (91, 92, 93)]
        results[name] = [
            {"policy_seed": seed, "training_rewards": curve, "tests": tests}
            for seed, (_, curve, tests, _) in zip((91, 92, 93), runs)
        ]
        episodes[name] = {split: np.mean([r[3][split] for r in runs], axis=0)
                          for split in ("nominal", "shifted")}
        if name == "fly_visual":
            # Seed 91 is the published checkpoint by design, independent of test scores.
            (weights, mean, scale, threshold), *_ = runs[0]
            np.savez_compressed(output / "fly_gate.npz", basis=matrix, weights=weights,
                                mean=mean, scale=scale, threshold=threshold)
            print("Saved fly gate (training seed 91)", flush=True)
    baselines = {}
    validation, validation_error = data[1]
    cutoff = threshold_for(validation[..., 2].sum(axis=-1), validation_error)
    for split, (packet, error) in zip(("nominal", "shifted"), data[2:]):
        baselines[split] = {name: metrics(action, error)[0] for name, action in (
            ("never_review", np.zeros_like(error, dtype=bool)),
            ("always_review", np.ones_like(error, dtype=bool)),
            ("weak_tracks_rule", packet[..., 2].sum(axis=-1) >= cutoff),
        )}
    rng = np.random.default_rng(62099)
    differences = {}
    for split in ("nominal", "shifted"):
        delta = episodes["fly_visual"][split] - episodes["raw_grid"][split]
        bootstrap = rng.choice(delta, size=(3000, len(delta)), replace=True).mean(axis=1)
        differences[split] = {"mean": float(delta.mean()), "episode_bootstrap_95": np.quantile(bootstrap, [0.025, 0.975]).tolist()}
    gate = Gate(output / "fly_gate.npz")
    packet = data[2][0][0]
    times = []
    observed = []
    for sample in np.tile(packet, (24, 1, 1)):
        t = perf_counter()
        value, _ = gate.step(sample)
        times.append((perf_counter() - t) * 1000)
        observed.append(value)
    reference = scores(encode(packet[None], basis)[0], gate.weights, gate.mean, gate.scale)
    np.testing.assert_allclose(observed[:len(packet)], reference, atol=2e-6)
    report = {
        "training_method": "contextual bandit with sampled-action policy gradients",
        "data": "synthetic thermal/tracker packets and synthetic independent count truth",
        "design": dict(zip(("train", "validation", "nominal", "shifted"), design)),
        "frames_per_episode": 84,
        "rate_hz": PACKET_HZ,
        "review_cost": REVIEW_COST,
        "assumed_review_residual": REVIEW_RESIDUAL,
        "results": results,
        "baselines": baselines,
        "paired_fly_minus_raw_grid": differences,
        "policy_step_ms_windows_cpu": dict(zip(("median", "p95"), np.quantile(times[84:], [0.5, 0.95]).tolist())),
        "checkpoint_streaming_check": "passed",
        "experiment_duration_s": round(perf_counter() - start, 3),
    }
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"runtime_s": report["experiment_duration_s"], "fly_vs_raw": differences}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.graph, args.output)
