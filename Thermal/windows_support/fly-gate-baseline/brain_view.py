"""Native activity history and section views of the selected FAFB skeletons."""

from concurrent.futures import ThreadPoolExecutor
import json
import tkinter as tk
from tkinter import ttk

import numpy as np


WIDTH, HEIGHT = 488, 258
PARTS = ("Optic lobe", "MeTu1", "TuBu08", "ER4d")
CHANNELS = ("Thermal peaks", "Confirmed tracks", "Weak tracks", "Tracked motion")
PART_COLORS = ("#79d7bd", "#aeb9fa", "#f2c876", "#f392a3")
BACKGROUND = np.array([12, 14, 18], dtype=np.uint8)


def clip_slab(segments, owners, axis, center, thickness):
    low, high = center - thickness / 2, center + thickness / 2
    a = segments[:, 0, axis]
    b = segments[:, 1, axis]
    inside = (np.maximum(a, b) >= low) & (np.minimum(a, b) <= high)
    segments, owners, a, b = segments[inside], owners[inside], a[inside], b[inside]
    step = b - a
    nonflat = step != 0
    u0, u1 = np.zeros_like(step), np.ones_like(step)
    with np.errstate(divide="ignore", invalid="ignore"):
        left = np.divide(low - a, step, where=nonflat, out=np.zeros_like(step))
        right = np.divide(high - a, step, where=nonflat, out=np.ones_like(step))
    u0[nonflat] = np.maximum(0, np.minimum(left, right))[nonflat]
    u1[nonflat] = np.minimum(1, np.maximum(left, right))[nonflat]
    xyz = segments[:, :1, :] + np.stack((u0, u1), axis=1)[..., None] * (
        segments[:, 1:2, :] - segments[:, :1, :]
    )
    return xyz, owners


def index_projection(xyz, owners, bounds, view, fraction, thickness, yaw, pitch,
                     width=WIDTH, height=HEIGHT):
    """Rasterize physical 3D segments into a reusable nearest-neuron pixel map."""
    low, high = bounds
    center = (low + high) / 2
    axis = {"X section": 0, "Y section": 1, "Z section": 2}.get(view)
    if axis is None:
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        rotate = np.array([[cy, 0, sy], [sp * sy, cp, -sp * cy], [-cp * sy, sp, cp * cy]], np.float32)
        xyz = (xyz - center) @ rotate.T
        span = np.maximum(np.abs(rotate[:2]) @ (high - low), 1)
        scale = min((width - 18) / span[0], (height - 18) / span[1])
    else:
        position = low[axis] + fraction * (high[axis] - low[axis])
        xyz, owners = clip_slab(xyz, owners, axis, position, thickness)
        plane = [i for i in range(3) if i != axis]
        order = [*plane, axis]
        xyz = (xyz - center)[..., order]
        span = np.maximum((high - low)[plane], 1)
        scale = min((width - 18) / span[0], (height - 18) / span[1])
    result = np.full(width * height, -1, dtype=np.int32)
    if not len(xyz):
        return result.reshape(height, width)
    # Uniform samples follow the reconstructed centreline, including both endpoints.
    xy = xyz[..., :2] * scale + np.array([width / 2, height / 2], dtype=np.float32)
    lengths = np.ceil(np.abs(np.diff(xy, axis=1)).max(axis=(1, 2))).astype(np.int32)
    counts = np.clip(lengths + 1, 2, 384)
    starts = np.cumsum(counts, dtype=np.int32) - counts
    ids = np.repeat(np.arange(len(xyz), dtype=np.int32), counts)
    u = (np.arange(len(ids), dtype=np.int32) - starts[ids]).astype(np.float32) / (
        counts[ids] - 1
    ).astype(np.float32)
    points = xy[ids, 0] + u[:, None] * (xy[ids, 1] - xy[ids, 0])
    px = np.rint(points).astype(np.int32)
    keep = (px[:, 0] >= 0) & (px[:, 0] < width) & (px[:, 1] >= 0) & (px[:, 1] < height)
    pixels = px[keep, 1] * width + px[keep, 0]
    ids, u = ids[keep], u[keep]
    depth = (xyz[ids, 0, 2] + u * (xyz[ids, 1, 2] - xyz[ids, 0, 2])).astype(np.float32)
    closest = np.full(width * height, np.inf, dtype=np.float32)
    np.minimum.at(closest, pixels, depth)
    visible = depth == closest[pixels]
    np.maximum.at(result, pixels[visible], owners[ids[visible]])
    return result.reshape(height, width)


class BrainPanel:
    def __init__(self, root, dataset):
        self.root = root
        self.dataset = dataset
        self.cache_root = dataset.parent / "review-replay-v5"
        self.projection_path = dataset.parent / "graph" / "activity-projections.npz"
        self.anatomy_path = dataset.parent / "graph" / "anatomy-v783.npz"
        self.bundle = {c["id"]: c for c in json.loads((dataset / "bundle.json").read_text())["captures"]}
        self.frame = ttk.Frame(root, padding=(3, 12, 12, 12))
        self.channel = tk.StringVar(value=CHANNELS[0])
        self.orientation = tk.StringVar(value="3D orbit")
        self.selected_part = tk.StringVar(value="All parts")
        self.gate_status = tk.StringVar(value="Loading cached activity")
        self.section_status = tk.StringVar()
        self.slice = tk.DoubleVar(value=50)
        self.depth = tk.DoubleVar(value=10)
        self.yaw, self.pitch = 0.12, -0.1
        self.pending = None
        self.geometry_worker = ThreadPoolExecutor(max_workers=1)
        self.geometry_job = None
        self.geometry_revision = 0
        self.cache = None
        self.current = 0
        self.pixels = None
        self.drag = None

        head = ttk.Frame(self.frame)
        head.pack(fill="x")
        ttk.Label(head, text="Fly-gate activity").pack(side="left")
        self.combo(head, self.channel, CHANNELS, self.show_current, 18)
        ttk.Label(self.frame, textvariable=self.gate_status, wraplength=WIDTH).pack(anchor="w", pady=4)
        self.chart = tk.Canvas(self.frame, width=WIDTH, height=148, bg="#101216", highlightthickness=0)
        self.chart.pack()
        legend = ttk.Frame(self.frame)
        legend.pack(fill="x", pady=(4, 10))
        for label, color in zip(PARTS, PART_COLORS):
            ttk.Label(legend, text=f"● {label}", foreground=color).pack(side="left", padx=(0, 10))

        controls = ttk.Frame(self.frame)
        controls.pack(fill="x")
        ttk.Label(controls, text="FAFB v783 anatomy").pack(side="left")
        self.combo(controls, self.selected_part, ("All parts", *PARTS), self.schedule_geometry, 11)
        self.combo(controls, self.orientation, ("3D orbit", "X section", "Y section", "Z section"),
                   self.schedule_geometry, 12)
        self.anatomy = tk.Canvas(self.frame, width=WIDTH, height=HEIGHT,
                                 bg="#0c0e12", highlightthickness=0)
        self.anatomy.pack(pady=4)
        self.anatomy.bind("<ButtonPress-1>", self.begin_orbit)
        self.anatomy.bind("<B1-Motion>", self.orbit)
        sliders = ttk.Frame(self.frame)
        sliders.pack(fill="x")
        ttk.Label(sliders, text="Section").pack(side="left")
        ttk.Scale(sliders, from_=0, to=100, length=124, variable=self.slice,
                  command=self.schedule_geometry).pack(side="left", padx=6)
        ttk.Label(sliders, text="Thickness").pack(side="left", padx=(8, 0))
        ttk.Scale(sliders, from_=1, to=32, length=98, variable=self.depth,
                  command=self.schedule_geometry).pack(side="left", padx=6)
        ttk.Label(self.frame, textvariable=self.section_status, wraplength=WIDTH).pack(anchor="w")
        self.frame.bind("<Destroy>", self.close_worker, add="+")
        self.read_geometry()

    def combo(self, parent, var, values, callback, width):
        box = ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=width)
        box.pack(side="right", padx=(6, 0))
        box.bind("<<ComboboxSelected>>", lambda _event: callback())

    def read_geometry(self):
        with np.load(self.projection_path, allow_pickle=False) as source:
            base = source["basis"]
            root_index = {int(root): i for i, root in enumerate(source["root_ids"])}
            projection_stage = source["stage"]
        with np.load(self.anatomy_path, allow_pickle=False) as anatomy:
            self.xyz, self.owners = anatomy["xyz"], anatomy["owner"]
            ids, self.stage = anatomy["root_ids"], anatomy["stage"]
        indices = [root_index[int(root)] for root in ids]
        np.testing.assert_array_equal(self.stage, projection_stage[indices])
        self.basis = base[:, indices]
        self.bounds = (self.xyz.min(axis=(0, 1)), self.xyz.max(axis=(0, 1)))
        self.colors = np.array([tuple(bytes.fromhex(PART_COLORS[level][1:])) for level in self.stage], dtype=np.float32)
        self.schedule_geometry()

    def load_capture(self, ident):
        self.cache = None
        path = self.cache_root / ident / "viewer.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as data:
                if str(data["thermal_hash"]) == self.bundle[ident]["thermal_pixels_sha256"]:
                    self.cache = {key: data[key] for key in ("packets", "parts", "time_s", "score", "request", "threshold")}
                    self.color_scale = np.maximum(0.02, np.quantile(self.cache["parts"], 0.95, axis=(0, 1)) * 2)
        self.current = 0
        self.show_current()

    def set_frame(self, index):
        self.current = index
        self.show_current()

    def begin_orbit(self, event):
        self.drag = (event.x, event.y)

    def orbit(self, event):
        if self.orientation.get() != "3D orbit" or self.drag is None:
            return
        x, y = self.drag
        self.drag = (event.x, event.y)
        self.yaw += (event.x - x) * 0.009
        self.pitch = np.clip(self.pitch + (event.y - y) * 0.009, -1.5, 1.5)
        self.schedule_geometry()

    def schedule_geometry(self, _value=None):
        self.geometry_revision += 1
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        self.pending = self.root.after(100, self.draw_geometry)

    def draw_geometry(self):
        self.pending = None
        if self.geometry_job is not None:
            return
        part = self.selected_part.get()
        view = self.orientation.get()
        fraction, thickness = self.slice.get() / 100, self.depth.get()
        if part == "All parts":
            xyz, owner = self.xyz, self.owners
            bounds = self.bounds
        else:
            keep = self.stage[self.owners] == PARTS.index(part)
            xyz, owner = self.xyz[keep], self.owners[keep]
            bounds = (xyz.min(axis=(0, 1)), xyz.max(axis=(0, 1)))
        status = f"{len(self.stage):,} matched neuron reconstructions"
        axis = {"X section": 0, "Y section": 1, "Z section": 2}.get(view)
        if axis is not None:
            low, high = bounds
            coordinate = low[axis] + fraction * (high[axis] - low[axis])
            status += f"  ·  {view[0]} {coordinate:.1f} µm  ·  {thickness:.1f} µm thick"
        else:
            status += "  ·  drag to rotate"
        self.geometry_job = self.geometry_worker.submit(
            index_projection, xyz, owner, bounds, view, fraction, thickness, self.yaw, self.pitch
        )
        self.accept_geometry(self.geometry_revision, status)

    def accept_geometry(self, revision, status):
        if not self.geometry_job.done():
            self.root.after(30, self.accept_geometry, revision, status)
            return
        job, self.geometry_job = self.geometry_job, None
        if revision == self.geometry_revision:
            self.pixels = job.result()
            self.section_status.set(status)
            self.paint_anatomy(CHANNELS.index(self.channel.get()))
        elif self.pending is None:
            self.draw_geometry()

    def close_worker(self, event):
        if event.widget is self.frame:
            self.geometry_worker.shutdown(wait=False, cancel_futures=True)

    def paint_anatomy(self, channel):
        if self.pixels is None:
            return
        strength = np.full(len(self.stage), 0.3, dtype=np.float32)
        if self.cache is not None:
            drive = np.einsum("p,pn->n", self.cache["packets"][self.current, :, channel], self.basis)
            strength = 0.22 + 0.78 * np.clip(drive / self.color_scale[channel], 0, 1)
        colors = np.uint8(self.colors * strength[:, None])
        rgb = np.broadcast_to(BACKGROUND, (HEIGHT, WIDTH, 3)).copy()
        drawn = self.pixels >= 0
        rgb[drawn] = colors[self.pixels[drawn]]
        header = f"P6\n{WIDTH} {HEIGHT}\n255\n".encode("ascii")
        self.photo = tk.PhotoImage(data=header + rgb.tobytes(), format="PPM")
        self.anatomy.delete("all")
        self.anatomy.create_image(0, 0, anchor="nw", image=self.photo)

    def show_current(self):
        channel = CHANNELS.index(self.channel.get())
        self.paint_anatomy(channel)
        self.chart.delete("all")
        if self.cache is None:
            self.gate_status.set("No matching replay cache for this capture")
            return
        i = self.current
        score, requested = self.cache["score"][i], self.cache["request"][i]
        self.gate_status.set(f"{'Request review' if requested else 'Keep tracking'}   ·   "
                             f"score {score:.3f}   ·   threshold {float(self.cache['threshold']):.3f}\n"
                             "Synthetic v0 policy, uncalibrated here   ·   simulated circuit activity")
        times = self.cache["time_s"]
        start = int(np.searchsorted(times, max(0., times[i] - 12)))
        elapsed = times[start:i + 1]
        values = self.cache["parts"][start:i + 1, :, channel]
        ceiling = max(0.04, float(np.max(values))) * 1.12
        for j in range(4):
            y = 21 + j * 31
            self.chart.create_line(43, y, WIDTH - 13, y, fill="#39404a", dash=(2, 3))
            self.chart.create_text(37, y, text=f"{ceiling * (1 - j / 3):.2f}", anchor="e", fill="#acb1b9")
        x = 44 + (elapsed - elapsed[0]) * (WIDTH - 58) / max(0.01, elapsed[-1] - elapsed[0])
        for stage, color in enumerate(PART_COLORS):
            y = 114 - values[:, stage] * 93 / ceiling
            points = np.column_stack((x, y)).ravel().tolist()
            if len(points) > 2:
                self.chart.create_line(*points, fill=color, width=1.7)
            self.chart.create_oval(x[-1] - 2, y[-1] - 2, x[-1] + 2, y[-1] + 2, fill=color, outline="")
        self.chart.create_text(44, 132, text=f"{elapsed[0]:.1f} s", anchor="w", fill="#acb1b9")
        self.chart.create_text(WIDTH - 13, 132, text=f"{elapsed[-1]:.1f} s", anchor="e", fill="#acb1b9")
