"""Review packed thermal captures and save independent supervision labels."""

import argparse
import json
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

from pack_captures import read_csv, read_order


DISPLAY_SCALE = 4
DISPLAY_WIDTH, DISPLAY_HEIGHT = 160 * DISPLAY_SCALE, 120 * DISPLAY_SCALE
LUT = np.column_stack([np.interp(
    np.arange(256), [0, 58, 116, 175, 224, 255], channel
) for channel in ([0, 59, 152, 228, 253, 252], [0, 10, 39, 101, 183, 255], [4, 91, 89, 47, 45, 182])]).astype(np.uint8)
BOX_COLORS = {"person": "#a6ff9f", "screen": "#78d5ff", "printer": "#78d5ff",
              "laptop": "#78d5ff", "other equipment": "#78d5ff"}


def bundle_order(directory):
    bundle = json.loads((directory / "bundle.json").read_text(encoding="utf-8"))
    return read_order(directory / bundle["order_file"], {row["id"] for row in bundle["captures"]})


class ReviewData:
    def __init__(self, directory, ident):
        asset = directory / "captures" / ident
        self.frames = np.load(asset / "thermal.npy", mmap_mode="r", allow_pickle=False)
        self.times = np.load(asset / "time_s.npy", mmap_mode="r", allow_pickle=False)
        self.index = read_csv(asset / "frames.csv")
        self.path = directory / "annotations" / f"{ident}.json"
        if self.path.is_file():
            self.annotations = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.annotations = {"schema_version": 1, "capture": ident, "intervals": [],
                                "boxes": [], "complete_frames": []}
        if self.annotations["schema_version"] != 1 or self.annotations["capture"] != ident:
            raise ValueError(f"Unexpected annotations in {self.path.name}")

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.annotations, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def count_at(self, index):
        for row in self.annotations["intervals"]:
            if row["start"] <= index <= row["end"]:
                return row["visible_people"], "reviewed" if row["visible_people"] is not None else "uncertain"
        if self.index[index]["known_count"] == "0":
            return 0, "certified negative"
        return None, "unreviewed" if self.index[index]["eligible"] == "1" else "context only"

    def save_interval(self, start, end, count, note):
        # Replace the selected range while retaining previously reviewed portions outside it.
        intervals = [{"start": start, "end": end, "visible_people": count, "note": note}]
        for row in self.annotations["intervals"]:
            if row["end"] < start or row["start"] > end:
                intervals.append(row)
            else:
                if row["start"] < start:
                    intervals.append({**row, "end": start - 1})
                if row["end"] > end:
                    intervals.append({**row, "start": end + 1})
        self.annotations["intervals"] = sorted(intervals, key=lambda row: row["start"])
        self.annotations["complete_frames"] = [
            frame for frame in self.annotations["complete_frames"]
            if not (start <= frame <= end) or self.count_at(frame)[0] == self.person_boxes(frame)
        ]
        self.save()

    def person_boxes(self, index):
        return sum(row["kind"] == "person" and row["start"] == index for row in self.annotations["boxes"])

    def add_box(self, start, end, kind, rect):
        self.annotations["boxes"].append({"kind": kind, "start": start, "end": end, "xyxy": rect})
        if kind == "person" and start in self.annotations["complete_frames"]:
            self.annotations["complete_frames"].remove(start)
        self.save()

    def undo_box(self, index):
        boxes = self.annotations["boxes"]
        for i in reversed(range(len(boxes))):
            row = boxes[i]
            if row["start"] <= index <= row["end"]:
                boxes.pop(i)
                if row["kind"] == "person" and index in self.annotations["complete_frames"]:
                    self.annotations["complete_frames"].remove(index)
                self.save()
                return True
        return False

    def finish_frame(self, index):
        count, _ = self.count_at(index)
        if count is None or self.person_boxes(index) != count:
            raise ValueError("Save a confirmed count and draw one person box per visible person first.")
        complete = self.annotations["complete_frames"]
        if index not in complete:
            complete.append(index)
            complete.sort()
            self.save()


class Reviewer:
    def __init__(self, root, directory):
        self.root = root
        self.directory = directory
        self.index = 0
        self.timer = None
        self.drag = None
        self.guide = None
        self.select = tk.StringVar(value=bundle_order(directory)[0])
        self.position = tk.StringVar()
        self.status = tk.StringVar()
        self.range_label = tk.StringVar()
        self.count = tk.StringVar()
        self.note = tk.StringVar()
        self.kind = tk.StringVar(value="person")
        self.brain = None
        self.show_brain = tk.BooleanVar(value=True)

        root.title("Thermal training review")
        panel = ttk.Frame(root, padding=12)
        panel.grid(sticky="nsew")
        top = ttk.Frame(panel)
        top.pack(fill="x")
        ttk.Label(top, text="Capture").pack(side="left")
        combo = ttk.Combobox(top, state="readonly", width=11, values=bundle_order(directory),
                             textvariable=self.select)
        combo.pack(side="left", padx=6)
        combo.bind("<<ComboboxSelected>>", self.load)
        ttk.Label(top, textvariable=self.position).pack(side="left", padx=8)
        graph = directory.parent / "graph"
        if (graph / "activity-projections.npz").is_file() and (graph / "anatomy-v783.npz").is_file():
            from brain_view import BrainPanel
            self.brain = BrainPanel(root, directory)
            self.brain.frame.grid(row=0, column=1, sticky="n")
            ttk.Checkbutton(top, text="Brain view", variable=self.show_brain,
                            command=self.toggle_brain).pack(side="right")
        self.canvas = tk.Canvas(panel, width=DISPLAY_WIDTH, height=DISPLAY_HEIGHT, bg="#08060b",
                                highlightthickness=0, cursor="crosshair")
        self.canvas.pack(pady=(8, 4))
        self.canvas.bind("<ButtonPress-1>", self.begin_box)
        self.canvas.bind("<B1-Motion>", self.drag_box)
        self.canvas.bind("<ButtonRelease-1>", self.end_box)
        self.slider = tk.Scale(panel, orient="horizontal", from_=0, to=1, showvalue=False,
                               command=self.seek)
        self.slider.pack(fill="x")

        nav = ttk.Frame(panel)
        nav.pack(fill="x", pady=4)
        self.button(nav, "Play / pause", self.toggle)
        self.button(nav, "◀ Frame", lambda: self.move(-1))
        self.button(nav, "Frame ▶", lambda: self.move(1))
        self.button(nav, "Mark start", lambda: self.mark(0))
        self.button(nav, "Mark end", lambda: self.mark(1))
        self.button(nav, "This frame", self.current_range)
        ttk.Label(nav, textvariable=self.range_label).pack(side="left", padx=5)

        labels = ttk.Frame(panel)
        labels.pack(fill="x", pady=4)
        ttk.Label(labels, text="Visible people").pack(side="left")
        ttk.Entry(labels, textvariable=self.count, width=4).pack(side="left", padx=5)
        ttk.Label(labels, text="Note").pack(side="left")
        ttk.Entry(labels, textvariable=self.note, width=23).pack(side="left", padx=5)
        self.button(labels, "Save count", lambda: self.save_interval(False))
        self.button(labels, "Mark uncertain", lambda: self.save_interval(True))

        boxes = ttk.Frame(panel)
        boxes.pack(fill="x", pady=4)
        ttk.Label(boxes, text="Drag a box for").pack(side="left")
        ttk.Combobox(boxes, values=list(BOX_COLORS), textvariable=self.kind,
                     state="readonly", width=15).pack(side="left", padx=5)
        self.button(boxes, "Undo last box here", self.undo_box)
        self.button(boxes, "Confirm all people boxed", self.finish_frame)
        ttk.Label(panel, textvariable=self.status, wraplength=DISPLAY_WIDTH).pack(anchor="w", pady=4)
        self.load()

    @staticmethod
    def button(frame, label, callback):
        ttk.Button(frame, text=label, command=callback).pack(side="left", padx=(0, 4))

    def load(self, _event=None):
        self.pause()
        self.data = ReviewData(self.directory, self.select.get())
        self.index = 0
        self.window = [0, 0]
        self.count.set("")
        self.note.set("")
        self.low, self.high = np.percentile(self.data.frames[::max(1, len(self.data.frames) // 12)], [30, 99.6])
        if self.brain is not None:
            self.brain.load_capture(self.select.get())
        self.slider.configure(to=len(self.data.frames) - 1)
        self.slider.set(0)
        self.render()

    def toggle_brain(self):
        if self.show_brain.get():
            self.brain.frame.grid()
            self.brain.set_frame(self.index)
        else:
            self.brain.frame.grid_remove()

    def seek(self, index):
        self.index = int(float(index))
        self.render()

    def move(self, amount):
        self.pause()
        self.index = min(max(self.index + amount, 0), len(self.data.frames) - 1)
        self.slider.set(self.index)
        self.render()

    def toggle(self):
        if self.timer is None:
            if self.index == len(self.data.frames) - 1:
                self.index = 0
                self.slider.set(0)
                self.render()
            self.schedule()
        else:
            self.pause()

    def schedule(self):
        if self.index + 1 < len(self.data.frames):
            elapsed = self.data.times[self.index + 1] - self.data.times[self.index]
            self.timer = self.root.after(max(1, round(1000 * elapsed)), self.advance)

    def advance(self):
        self.timer = None
        self.index += 1
        self.slider.set(self.index)
        self.render()
        self.schedule()

    def pause(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def mark(self, which):
        self.pause()
        self.window[which] = self.index
        self.render()

    def current_range(self):
        self.pause()
        self.window[:] = [self.index, self.index]
        self.render()

    def range_to_save(self):
        start, end = self.window
        if start > end:
            raise ValueError("Mark a start frame before or at the end frame.")
        return start, end

    def save_interval(self, uncertain):
        self.pause()
        try:
            start, end = self.range_to_save()
            count = None if uncertain else int(self.count.get())
            if count is not None and count < 0:
                raise ValueError("Visible people must be zero or a positive integer.")
            self.data.save_interval(start, end, count, self.note.get().strip())
        except (OSError, ValueError) as error:
            messagebox.showerror("Unable to save interval", str(error), parent=self.root)
            return
        self.render()

    def finish_frame(self):
        self.pause()
        try:
            self.data.finish_frame(self.index)
        except (OSError, ValueError) as error:
            messagebox.showerror("Unable to confirm frame", str(error), parent=self.root)
            return
        self.render()

    def begin_box(self, event):
        self.pause()
        self.drag = (event.x, event.y)
        self.guide = self.canvas.create_rectangle(event.x, event.y, event.x, event.y, outline="white")

    def drag_box(self, event):
        if self.drag is not None:
            self.canvas.coords(self.guide, *self.drag, event.x, event.y)

    def end_box(self, event):
        if self.drag is None:
            return
        a, b = self.drag
        self.drag = None
        self.canvas.delete(self.guide)
        x0, x1 = sorted((a, event.x))
        y0, y1 = sorted((b, event.y))
        rect = [max(0, x0 // DISPLAY_SCALE), max(0, y0 // DISPLAY_SCALE),
                min(160, (x1 + DISPLAY_SCALE - 1) // DISPLAY_SCALE),
                min(120, (y1 + DISPLAY_SCALE - 1) // DISPLAY_SCALE)]
        if rect[2] <= rect[0] or rect[3] <= rect[1] or (x1 - x0 < 3 and y1 - y0 < 3):
            return
        kind = self.kind.get()
        try:
            start, end = (self.index, self.index) if kind == "person" else self.range_to_save()
            if not start <= self.index <= end:
                raise ValueError("Draw an equipment box on a frame inside the selected interval.")
            self.data.add_box(start, end, kind, rect)
        except (OSError, ValueError) as error:
            messagebox.showerror("Unable to save box", str(error), parent=self.root)
        self.render()

    def undo_box(self):
        self.pause()
        try:
            self.data.undo_box(self.index)
        except OSError as error:
            messagebox.showerror("Unable to undo box", str(error), parent=self.root)
        self.render()

    def render(self):
        frame = self.data.frames[self.index]
        shade = np.rint(np.clip((frame - self.low) / max(0.01, self.high - self.low), 0, 1) * 255).astype(np.uint8)
        rgb = LUT[shade].repeat(DISPLAY_SCALE, axis=0).repeat(DISPLAY_SCALE, axis=1)
        header = f"P6\n{DISPLAY_WIDTH} {DISPLAY_HEIGHT}\n255\n".encode("ascii")
        self.photo = tk.PhotoImage(data=header + rgb.tobytes(), format="PPM")
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        for row in self.data.annotations["boxes"]:
            if row["start"] <= self.index <= row["end"]:
                rect = [n * DISPLAY_SCALE for n in row["xyxy"]]
                self.canvas.create_rectangle(*rect, outline=BOX_COLORS[row["kind"]], width=2)
        metadata = self.data.index[self.index]
        self.position.set(f'{metadata["stem"]}   ·   {self.data.times[self.index]:.2f} s   ·   {len(self.data.frames)} frames')
        self.range_label.set(f"Range {self.window[0]}–{self.window[1]}")
        count, source = self.data.count_at(self.index)
        count_text = f"{source}, {count} people" if count is not None else source
        complete = "   ·   all people boxed" if self.index in self.data.annotations["complete_frames"] else ""
        context = "   ·   replay context only" if metadata["eligible"] == "0" else ""
        self.status.set(count_text + complete + context)
        if self.brain is not None and self.show_brain.get():
            self.brain.set_frame(self.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--check", action="store_true", help="check inputs without opening a window")
    args = parser.parse_args()
    if args.check:
        for ident in bundle_order(args.dataset):
            data = ReviewData(args.dataset, ident)
            print(f"{ident}: {len(data.frames)} frames, {len(data.annotations['intervals'])} reviewed intervals")
        return
    root = tk.Tk()
    Reviewer(root, args.dataset)
    root.mainloop()


if __name__ == "__main__":
    main()
