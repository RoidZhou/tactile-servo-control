"""Plot growing pose JSONL files; no robot or tactile-server connections are made."""
import argparse
from collections import deque
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .estimator import euler_xyz, pose_change, rigid


VIEWS = ("absolute", "initial", "delta")


def plot_values(row, view, initial_pose=None):
    """Return accepted translation/Euler values, including compatibility with old logs."""
    if row.get("status") not in ("ok", "partial") or row.get("T_GO") is None:
        return None
    try:
        if view == "absolute":
            matrix = rigid(row.get("T_FO", row["T_GO"]), "logged pose")
            translation = matrix[:3, 3]*1000
            angles, locked = euler_xyz(Rotation.from_matrix(matrix[:3, :3]))
        else:
            if view == "initial" and row.get("from_initial_reference") != "first_accepted_pose":
                if initial_pose is None:
                    return None
                matrix = rigid(row.get("T_FO", row["T_GO"]), "logged pose")
                change = pose_change(matrix, initial_pose)
            else:
                change = row["from_initial" if view == "initial" else "delta"]
            translation = np.asarray(change["translation_mm"], dtype=float)
            if "euler_xyz_deg" in change:
                angles = change["euler_xyz_deg"]
                locked = bool(change.get("euler_gimbal_lock", False))
            else:
                angles, locked = euler_xyz(Rotation.from_rotvec(change["rotvec_deg"], degrees=True))
        angles = np.asarray(angles, dtype=float)
        if translation.shape != (3,) or angles.shape != (3,) or not np.isfinite(np.r_[translation, angles]).all():
            return None
        return translation, angles, locked
    except (KeyError, ValueError, TypeError):
        return None


class JsonlTail:
    """Read complete records only, retaining any partially written final line."""
    def __init__(self, path):
        self.path = Path(path)
        self.stream = None
        self.pending = b""
        self.invalid_lines = 0

    def poll(self):
        if self.stream is None:
            if not self.path.exists():
                return []
            self.stream = self.path.open("rb")
        chunk = self.stream.read(1024*1024)
        if not chunk:
            return []
        pieces = (self.pending+chunk).split(b"\n")
        self.pending = pieces.pop()
        records = []
        for line in pieces:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected a JSON object")
                records.append(row)
            except (ValueError, UnicodeDecodeError):
                self.invalid_lines += 1
        return records

    def close(self):
        if self.stream is not None:
            self.stream.close()


class PoseSeries:
    def __init__(self, view="initial", window_seconds=30.0, unwrap=True):
        if view not in VIEWS or not np.isfinite(window_seconds) or window_seconds <= 0:
            raise ValueError("Choose a valid view and a positive finite plot window")
        self.view, self.window_seconds, self.unwrap = view, window_seconds, unwrap
        self.samples = deque(maxlen=20000)
        self.start_time = None
        self.first_accepted_pose = None
        self.last_angles = None
        self.latest = {}
        self.latest_valid = False
        self.gimbal_lock = False

    def add(self, row):
        try:
            captures = np.asarray(row["capture_timestamp"], dtype=float)
            if captures.shape != (2,) or not np.isfinite(captures).all():
                return
            timestamp = float(captures.mean())
        except (KeyError, ValueError, TypeError):
            return
        if self.start_time is None:
            self.start_time = timestamp
        elapsed = timestamp-self.start_time
        if self.samples and elapsed < self.samples[-1][0]:
            return  # Ignore out-of-order records rather than draw backwards in time.
        if (self.view == "initial" and self.first_accepted_pose is None
                and row.get("status") in ("ok", "partial") and row.get("T_GO") is not None):
            try:
                self.first_accepted_pose = rigid(row.get("T_FO", row["T_GO"]), "logged pose").copy()
            except (ValueError, TypeError):
                pass
        values = plot_values(row, self.view, self.first_accepted_pose)
        self.latest, self.latest_valid = row, values is not None
        self.gimbal_lock = False
        if values is None:
            translation = angles = np.full(3, np.nan)
        else:
            translation, angles, self.gimbal_lock = values
            if self.unwrap and self.last_angles is not None:
                angles = angles+360*np.round((self.last_angles-angles)/360)
            self.last_angles = angles.copy()
        self.samples.append((elapsed, translation, angles))
        while self.samples and self.samples[0][0] < elapsed-self.window_seconds:
            self.samples.popleft()


class PoseFigure:
    def __init__(self, series, source):
        import matplotlib.pyplot as plt
        self.plt, self.series = plt, series
        self.fig, self.axes = plt.subplots(2, 3, sharex=True, figsize=(13, 8))
        self.fig.canvas.manager.set_window_title("Xense nut pose — live curves")
        self.fig.subplots_adjust(top=.76, bottom=.12, left=.075, right=.98, hspace=.33, wspace=.32)
        self.fig.suptitle("Xense nut pose | fixed-axis XYZ Euler angles", fontsize=14, y=.97)
        labels = {"absolute": "Absolute pose in reference frame",
                  "initial": "Change from first accepted pose of this run",
                  "delta": "Change from previous accepted pose"}
        self.fig.text(.1, .91, labels[series.view]+" | "+Path(source).name, fontsize=10)
        angle_mode = "continuous 360-degree branches" if series.unwrap else "standard Euler ranges"
        self.fig.text(.1, .865, "Rotation: Rz(yaw) Ry(pitch) Rx(roll) | "+angle_mode,
                      fontsize=9, color="0.35")
        self.status_text = self.fig.text(.1, .815, "Waiting for pose records...", fontsize=10)
        self.lines = []
        for axes, names, ylabel in zip(self.axes, [("X", "Y", "Z"), ("Roll X", "Pitch Y", "Yaw Z")],
                                       ["Translation (mm)", "Euler angle (deg)"]):
            lines = []
            for ax, name, color in zip(axes, names, ("#d34b4b", "#199769", "#3979cf")):
                lines.append(ax.plot([], [], color=color, lw=1.7, marker=".", markersize=2.5)[0])
                ax.set_title(name, color=color, fontsize=11)
                ax.set_ylabel(ylabel)
                ax.ticklabel_format(axis="y", style="plain", useOffset=False)
                ax.grid(alpha=.25)
            self.lines.append(lines)
        for ax in self.axes[-1]:
            ax.set_xlabel("Capture time (s)")
        self.fig.text(.1, .035, "Rejected frames break the curves. Partial poses remain estimates with weak directions.",
                      fontsize=9, color="0.35")

    def refresh(self):
        samples = self.series.samples
        if not samples:
            self.status_text.set_text("Waiting for pose records...")
            self.fig.canvas.draw_idle()
            return
        times = np.array([s[0] for s in samples])
        translations = np.stack([s[1] for s in samples])
        angles = np.stack([s[2] for s in samples])
        for axes, lines, values, minimum_span in zip(self.axes, self.lines,
                                                    (translations, angles), (.1, .2)):
            for j, (ax, line) in enumerate(zip(axes, lines)):
                line.set_data(times, values[:, j])
                finite = values[np.isfinite(values[:, j]), j]
                if len(finite):
                    low, high = float(finite.min()), float(finite.max())
                    center = (low+high)/2
                    half = max((high-low)*.55, minimum_span/2)
                    ax.set_ylim(center-half, center+half)
        end = float(times[-1])
        self.axes[-1, 0].set_xlim(max(0, end-self.series.window_seconds), max(1, end+.05))
        row = self.series.latest
        status = row.get("status", "unknown")
        frame = "F" if row.get("reference_frame") == "fingertip_center" else "G/TCP"
        rms = row.get("rms_mm")
        rms_text = f"{rms:.3f} mm" if isinstance(rms, (int, float)) else "--"
        text = f"Reference: {frame} | status: {status} | rank: {row.get('rank', '--')}/6 | SDF RMS: {rms_text}"
        if self.series.latest_valid:
            text += "\nXYZ mm: "+np.array2string(translations[-1], precision=3, floatmode="fixed")
            text += "   |   Euler deg: "+np.array2string(angles[-1], precision=3, floatmode="fixed")
        else:
            text += "\nNo accepted pose in this frame; curves are interrupted."
        if self.series.gimbal_lock:
            text += " | Euler gimbal lock: angles are not unique"
        self.status_text.set_text(text)
        self.status_text.set_color("#b46c00" if status == "partial" else
                                   "#b53030" if not self.series.latest_valid else "#1a714c")
        self.fig.canvas.draw_idle()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="Actual JSONL filename printed by track")
    parser.add_argument("--view", choices=VIEWS, default="initial")
    parser.add_argument("--window-seconds", type=float, default=30)
    parser.add_argument("--refresh-hz", type=float, default=10)
    parser.add_argument("--wrapped-euler", action="store_true",
                        help="Keep standard Euler angle ranges rather than continuous 360-degree branches")
    parser.add_argument("--save", type=Path, help="Render existing records to an image and exit without a GUI")
    args = parser.parse_args()
    if not np.isfinite([args.window_seconds, args.refresh_hz]).all() or min(args.window_seconds, args.refresh_hz) <= 0:
        parser.error("Window and refresh rate must be positive and finite")
    if args.save:
        import matplotlib
        matplotlib.use("Agg")
    series = PoseSeries(args.view, args.window_seconds, not args.wrapped_euler)
    reader = JsonlTail(args.log)
    try:
        figure = PoseFigure(series, args.log)
        if args.save:
            if not args.log.is_file():
                parser.error(f"Log file does not exist: {args.log}")
            while True:
                rows = reader.poll()
                for row in rows:
                    series.add(row)
                if reader.stream.tell() >= args.log.stat().st_size:
                    break
            figure.refresh()
            args.save.parent.mkdir(parents=True, exist_ok=True)
            figure.fig.savefig(args.save, dpi=160)
            print("Saved pose curves:", args.save)
            figure.plt.close(figure.fig)
            return
        if figure.fig.canvas.required_interactive_framework is None:
            parser.error("No GUI backend. Run from a desktop terminal with Tk/Qt, or use --save plot.png.")

        last_data_time = time.monotonic()

        def tick():
            nonlocal last_data_time
            try:
                rows = reader.poll()
                if rows:
                    last_data_time = time.monotonic()
                for row in rows:
                    series.add(row)
                figure.refresh()
                idle = time.monotonic()-last_data_time
                if idle > 2:
                    figure.status_text.set_text(figure.status_text.get_text()+
                                                f"\nNo new log records for {idle:.1f} s.")
                    figure.fig.canvas.draw_idle()
            except OSError as exc:
                figure.status_text.set_text(f"Waiting for log: {exc}")
                figure.fig.canvas.draw_idle()

        timer = figure.fig.canvas.new_timer(interval=max(1, round(1000/args.refresh_hz)))
        timer.add_callback(tick)
        figure.fig.canvas.mpl_connect("close_event", lambda event: timer.stop())
        tick()
        timer.start()
        figure.plt.show()
    finally:
        reader.close()


if __name__ == "__main__":
    main()
