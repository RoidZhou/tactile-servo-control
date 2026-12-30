"""Live mesh inspection and SDF tracking, or replay an aligned episode."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .estimator import Tracker
from .frames import meshes, SIDES


HERE = Path(__file__).resolve().parent


def open_pose_log(path):
    """Create a new session log, preserving existing files even on a name collision."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path
    stamp = time.strftime("%Y%m%d_%H%M%S")
    attempt = 0
    while True:
        try:
            return candidate.open("x", encoding="utf-8", buffering=1)
        except FileExistsError:
            attempt += 1
            tag = stamp if attempt == 1 else f"{stamp}_{attempt}"
            candidate = path.with_name(f"{path.stem}_{tag}{path.suffix}")


def live_pairs(args, skew_ms):
    from gello.zmq_core.tactile_node import ZMQClientTactile
    with ExitStack() as stack:
        clients = []
        for port in [args.left_port, args.right_port]:
            client = ZMQClientTactile(port, args.host, timeout_ms=3000)
            stack.callback(client.close)
            clients.append(client)
        cursors = [None, None]
        last_pair = time.monotonic()
        while True:
            # Only timestamps are transferred during the search. Histories are bounded.
            times = [c.recording_timestamps(t) for c, t in zip(clients, cursors)]
            candidates = [(min(l, r), -abs(l-r), l, r) for l in times[0] for r in times[1]
                          if abs(l-r) * 1000 <= skew_ms and min(l, r) >= time.time() - 2]
            if candidates:
                _, _, l, r = max(candidates)
                frames = [c.read_at(ts, 1e-5, last)
                          for c, ts, last in zip(clients, [l, r], cursors)]
                if all(f is not None and f.get("valid") for f in frames):
                    actual = [float(f["capture_timestamp"]) for f in frames]
                    if abs(actual[0]-actual[1]) * 1000 <= skew_ms:
                        cursors = actual
                        last_pair = time.monotonic()
                        yield frames, {}
            if time.monotonic() - last_pair > 10:
                print("Waiting for a fresh synchronized pair. Check capture clocks, mesh nodes and skew.",
                      file=sys.stderr, flush=True)
                last_pair = time.monotonic()
            time.sleep(0.02)


def episode_pairs(path, start_frame=0):
    with np.load(path, allow_pickle=False) as data:
        columns = {key: data[key] for key in data.files}
    count = len(columns["frame_index"])
    if not 0 <= start_frame < count:
        raise ValueError("Start frame must be within the recorded episode")
    if any(len(v) != count for v in columns.values()) or not np.array_equal(columns["frame_index"], np.arange(count)):
        raise ValueError("Inconsistent episode lengths or frame indices")
    for i in range(start_frame, count):
        frames = [{"mesh": columns[side][i], "rest": columns[side + "_rest"][i],
                   "serial": str(columns[side + "_serial"][i]),
                   "capture_timestamp": float(columns["capture_timestamp"][i, j])}
                  for j, side in enumerate(SIDES)]
        yield frames, {"frame_index": i, "reference_timestamp": float(columns["reference_timestamp"][i]),
                       "gripper_position": float(columns["gripper_position"][i])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    inspect = mode.add_parser("inspect")
    live = mode.add_parser("live")
    replay = mode.add_parser("replay")
    for p in (inspect, live):
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--left-port", type=int, default=5100)
        p.add_argument("--right-port", type=int, default=5101)
    inspect.add_argument("--max-pair-skew-ms", type=float, default=20)
    inspect.add_argument("--snapshot", type=Path)
    replay.add_argument("episode", type=Path)
    replay.add_argument("--start-frame", type=int, default=0)
    for p in (live, replay):
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--sdf", type=Path, default=HERE / "nut_sdf.npz")
        p.add_argument("--output", type=Path, required=True,
                       help="JSONL path; adds a timestamp if the file already exists")
        p.add_argument("--plot", action="store_true", help="Open a separate live curve window")
        p.add_argument("--plot-view", choices=("absolute", "initial", "delta"), default="initial",
                       help="Plot absolute pose, change from the first accepted pose (default), or per-frame change")
        p.add_argument("--plot-window-seconds", type=float, default=30)
        p.add_argument("--plot-wrapped-euler", action="store_true",
                       help="Plot the standard Euler ranges without continuous 360-degree branches")
    args = parser.parse_args()
    if args.mode != "inspect" and (not np.isfinite(args.plot_window_seconds) or args.plot_window_seconds <= 0):
        parser.error("--plot-window-seconds must be positive and finite")
    if args.mode == "inspect":
        pairs = live_pairs(args, args.max_pair_skew_ms)
        try:
            frames, _ = next(pairs)
            arrays = {}
            for side, frame in zip(SIDES, frames):
                mesh, rest = meshes(frame)
                print(side, frame["serial"], frame["capture_timestamp"], mesh.shape,
                      "rest XYZ extent (SDK units)", np.ptp(rest, axis=(0, 1)))
                arrays[side], arrays[side + "_rest"] = mesh, rest
                arrays[side + "_serial"] = frame["serial"]
            arrays["capture_timestamp"] = [f["capture_timestamp"] for f in frames]
            if args.snapshot:
                with args.snapshot.open("xb") as out:
                    np.savez(out, **arrays)
        finally:
            pairs.close()
        return
    tracker = Tracker(args.config, args.sdf)
    pairs = (episode_pairs(args.episode, args.start_frame) if args.mode == "replay"
             else live_pairs(args, tracker.max_skew_ms))
    try:
        with open_pose_log(args.output) as out:
            print("Writing pose JSONL to:", out.name, file=sys.stderr, flush=True)
            plotter = None
            if args.plot:
                command = [sys.executable, "-m", "xense_nut_pose.live_plot", str(Path(out.name).resolve()),
                           "--view", args.plot_view, "--window-seconds", str(args.plot_window_seconds)]
                if args.plot_wrapped_euler:
                    command.append("--wrapped-euler")
                try:
                    plotter = subprocess.Popen(command, start_new_session=True)
                except OSError as exc:
                    print(f"Could not open curve window; tracking continues: {exc}", file=sys.stderr, flush=True)
            for frames, metadata in pairs:
                row = dict(metadata, **tracker.update(frames))
                line = json.dumps(row, allow_nan=False)
                print(line, file=out)
                print(line, flush=True)
                if plotter is not None and plotter.poll() is not None:
                    print("Curve window exited; pose tracking continues.", file=sys.stderr, flush=True)
                    plotter = None
    finally:
        pairs.close()


if __name__ == "__main__":
    main()
