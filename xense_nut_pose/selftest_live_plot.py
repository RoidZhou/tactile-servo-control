"""Offline checks for pose/Euler output, streaming logs, and live-curve semantics."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import numpy as np
from scipy.spatial.transform import Rotation

from .estimator import euler_xyz, pose_change
from .live_plot import JsonlTail, PoseFigure, PoseSeries, plot_values
from .selftest import fixture
from .track import episode_pairs


def sample(timestamp, yaw, status="ok"):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [5, 1, yaw], degrees=True).as_matrix()
    pose[:3, 3] = [.001, -.002, .006]
    return {"capture_timestamp": [timestamp, timestamp+.001], "T_GO": pose.tolist(),
            "T_FO": pose.tolist(), "reference_frame": "fingertip_center", "status": status,
            "rank": 6 if status == "ok" else 5, "rms_mm": .3,
            "delta": pose_change(pose, np.eye(4)), "from_initial": pose_change(pose, np.eye(4))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, help="Save a synthetic-data curve preview")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tracker, episode, truth = fixture(root)
        frames, _ = next(episode_pairs(episode))
        row = tracker.update(frames)
        assert row["status"] == "ok"
        np.testing.assert_allclose(row["translation_mm"], truth[:3, 3]*1000, atol=.01)
        np.testing.assert_allclose(row["euler_xyz_deg"], [1, -2, 1.5], atol=.01)
        for view in ("absolute", "initial", "delta"):
            t, angles, locked = plot_values(row, view)
            np.testing.assert_allclose(t, truth[:3, 3]*1000 if view == "absolute" else np.zeros(3), atol=.01)
            np.testing.assert_allclose(angles, [1, -2, 1.5] if view == "absolute" else np.zeros(3), atol=.01)
            assert not locked

        # Relative Euler angles must come from the relative rotation matrix.
        initial = np.eye(4)
        initial[:3, :3] = Rotation.from_euler("xyz", [50, -20, 40], degrees=True).as_matrix()
        increment = Rotation.from_euler("xyz", [4, 7, -3], degrees=True)
        current = initial.copy()
        current[:3, :3] = increment.as_matrix() @ initial[:3, :3]
        change = pose_change(current, initial)
        np.testing.assert_allclose(change["euler_xyz_deg"], [4, 7, -3], atol=1e-10)
        legacy = dict(row, delta={"translation_mm": [1, 2, 3], "rotvec_deg": [4, 7, -3]})
        _, angles, _ = plot_values(legacy, "delta")
        np.testing.assert_allclose(Rotation.from_euler("xyz", angles, degrees=True).as_matrix(),
                                   Rotation.from_rotvec([4, 7, -3], degrees=True).as_matrix(), atol=1e-12)
        angles, locked = euler_xyz(Rotation.from_euler("y", 90, degrees=True))
        assert locked
        np.testing.assert_allclose(Rotation.from_euler("xyz", angles, degrees=True).as_matrix(),
                                   Rotation.from_euler("y", 90, degrees=True).as_matrix(), atol=1e-12)
        json.dumps(change, allow_nan=False)
        print("Metric translation, fixed-axis XYZ Euler angles, relative rotations and gimbal lock passed.")

        series = PoseSeries(view="absolute", window_seconds=2)
        series.add(sample(100, 179))
        series.add(sample(101, -179, "partial"))
        np.testing.assert_allclose(series.samples[-1][2][2], 181)
        rejected = sample(101.5, -178, "poor_fit")
        rejected["T_GO"] = rejected["T_FO"] = None
        series.add(rejected)
        assert np.isnan(series.samples[-1][1]).all() and np.isnan(series.samples[-1][2]).all()
        assert not series.latest_valid
        series.add(sample(102, -178))
        np.testing.assert_allclose(series.samples[-1][2][2], 182)
        series.add(sample(104, -177))
        assert series.samples[0][0] >= series.samples[-1][0]-2
        wrapped = PoseSeries(view="absolute", unwrap=False)
        wrapped.add(sample(100, 179))
        wrapped.add(sample(101, -179))
        np.testing.assert_allclose(wrapped.samples[-1][2][2], -179)
        old_log = PoseSeries(view="initial")
        old_log.add(sample(100, 179))
        np.testing.assert_allclose(old_log.samples[-1][1], [0, 0, 0])
        np.testing.assert_allclose(old_log.samples[-1][2], [0, 0, 0], atol=1e-12)
        old_log.add(sample(101, -179))
        np.testing.assert_allclose(old_log.samples[-1][2], [0, 0, 2], atol=1e-12)
        print("Euler branch continuity, rejection gaps, partial poses and bounded history passed.")

        path = root/"stream.jsonl"
        reader = JsonlTail(path)
        assert reader.poll() == []
        payload = json.dumps(row).encode()
        with path.open("wb") as out:
            out.write(payload[:len(payload)//2])
            out.flush()
            assert reader.poll() == []
            out.write(payload[len(payload)//2:]+b"\ninvalid\n")
            out.flush()
            assert reader.poll() == [row]
            assert reader.invalid_lines == 1
            out.write(json.dumps(rejected).encode()+b"\n")
            out.flush()
            assert reader.poll() == [rejected]
        reader.close()
        image = root/"curves.png"
        subprocess.run([sys.executable, "-m", "xense_nut_pose.live_plot", str(path),
                        "--save", str(image)], check=True, capture_output=True)
        assert image.stat().st_size > 1000
        print("Partial JSON writes, growing-file reads, old-log compatibility and export CLI passed.")

        if args.preview:
            demo = PoseSeries(view="absolute", window_seconds=30)
            for i, ts in enumerate(np.linspace(100, 120, 201)):
                r = sample(ts, 175+8*np.sin(i/40), "partial")
                matrix = np.asarray(r["T_FO"])
                matrix[:3, 3] = np.array([1+.4*np.sin(i/17), -1.8+.3*np.cos(i/23), 6.6+.5*np.sin(i/30)])/1000
                r["T_GO"] = r["T_FO"] = matrix.tolist()
                if 80 <= i <= 88:
                    r.update(status="poor_fit", T_GO=None, T_FO=None)
                demo.add(r)
            figure = PoseFigure(demo, "synthetic_demo.jsonl")
            figure.fig.suptitle("Offline preview | synthetic data, not robot measurements", fontsize=14, y=.97)
            figure.refresh()
            args.preview.parent.mkdir(parents=True, exist_ok=True)
            figure.fig.savefig(args.preview, dpi=160)
            figure.plt.close(figure.fig)
            print("Saved synthetic preview:", args.preview)
    print("Live-plot offline checks passed. No hardware was connected.")


if __name__ == "__main__":
    main()
