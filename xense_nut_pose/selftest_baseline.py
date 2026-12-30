"""Check first-accepted-pose comparison zero without connecting to hardware."""
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from .estimator import Tracker, pose_change
from .live_plot import PoseSeries
from .selftest import fixture
from .track import HERE, episode_pairs


def assert_change(actual, expected, atol=1e-9):
    for key in ("translation_mm", "rotvec_deg", "euler_xyz_deg"):
        np.testing.assert_allclose(actual[key], expected[key], atol=atol)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _, episode, truth = fixture(root)
        config_path = root/"config.json"
        config = json.loads(config_path.read_text())
        # In this fixture F and G coincide; enable fingertip outputs without changing the geometry.
        config.update(reference_frame="fingertip_center", T_GF=np.eye(4).tolist())
        config_path.write_text(json.dumps(config))
        tracker = Tracker(config_path, HERE/"nut_sdf.npz")
        frames, _ = next(episode_pairs(episode))
        empty = [dict(f, mesh=f["rest"], capture_timestamp=99+i*.001) for i, f in enumerate(frames)]
        row = tracker.update(empty)
        assert row["status"] == "insufficient_contact" and row["baseline"] is None
        skewed = [dict(f, capture_timestamp=99.5+i*.1) for i, f in enumerate(frames)]
        assert tracker.update(skewed)["status"] == "pair_skew"
        old_limit = tracker.max_rms_mm
        tracker.max_rms_mm = 1e-20
        rejected = tracker.update(frames)
        assert rejected["status"] == "poor_fit" and rejected["baseline"] is None
        assert tracker.session_initial is None and tracker.session_reference is None
        tracker.max_rms_mm = old_limit

        first = tracker.update(frames)
        assert first["status"] == "ok"
        assert first["from_initial_reference"] == "first_accepted_pose"
        reference = np.asarray(first["T_GO"])
        assert first["baseline"]["capture_timestamp"] == [f["capture_timestamp"] for f in frames]
        np.testing.assert_array_equal(first["baseline"]["T_GO"], reference)
        for key in ("translation_mm", "rotvec_deg", "euler_xyz_deg"):
            assert first["from_initial"][key] == [0.0, 0.0, 0.0]
            assert first["delta"][key] == [0.0, 0.0, 0.0]
        assert_change(first["from_config_initial"], pose_change(reference, tracker.initial))
        assert np.linalg.norm(first["from_config_initial"]["translation_mm"]) > 1
        original_baseline = json.dumps(first["baseline"], sort_keys=True)
        print("Rejected startup frames do not set the baseline; first accepted changes are exactly zero.")

        dR = Rotation.from_euler("xyz", [.4, -.5, .3], degrees=True).as_matrix()
        dt = np.array([.0003, -.0002, .0005])
        moved_frames = []
        for side, frame in zip(("left", "right"), frames):
            _, scale, transform = tracker.sensors[side]
            points_f = np.asarray(frame["mesh"])*scale @ transform[:3, :3].T + transform[:3, 3]
            moved_f = (points_f-truth[:3, 3]) @ dR.T + truth[:3, 3] + dt
            mesh = (moved_f-transform[:3, 3]) @ transform[:3, :3] / scale
            moved_frames.append(dict(frame, mesh=mesh.astype(np.float32),
                                     capture_timestamp=frame["capture_timestamp"]+1))
        second = tracker.update(moved_frames)
        assert second["status"] == "ok", second["status"]
        second_pose = np.asarray(second["T_GO"])
        np.testing.assert_allclose(second_pose[:3, 3], truth[:3, 3]+dt, atol=3e-5)
        assert_change(second["from_initial"], pose_change(second_pose, reference))
        assert_change(second["delta"], second["from_initial"])
        assert json.dumps(second["baseline"], sort_keys=True) == original_baseline
        for side in ("left", "right"):
            T_SG = np.linalg.inv(tracker.sensors[side][2])
            assert_change(second["sensor_poses"][side]["from_initial"],
                          pose_change(T_SG @ second_pose, T_SG @ reference))

        gap = [dict(f, capture_timestamp=f["capture_timestamp"]+2.5) for f in empty]
        assert tracker.update(gap)["status"] == "insufficient_contact"
        np.testing.assert_array_equal(tracker.previous, second_pose)
        returned = [dict(f, capture_timestamp=f["capture_timestamp"]+3) for f in frames]
        third = tracker.update(returned)
        assert third["status"] == "ok"
        third_pose = np.asarray(third["T_GO"])
        assert_change(third["from_initial"], pose_change(third_pose, reference))
        assert_change(third["delta"], pose_change(third_pose, second_pose))
        assert np.linalg.norm(third["from_initial"]["translation_mm"]) < .03
        assert json.dumps(third["baseline"], sort_keys=True) == original_baseline
        print("Known motion, rejected-frame gaps, sensor-frame changes and fixed session reference passed.")

        # A new log fragment must respect its recorded session baseline, even if it starts later.
        view = PoseSeries(view="initial")
        view.add(second)
        np.testing.assert_allclose(view.samples[-1][1], second["from_initial"]["translation_mm"])
        np.testing.assert_allclose(view.samples[-1][2], second["from_initial"]["euler_xyz_deg"])

        fresh = Tracker(root/"config.json", HERE/"nut_sdf.npz")
        restarted = fresh.update(moved_frames)
        assert restarted["status"] == "ok"
        assert restarted["from_initial"]["translation_mm"] == [0.0, 0.0, 0.0]
        assert restarted["baseline"]["capture_timestamp"] != first["baseline"]["capture_timestamp"]
        print("Viewer retains recorded baseline; a restarted tracker establishes a new baseline.")
    print("First-accepted-pose baseline checks passed. No hardware was connected.")


if __name__ == "__main__":
    main()
