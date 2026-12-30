"""Offline fixed-nut extrinsic calibration with moving, off-centre contact patches."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from .calibrate_multiframe import calibrate, fixed_nut_pose, read_records, reference_tcp_pose
from .estimator import Tracker, load_sdf
from .fingertip import face_anchor, initial_transforms
from .track import HERE


def fixture(path, translating_only=False, mesh_unit_m=0.01):
    field, _ = load_sdf(HERE / "nut_sdf.npz")
    T_GF, _ = initial_transforms()
    T_WO = fixed_nut_pose()
    R_nominal = np.diag([-1., 1., -1.])
    center_world = T_WO[:3, 3] + [0, 0, 0.009]
    gx, gz = np.meshgrid(np.linspace(-0.003, 0.003, 35),
                         np.linspace(-0.003, 0.003, 20), indexing="ij")
    sensor_truth, rest_mesh = {}, {}
    T_WF0 = np.eye(4)
    T_WF0[:3, :3], T_WF0[:3, 3] = R_nominal, center_world
    for side, sign in (("left", 1), ("right", -1)):
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler("xyz", [25*sign, -15, 50*sign], degrees=True).as_matrix()
        transform[:3, 3] = [0.003*sign, 0.022*sign, -0.002]
        sensor_truth[side] = transform
        a = face_anchor(field, sign, np.eye(4))
        points_o = np.stack((gx + sign*0.0015, np.full_like(gx, a[1]), gz + 0.009 + sign*0.001), axis=-1)
        points_o[..., 1] += sign*0.001
        T_SO = np.linalg.inv(np.linalg.solve(T_WO, T_WF0 @ transform))
        rest_mesh[side] = points_o @ T_SO[:3, :3].T + T_SO[:3, 3]

    count = 40
    data = {"frame_index": np.arange(count), "reference_timestamp": [],
            "tcp_pose": [], "capture_timestamp": [], "gripper_position": np.full(count, 0.5)}
    for side in ("left", "right"):
        data[side], data[side + "_rest"] = [], []
        data[side + "_serial"] = ["OG001783" if side == "left" else "OG001782"]*count
    for i in range(count):
        phase = 2*np.pi*i/count
        angles = [0, 0, 0] if translating_only else [6*np.sin(phase), 0.5*np.sin(3*phase), 5*np.cos(phase)]
        T_WF = np.eye(4)
        T_WF[:3, :3] = R_nominal @ Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        T_WF[:3, 3] = center_world + np.array([0.0003*np.sin(phase), 0.0002*np.cos(phase), 0.0003*np.sin(2*phase)])
        T_WG = T_WF @ np.linalg.inv(T_GF)
        data["tcp_pose"].append(np.r_[T_WG[:3, 3], Rotation.from_matrix(T_WG[:3, :3]).as_rotvec()])
        data["reference_timestamp"].append(1000+i*0.05)
        data["capture_timestamp"].append([1000+i*0.05, 1000+i*0.05+0.001])
        for side, sign in (("left", 1), ("right", -1)):
            T_OS = np.linalg.solve(T_WO, T_WF @ sensor_truth[side])
            rest = rest_mesh[side]
            normal_s = np.cross(rest[1, 0]-rest[0, 0], rest[0, 1]-rest[0, 0])
            normal_s /= np.linalg.norm(normal_s)
            local_o = rest @ T_OS[:3, :3].T + T_OS[:3, 3]
            surface_y = face_anchor(field, sign, np.eye(4))[1]
            displacement = (surface_y-local_o[..., 1])/(T_OS[:3, :3] @ normal_s)[1]
            current = rest + displacement[..., None]*normal_s
            data[side].append((current/mesh_unit_m).astype(np.float32))
            data[side + "_rest"].append((rest/mesh_unit_m).astype(np.float32))
    np.savez(path, **data)
    return sensor_truth


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        episode = root / "episode.npz"
        truth = fixture(episode)
        records, skipped = read_records([episode], fixed_nut_pose(), 20, 0.01)
        assert skipped == 0 and len(records) == 40
        field, _ = load_sdf(HERE / "nut_sdf.npz")
        extended, pitch = load_sdf(HERE / "nut_sdf.npz", padding_mm=5)
        padding_cells = np.ceil(0.005/pitch).astype(int)
        original = tuple(slice(int(n), int(n)+field.values.shape[i])
                         for i, n in enumerate(padding_cells))
        np.testing.assert_array_equal(extended.values[original], field.values)
        # A point just above the old Z bound must have a real exterior distance.
        probe = np.array([[0, 0, field.grid[2][-1] + 0.00036]])
        assert np.isfinite(extended(probe)).all() and extended(probe)[0] > 0
        try:
            field(probe)
        except ValueError:
            pass
        else:
            raise AssertionError("Regression probe must lie outside the original field")
        print("SDF extension preserves original samples and covers the old boundary overflow.")
        config = calibrate(records, 0.01, field)
        for side in ("left", "right"):
            estimated = np.asarray(config[side]["T_GS"])
            mm = np.linalg.norm(estimated[:3, 3]-truth[side][:3, 3])*1000
            deg = np.degrees(Rotation.from_matrix(estimated[:3, :3] @ truth[side][:3, :3].T).magnitude())
            assert mm < 0.05 and deg < 0.05, (side, mm, deg)
            print(side, f"extrinsic error {mm:.5f} mm, {deg:.5f} deg;",
                  "held-out RMS", config["initialization"]["calibration"][side]["held_out_rms_mm"])
        out = root / "config.json"
        subprocess.run([sys.executable, "-m", "xense_nut_pose.calibrate_multiframe", str(episode),
                        "--mesh-unit-m", "0.01", "--left-face", "positive-y",
                        "--output", str(out)], check=True, capture_output=True)
        saved = json.loads(out.read_text())
        assert saved["initialization"]["method"] == "fixed_nut_multiframe_sdf"
        assert saved["sdf_padding_mm"] == 5
        tracker = Tracker(out, HERE / "nut_sdf.npz")
        np.testing.assert_array_equal(tracker.field.values, extended.values)
        assert all("normal_alignment_rms_deg" in saved["initialization"]["calibration"][side]
                   for side in ("left", "right"))
        reference = reference_tcp_pose()
        T_WG = np.eye(4)
        T_WG[:3, :3] = Rotation.from_rotvec(reference[3:]).as_matrix()
        T_WG[:3, 3] = reference[:3]
        T_GF, _ = initial_transforms()
        expected_initial = np.linalg.solve(T_WG @ T_GF, fixed_nut_pose())
        np.testing.assert_allclose(saved["T_GO_initial"], expected_initial, atol=1e-10)
        changed_reference = reference.copy()
        changed_reference[0] += 0.001
        override_file = root / "different_tcp_reference.json"
        subprocess.run([sys.executable, "-m", "xense_nut_pose.calibrate_multiframe", str(episode),
                        "--mesh-unit-m", "0.01", "--left-face", "positive-y",
                        "--reference-tcp-pose", *map(str, changed_reference),
                        "--output", str(override_file)], check=True, capture_output=True)
        changed = json.loads(override_file.read_text())
        for side in ("left", "right"):
            np.testing.assert_allclose(changed[side]["T_GS"], saved[side]["T_GS"], atol=1e-10)
        np.testing.assert_allclose(changed["initialization"]["T_WO"], saved["initialization"]["T_WO"])
        assert not np.allclose(changed["T_GO_initial"], saved["T_GO_initial"])
        print("TCP reference changes tracking initial pose independently of nut pose and T_FS.")
        insufficient = root / "only_translation.npz"
        fixture(insufficient, translating_only=True)
        records, _ = read_records([insufficient], fixed_nut_pose(), 20, 0.01)
        try:
            calibrate(records, 0.01, field)
        except ValueError as exc:
            assert "orientation diversity" in str(exc)
        else:
            raise AssertionError("Translation-only data must not imply full extrinsic observability")
        millimetre_file = root / "millimetre_units.npz"
        fixture(millimetre_file, mesh_unit_m=0.001)
        mm_records, _ = read_records([millimetre_file], fixed_nut_pose(), 20, 0.01)
        mm_config = calibrate(mm_records, 0.001, field)
        for side in ("left", "right"):
            np.testing.assert_allclose(config[side]["T_GS"], mm_config[side]["T_GS"], atol=1e-6)
        print("Centimetre and millimetre input scales recover the same metric extrinsics.")
        print("Fixed-nut multiframe calibration, CLI, and degeneracy rejection passed.")
