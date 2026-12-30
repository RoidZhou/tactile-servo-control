"""Validate fingertip initialization and observable motion with synthetic SDK grids."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from .estimator import Tracker, load_sdf
from .fingertip import bootstrap, face_anchor, initial_transforms
from .selftest import fixture
from .track import HERE, episode_pairs


def check_bootstrap(directory):
    scale = 0.01  # SDK coordinates are centimetres.
    field, _ = load_sdf(HERE / "nut_sdf.npz")
    T_GF, initial = initial_transforms()
    row, col = np.meshgrid(np.linspace(-0.006, 0.006, 35),
                           np.linspace(-0.005, 0.005, 20), indexing="ij")
    surfaces, rest, frames, transforms = [], [], [], []
    for side, sign, angles in (("left", 1, [25, -15, 60]), ("right", -1, [-30, 20, -45])):
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        transform[:3, 3] = [0.003 * sign, 0.024 * sign, 0.002]
        anchor = face_anchor(field, sign, initial)
        surface = np.stack((col * sign, np.full_like(row, anchor[1]), row), axis=-1)
        free = surface + np.array([0, sign * 0.001, 0])

        def sensor_coords(points):
            return ((points - transform[:3, 3]) @ transform[:3, :3] / scale).astype(np.float32)

        frames.append({"mesh": sensor_coords(surface), "rest": sensor_coords(free),
                       "serial": "OG001783" if side == "left" else "OG001782",
                       "capture_timestamp": 100.0 + (0 if side == "left" else 0.001)})
        surfaces.append(surface)
        rest.append(free)
        transforms.append(transform)
    directions = {"left": ("+z", "+x"), "right": ("+z", "-x")}
    cfg = bootstrap(frames, scale, directions, 1, HERE / "nut_sdf.npz", 0.1)
    for side, truth in zip(("left", "right"), transforms):
        np.testing.assert_allclose(cfg[side]["T_GS"], truth, atol=1e-6)
    config = directory / "fingertip.json"
    config.write_text(json.dumps(cfg))
    snapshot = directory / "grasp.npz"
    arrays = {"capture_timestamp": [100.0, 100.001]}
    for side, frame in zip(("left", "right"), frames):
        arrays[side], arrays[side + "_rest"] = frame["mesh"], frame["rest"]
        arrays[side + "_serial"] = frame["serial"]
    np.savez(snapshot, **arrays)
    command = [sys.executable, "-m", "xense_nut_pose.fingertip", "bootstrap",
               "--snapshot", str(snapshot), "--mesh-unit-m", "0.01",
               "--left-face", "positive-y", "--left-row-axis=+z", "--left-col-axis=+x",
               "--right-row-axis=+z", "--right-col-axis=-x",
               "--output", str(directory / "bootstrap_cli.json")]
    subprocess.run(command, check=True, capture_output=True)
    generated = json.loads((directory / "bootstrap_cli.json").read_text())
    assert generated["initialization"]["reference"]["file"] == str(snapshot)
    tracker = Tracker(config, HERE / "nut_sdf.npz")
    first = tracker.update(frames)
    assert first["status"] == "partial" and first["rank"] == 3, first
    assert first["baseline"]["status"] == "partial" and first["baseline"]["rank"] == 3
    for key in ("translation_mm", "euler_xyz_deg", "rotvec_deg"):
        assert first["from_initial"][key] == [0.0, 0.0, 0.0]
    np.testing.assert_allclose(first["T_FO"], initial, atol=1e-6)
    np.testing.assert_allclose(first["T_tcp_O"], T_GF @ initial, atol=1e-6)
    for side in ("left", "right"):
        np.testing.assert_allclose(np.array(cfg[side]["T_GS"]) @
                                   np.array(first["sensor_poses"][side]["T_SO"]),
                                   first["T_FO"], atol=1e-9)
    rotation = Rotation.from_euler("xyz", [0.5, 0, -0.4], degrees=True).as_matrix()
    delta_t = np.array([0, 0.0004, 0])
    for frame, surface, transform in zip(frames, surfaces, transforms):
        moved = (surface - initial[:3, 3]) @ rotation.T + initial[:3, 3] + delta_t
        frame["mesh"] = ((moved - transform[:3, 3]) @ transform[:3, :3] / scale).astype(np.float32)
        frame["capture_timestamp"] += 0.05
    result = tracker.update(frames)
    assert result["status"] == "partial", result
    np.testing.assert_allclose(result["delta"]["translation_mm"][1], 0.4, atol=0.03)
    np.testing.assert_allclose(np.array(result["delta"]["rotvec_deg"])[[0, 2]], [0.5, -0.4], atol=0.05)
    print("Centred-contact bootstrap recovered two distinct sensor transforms.")
    print("Flat-face movement:", result["delta"], "rank:", result["rank"])
    episode = {"frame_index": [0, 1], "reference_timestamp": [100.0005, 100.0505],
               "capture_timestamp": [[100.0, 100.001], [100.05, 100.051]],
               "gripper_position": [0.5, 0.5]}
    for side, frame in zip(("left", "right"), frames):
        episode[side] = np.stack((arrays[side], frame["mesh"]))
        episode[side + "_rest"] = np.stack((arrays[side + "_rest"], frame["rest"]))
        episode[side + "_serial"] = [frame["serial"]] * 2
    recorded = directory / "flat_episode.npz"
    np.savez(recorded, **episode)
    command[command.index("--snapshot")] = "--episode"
    command[command.index(str(snapshot))] = str(recorded)
    command[-1] = str(directory / "bootstrap_episode.json")
    subprocess.run(command, check=True, capture_output=True)
    output = directory / "flat_pose.jsonl"
    subprocess.run([sys.executable, "-m", "xense_nut_pose.track", "replay", str(recorded),
                    "--start-frame", "1", "--config", str(config), "--output", str(output)],
                   check=True, capture_output=True)
    assert json.loads(output.read_text())["frame_index"] == 1
    try:
        bootstrap(frames, scale, {"left": ("+z", "+z"), "right": ("+z", "-x")},
                  1, HERE / "nut_sdf.npz", 0.1)
    except ValueError:
        pass
    else:
        raise AssertionError("Parallel grid directions should be rejected")


def check_from_tcp(directory):
    _, episode, truth = fixture(directory)
    source = json.loads((directory / "config.json").read_text())
    T_GF, initial = initial_transforms()
    Q = T_GF @ initial
    for side in ("left", "right"):
        source[side]["T_GS"] = (Q @ np.array(source[side]["T_GS"])).tolist()
    source["T_GO_initial"] = Q.tolist()
    tcp_config = directory / "tcp.json"
    tcp_config.write_text(json.dumps(source))
    config = directory / "converted.json"
    subprocess.run([sys.executable, "-m", "xense_nut_pose.fingertip", "from-tcp",
                    str(tcp_config), "--output", str(config)], check=True, capture_output=True)
    tracker = Tracker(config, HERE / "nut_sdf.npz")
    frames, _ = next(episode_pairs(episode))
    row = tracker.update(frames)
    assert row["status"] == "ok", row
    expected = initial @ truth
    estimate = np.asarray(row["T_FO"])
    assert np.linalg.norm(estimate[:3, 3] - expected[:3, 3]) < 0.0001
    assert Rotation.from_matrix(estimate[:3, :3] @ expected[:3, :3].T).magnitude() < np.radians(0.5)
    np.testing.assert_allclose(row["T_tcp_O"], T_GF @ estimate)
    output = directory / "poses.jsonl"
    subprocess.run([sys.executable, "-m", "xense_nut_pose.track", "replay", str(episode),
                    "--config", str(config), "--output", str(output)], check=True, capture_output=True)
    assert json.loads(output.read_text())["reference_frame"] == "fingertip_center"
    print("Measured extrinsic conversion and replay with edges/chamfers: rank", row["rank"])


def check_offcenter_landmarks(directory):
    scale = 0.01
    field, _ = load_sdf(HERE / "nut_sdf.npz")
    _, initial = initial_transforms()
    row, col = np.meshgrid(np.linspace(-0.003, 0.003, 35),
                           np.linspace(-0.003, 0.003, 20), indexing="ij")
    frames, anchors, transforms = [], {}, []
    for side, sign, dx, dz in (("left", 1, 0.002, -0.0015),
                              ("right", -1, -0.001, 0.002)):
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler("xyz", [20*sign, -10, 35*sign], degrees=True).as_matrix()
        transform[:3, 3] = [0.003, 0.024*sign, 0.002]
        anchor = face_anchor(field, sign, initial)
        surface = np.stack((col*sign + dx, np.full_like(row, anchor[1]), row + dz), axis=-1)
        free = surface + np.array([0, sign*0.001, 0])
        frame = {"serial": "OG001783" if side == "left" else "OG001782",
                 "capture_timestamp": 100 + (0 if side == "left" else 0.001)}
        for key, points in (("mesh", surface), ("rest", free)):
            frame[key] = ((points - transform[:3, 3]) @ transform[:3, :3] / scale).astype(np.float32)
        point_o = (surface[17, 9] - initial[:3, 3]) @ initial[:3, :3]
        anchors[side] = {"node": [17, 9], "point_O_mm": (point_o*1000).tolist()}
        frames.append(frame)
        transforms.append(transform)
    directions = {"left": ("+z", "+x"), "right": ("+z", "-x")}
    args = (frames, scale, directions, 1, HERE / "nut_sdf.npz", 0.1)
    centred = bootstrap(*args)
    config = bootstrap(*args, anchors=anchors)
    assert config["initialization"]["method"] == "known_contact_landmarks"
    for side, truth in zip(("left", "right"), transforms):
        wrong_t = np.asarray(centred[side]["T_GS"])[:3, 3]
        assert np.linalg.norm(wrong_t - truth[:3, 3]) > 0.002
        np.testing.assert_allclose(config[side]["T_GS"], truth, atol=1e-6)
    snapshot = directory / "offcenter.npz"
    data = {"capture_timestamp": [100, 100.001]}
    for side, frame in zip(("left", "right"), frames):
        data[side], data[side + "_rest"] = frame["mesh"], frame["rest"]
        data[side + "_serial"] = frame["serial"]
    np.savez(snapshot, **data)
    anchor_path = directory / "anchors.json"
    anchor_path.write_text(json.dumps(anchors))
    cfg_path = directory / "offcenter.json"
    subprocess.run([sys.executable, "-m", "xense_nut_pose.fingertip", "bootstrap",
                    "--snapshot", str(snapshot), "--mesh-unit-m", "0.01",
                    "--left-face", "positive-y", "--left-row-axis=+z", "--left-col-axis=+x",
                    "--right-row-axis=+z", "--right-col-axis=-x",
                    "--anchors", str(anchor_path), "--output", str(cfg_path)],
                   check=True, capture_output=True)
    result = Tracker(cfg_path, HERE / "nut_sdf.npz").update(frames)
    np.testing.assert_allclose(result["T_FO"], initial, atol=1e-6)
    invalid = json.loads(json.dumps(anchors))
    invalid["left"]["node"] = [35, 0]
    try:
        bootstrap(*args, anchors=invalid)
    except ValueError:
        pass
    else:
        raise AssertionError("Out-of-range anchor node was accepted")
    print("Off-centre grasp: known landmarks recover mounting without centroid alignment.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        check_bootstrap(directory)
        check_from_tcp(directory)
        check_offcenter_landmarks(directory)
        print("Fingertip-frame checks passed.")
