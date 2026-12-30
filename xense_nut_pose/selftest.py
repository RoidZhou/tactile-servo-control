"""Offline end-to-end fixture: two XYZ grids -> gripper-frame nut pose."""
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .track import HERE, Tracker, episode_pairs


def fixture(directory, mesh_unit_m=0.01):
    cfg = json.loads((HERE / "config.example.json").read_text())
    cfg["T_GO_initial"] = np.eye(4).tolist()
    for side, angle in (("left", 90), ("right", -90)):
        t = np.eye(4)
        t[:3, :3] = Rotation.from_euler("x", angle, degrees=True).as_matrix()
        t[:3, 3] = [0.002, np.sign(angle) * 0.020, 0.009]
        cfg[side].update(T_GS=t.tolist(), mesh_unit_m=mesh_unit_m)
    path = directory / "config.json"
    path.write_text(json.dumps(cfg))
    tracker = Tracker(path, HERE / "nut_sdf.npz")
    x, z = np.meshgrid(np.linspace(-0.014, 0.014, 35), np.linspace(0.0002, 0.0178, 20),
                       indexing="ij")
    y = tracker.field.grid[1]
    values = tracker.field(np.stack(np.broadcast_arrays(x[..., None], y, z[..., None]), axis=-1))
    truth = np.eye(4)
    truth[:3, :3] = Rotation.from_euler("xyz", [1, -2, 1.5], degrees=True).as_matrix()
    truth[:3, 3] = [0.001, -0.0006, 0.0008]
    episode = {"frame_index": [0], "capture_timestamp": [[100., 100.001]],
               "reference_timestamp": [100.0005], "gripper_position": [0.5]}
    for side, sign in (("left", 1), ("right", -1)):
        iy = np.argmax((values if sign == 1 else values[..., ::-1]) <= 0, axis=-1)
        if sign == -1:
            iy = len(y) - 1 - iy
        xx, zz = np.indices(iy.shape)
        a, b = values[xx, zz, iy], values[xx, zz, iy-sign]
        yy = y[iy] + (y[iy-sign] - y[iy]) * a / (a-b)
        surface = np.stack((x, yy, z), axis=-1)
        current = surface @ truth[:3, :3].T + truth[:3, 3]
        rest = current.copy()
        rest[..., 1] += sign * 0.001
        t = np.array(cfg[side]["T_GS"])
        for key, cloud in ((side, current), (side + "_rest", rest)):
            episode[key] = [((cloud - t[:3, 3]) @ t[:3, :3] / mesh_unit_m).astype(np.float32)]
        episode[side + "_serial"] = [cfg[side]["serial"]]
    file = directory / "episode_000000.npz"
    np.savez(file, **episode)
    return tracker, file, truth


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        tracker, file, truth = fixture(Path(tmp))
        frames, _ = next(episode_pairs(file))
        row = tracker.update(frames)
        assert row["status"] == "ok", row
        estimated = np.asarray(row["T_GO"])
        translation_error = 1000 * np.linalg.norm(estimated[:3, 3] - truth[:3, 3])
        rotation_error = np.degrees(Rotation.from_matrix(estimated[:3, :3] @ truth[:3, :3].T).magnitude())
        assert translation_error < 0.1 and rotation_error < 0.5
        print(f"Simulated error: {translation_error:.4f} mm, {rotation_error:.4f} degrees")
        print("Delta:", row["delta"], "rank:", row["rank"])
        empty = [dict(f, mesh=f["rest"]) for f in frames]
        assert tracker.update(empty)["status"] == "insufficient_contact"
        frames[1]["capture_timestamp"] += 0.1
        assert tracker.update(frames)["status"] == "pair_skew"
