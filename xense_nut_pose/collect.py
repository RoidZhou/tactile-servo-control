"""Use the stock collector, recording the exact meshes selected by its synchronizer."""
import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from real_ur5rg2.tactile_time_sync import JointTactileSynchronizer, save_episode_with_tactile_timing
from .frames import meshes, SIDES


class MeshSynchronizer(JointTactileSynchronizer):
    collection_metadata = {}

    def reset(self):
        super().reset()
        self.mesh_rows = []

    def select(self, left, right):
        observation, frames = super().select(left, right)
        for frame in frames:
            try:
                meshes(frame)
            except ValueError as exc:
                raise RuntimeError(str(exc)) from exc
        return observation, frames

    def commit(self, observation, frames, frame_index):
        super().commit(observation, frames, frame_index)
        row = {"frame_index": int(frame_index), "reference_timestamp": self.last_reference,
               "capture_timestamp": self.cursors.copy(),
               "tcp_pose": np.asarray(observation["tcp_pose"]).copy(),
               "gripper_position": float(np.asarray(observation["gripper_position"]).item())}
        row.update(self.collection_metadata)
        for side, frame in zip(SIDES, frames):
            row[side], row[side + "_rest"] = meshes(frame)
            row[side + "_serial"] = frame["serial"]
        self.mesh_rows.append(row)


def save_episode(dataset, synchronizer):
    if synchronizer is None or not synchronizer.mesh_rows:
        raise RuntimeError("Mesh recording needs tactile time sync and matched frames")
    rows = synchronizer.mesh_rows
    if len(rows) != dataset.episode_buffer["size"] or any(
        row["frame_index"] != i for i, row in enumerate(rows)
    ):
        raise RuntimeError("Episode and mesh frame indices disagree")
    dest = Path(dataset.root) / "meta" / "xense_mesh"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"episode_{dataset.meta.total_episodes:06d}.npz"
    if path.exists():
        raise FileExistsError(path)
    # Stage before committing the Parquet episode. A failed save leaves a recovery file.
    with tempfile.NamedTemporaryFile(dir=dest, prefix=path.stem + ".", suffix=".pending",
                                     delete=False) as stream:
        tmp = Path(stream.name)
        np.savez(stream, **{key: np.asarray([r[key] for r in rows]) for key in rows[0]})
    save_episode_with_tactile_timing(dataset, synchronizer)
    tmp.replace(path)
    rows.clear()
    print(f"Saved synchronized mesh record: {path}")


def rotate_about_fingertip_z(tcp_pose, T_GF, angle_deg):
    """Apply a local F-Z tilt while preserving the sampled fingertip centre."""
    T_WG = np.eye(4)
    T_WG[:3, :3] = Rotation.from_rotvec(tcp_pose[3:]).as_matrix()
    T_WG[:3, 3] = tcp_pose[:3]
    T_WF = T_WG @ T_GF
    T_WF[:3, :3] = T_WF[:3, :3] @ Rotation.from_euler("z", angle_deg, degrees=True).as_matrix()
    result = T_WF @ np.linalg.inv(T_GF)
    return np.r_[result[:3, 3], Rotation.from_matrix(result[:3, :3]).as_rotvec()]


def run_collector(collector):
    original_parse_args = collector.parse_args

    def parse_args():
        extension = argparse.ArgumentParser(add_help=False)
        extension.add_argument("--mesh-calibration-z-range-deg", type=float, default=0.0,
                               help="Add a uniform +/- F-Z tilt to each L random pose; default 0")
        options, remaining = extension.parse_known_args()
        if not np.isfinite(options.mesh_calibration_z_range_deg) or options.mesh_calibration_z_range_deg < 0:
            extension.error("--mesh-calibration-z-range-deg must be finite and nonnegative")
        if "-h" in remaining or "--help" in remaining:
            print("Additional Mesh3D collection option:")
            extension.print_help()
        saved_argv = sys.argv
        try:
            sys.argv = [saved_argv[0], *remaining]
            args = original_parse_args()
        finally:
            sys.argv = saved_argv
        if not args.collect_tactile or not args.tactile_time_sync:
            raise SystemExit("Mesh recording requires --collect-tactile and --tactile-time-sync")
        z_range = options.mesh_calibration_z_range_deg
        if z_range > 0:
            original_sample = collector.sample_random_reset_tcp

            def sample_with_z_tilt():
                return rotate_about_fingertip_z(
                    original_sample(), collector.T_TCP_FINGERTIP,
                    np.random.uniform(-z_range, z_range),
                )

            collector.sample_random_reset_tcp = sample_with_z_tilt
            print(f"L random poses include an additional F-Z tilt of +/-{z_range:g} degrees.")
        MeshSynchronizer.collection_metadata = {
            "collector_source": collector.__name__,
            "extra_z_range_deg": float(z_range),
        }
        return args

    collector.parse_args = parse_args
    collector.JointTactileSynchronizer = MeshSynchronizer
    collector.save_episode_with_tactile_timing = save_episode
    collector.main()


if __name__ == "__main__":
    from real_ur5rg2 import collect_lerobot_xenstactile_servo_control
    run_collector(collect_lerobot_xenstactile_servo_control)
