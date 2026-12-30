"""Locate a stationary reference point using a rigid moving pointer and UR TCP poses."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def solve(poses):
    poses = np.atleast_2d(poses)
    if poses.shape[1] != 6 or len(poses) < 4 or not np.isfinite(poses).all():
        raise ValueError("Provide at least four finite rows x,y,z,rx,ry,rz (m, rad)")
    rotations = Rotation.from_rotvec(poses[:, 3:]).as_matrix()
    # Centre across poses to eliminate the unknown fixed point in the base frame.
    a = rotations - rotations.mean(axis=0)
    b = poses[:, :3].mean(axis=0) - poses[:, :3]
    offset, _, rank, singular = np.linalg.lstsq(a.reshape(-1, 3), b.ravel(), rcond=None)
    if rank < 3 or singular[-1] / singular[0] < 0.02:
        raise ValueError("Poor orientation diversity; tilt about two independent axes and resample")
    tips = rotations @ offset + poses[:, :3]
    return offset, tips.mean(axis=0), tips, singular


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    capture = modes.add_parser("capture")
    capture.add_argument("csv", type=Path)
    capture.add_argument("--host", default="127.0.0.1")
    capture.add_argument("--robot-port", type=int, default=6001)
    estimate = modes.add_parser("solve")
    estimate.add_argument("csv", type=Path)
    estimate.add_argument("--check", type=Path, help="Independent held-out poses CSV")
    args = parser.parse_args()
    if args.mode == "capture":
        from contextlib import closing
        from gello.zmq_core.robot_node import ZMQClientRobot
        with closing(ZMQClientRobot(args.robot_port, args.host, timeout_ms=3000)) as robot:
            pose = np.asarray(robot.get_tcp_pose(), dtype=float)
        if pose.shape != (6,) or not np.isfinite(pose).all():
            raise ValueError("Invalid measured UR TCP pose")
        with args.csv.open("a") as f:
            np.savetxt(f, pose[None], delimiter=",", fmt="%.12g")
        print("Recorded stationary TCP pose (m, rad):", pose)
        return
    offset, point, tips, singular = solve(np.loadtxt(args.csv, delimiter=",", ndmin=2))
    print("Moving pointer offset in TCP (m):", offset)
    print("Use --tip-base-m", " ".join(f"{v:.8f}" for v in point))
    print("Orientation singular values:", singular)
    print("Fit error per pose (mm):", 1000*np.linalg.norm(tips - point, axis=1))
    if args.check:
        check = np.loadtxt(args.check, delimiter=",", ndmin=2)
        if check.shape[1] != 6 or not np.isfinite(check).all():
            raise ValueError("Invalid held-out pose data")
        tips = Rotation.from_rotvec(check[:, 3:]).apply(offset) + check[:, :3]
        print("Held-out error per pose (mm):", 1000*np.linalg.norm(tips - point, axis=1))


if __name__ == "__main__":
    main()
