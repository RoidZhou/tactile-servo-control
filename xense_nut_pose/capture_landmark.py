"""Capture one stationary, independently located probe contact for extrinsic fitting."""
import argparse
from contextlib import closing
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .frames import meshes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    capture = modes.add_parser("capture")
    capture.add_argument("snapshot", type=Path)
    capture.add_argument("--side", choices=["left", "right"], required=True)
    capture.add_argument("--host", default="127.0.0.1")
    capture.add_argument("--robot-port", type=int, default=6001)
    capture.add_argument("--tactile-port", type=int)
    target = capture.add_mutually_exclusive_group(required=True)
    target.add_argument("--tip-base-m", type=float, nargs=3)
    target.add_argument("--tip-gripper-m", type=float, nargs=3)
    add = modes.add_parser("add")
    add.add_argument("snapshot", type=Path)
    add.add_argument("--node", nargs=2, type=int, required=True, metavar=("ROW", "COL"))
    add.add_argument("--csv", required=True, type=Path)
    args = parser.parse_args()

    if args.mode == "add":
        with np.load(args.snapshot, allow_pickle=False) as snap:
            i, j = args.node
            mesh = snap["mesh"]
            if not (0 <= i < mesh.shape[0] and 0 <= j < mesh.shape[1]):
                parser.error("Node outside mesh")
            pair = np.r_[mesh[i, j], snap["tip_gripper_m"]]
            if not np.isfinite(pair).all():
                parser.error("Invalid landmark")
            print("Sensor:", str(snap["serial"]), "pair:", pair)
        with args.csv.open("a") as stream:
            np.savetxt(stream, pair[None], delimiter=",", fmt="%.12g")
        return

    from gello.zmq_core.tactile_node import ZMQClientTactile
    port = args.tactile_port or (5100 if args.side == "left" else 5101)
    with closing(ZMQClientTactile(port, args.host, timeout_ms=3000)) as tactile:
        # Wait for a capture made after the operator has established static contact.
        start = time.time()
        while time.time() - start < 8:
            frame = tactile.read()
            if frame.get("valid") and start <= frame["capture_timestamp"] <= time.time() + 0.005:
                break
            time.sleep(0.02)
        else:
            parser.error("No fresh tactile capture on host clock")
    mesh, rest = meshes(frame)
    if args.tip_base_m is not None:
        from gello.zmq_core.robot_node import ZMQClientRobot
        with closing(ZMQClientRobot(args.robot_port, args.host, timeout_ms=3000)) as robot:
            tcp = np.asarray(robot.get_tcp_pose(), dtype=float)
        tip_g = Rotation.from_rotvec(tcp[3:]).inv().apply(np.asarray(args.tip_base_m) - tcp[:3])
    else:
        tcp = np.empty(0)
        tip_g = np.asarray(args.tip_gripper_m)
    change = np.linalg.norm(mesh - rest, axis=2)
    with args.snapshot.open("xb") as stream:
        np.savez(stream, mesh=mesh, rest=rest, side=args.side, serial=frame["serial"],
                 capture_timestamp=frame["capture_timestamp"], tcp_pose=tcp,
                 tip_gripper_m=tip_g, tip_base_m=[] if args.tip_base_m is None else args.tip_base_m)
    print("Sensor:", frame["serial"], "target in G (m):", tip_g)
    print("Largest displacement (candidate only), row/col:", np.unravel_index(np.nanargmax(change), change.shape))


if __name__ == "__main__":
    main()
