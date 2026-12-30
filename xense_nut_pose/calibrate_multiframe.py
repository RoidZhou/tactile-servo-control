"""Estimate fixed sensor-to-fingertip extrinsics from a stationary nut and timed TCP poses."""
import argparse
import ast
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .estimator import load_sdf, rigid
from .fingertip import face_anchor, initial_transforms
from .frames import contact_nodes, SIDES
from .track import HERE


def fixed_nut_pose():
    pose = np.eye(4)
    pose[:3, 3] = [0.0365, -0.5474, 0.028]
    return pose


def reference_tcp_pose():
    """Read the collector's literal reference pose without importing hardware code."""
    source = HERE.parent / "real_ur5rg2/collect_lerobot_xenstactile_servo_control.py"
    expression = None
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "ABS_TCP_BD" for target in node.targets
        ):
            expression = ast.unparse(node.value)
    if expression is None:
        raise ValueError("Collector has no ABS_TCP_BD; supply --reference-tcp-pose")
    try:
        pose = np.asarray(ast.literal_eval(expression.replace("np.pi", repr(float(np.pi)))),
                          dtype=float)
    except (ValueError, TypeError, SyntaxError) as exc:
        raise ValueError("ABS_TCP_BD must be a literal six-value pose; use --reference-tcp-pose") from exc
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise ValueError("Invalid ABS_TCP_BD reference pose")
    return pose


def read_records(paths, T_WO, max_skew_ms, gripper_range):
    T_GF, _ = initial_transforms()
    records, grips = [], []
    skipped = 0
    seen = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            required = ["frame_index", "tcp_pose", "capture_timestamp", "reference_timestamp",
                        "gripper_position", "left", "right", "left_rest", "right_rest",
                        "left_serial", "right_serial"]
            if any(key not in data for key in required):
                raise ValueError(f"{path}: needs mesh sidecar with timed tcp_pose; use xense_nut_pose.collect")
            count = len(data["frame_index"])
            if any(len(data[key]) != count for key in required):
                raise ValueError(f"{path}: inconsistent episode lengths")
            for i in range(count):
                tcp = np.asarray(data["tcp_pose"][i], dtype=float)
                captures = np.asarray(data["capture_timestamp"][i], dtype=float)
                reference = float(data["reference_timestamp"][i])
                if (tcp.shape != (6,) or captures.shape != (2,) or
                        not np.isfinite(np.r_[tcp, captures, reference]).all() or
                        min(captures) <= 0 or reference <= 0 or
                        max(abs(captures-reference))*1000 > max_skew_ms or
                        np.ptp(captures)*1000 > max_skew_ms):
                    skipped += 1
                    continue
                key = tuple(captures)
                if key in seen:
                    continue
                seen.add(key)
                T_WG = np.eye(4)
                T_WG[:3, :3] = Rotation.from_rotvec(tcp[3:]).as_matrix()
                T_WG[:3, 3] = tcp[:3]
                record = {"T_OF": np.linalg.solve(T_WO, T_WG @ T_GF)}
                for side in SIDES:
                    record[side] = {"mesh": data[side][i], "rest": data[side + "_rest"][i],
                                    "serial": str(data[side + "_serial"][i])}
                grip = float(data["gripper_position"][i])
                if not np.isfinite(grip):
                    raise ValueError(f"{path}: non-finite gripper command")
                grips.append(grip)
                records.append(record)
    if not records:
        raise ValueError("No synchronized mesh/TCP frames within the selected time window")
    if np.ptp(grips) > gripper_range:
        raise ValueError("Gripper command changed during calibration; select one fixed-width recording")
    return records, skipped


def calibration_rows(records, side, scale, sign, field, threshold_mm, max_plane_rms_mm):
    point_o = face_anchor(field, sign, np.eye(4))
    rows, serials = [], set()
    for record in records:
        frame = record[side]
        serials.add(frame["serial"])
        mesh, _, mask = contact_nodes(frame, scale, threshold_mm/1000)
        points = mesh[mask]
        if len(points) < 6:
            continue
        center = points.mean(axis=0)
        _, singular, vectors = np.linalg.svd(points-center, full_matrices=False)
        if singular[1] < 1e-7:
            continue
        normal = vectors[-1]
        plane_rms = np.sqrt(np.mean(((points-center) @ normal)**2))*1000
        if plane_rms > max_plane_rms_mm:
            continue
        if rows and normal @ rows[0]["normal_S"] < 0:
            normal = -normal
        T_FO = np.linalg.inv(record["T_OF"])
        normal_f = T_FO[:3, :3] @ np.array([0.0, float(sign), 0.0])
        anchor_f = T_FO[:3, :3] @ point_o + T_FO[:3, 3]
        rows.append({"points": points, "normal_S": normal, "normal_F": normal_f,
                     "anchor_F": anchor_f, "T_OF": record["T_OF"]})
    if len(serials) != 1:
        raise ValueError(f"{side}: recordings contain different sensor serials")
    if len(rows) < 12:
        raise ValueError(f"{side}: need >=12 synchronized frames with a clear planar contact patch")
    return rows, serials.pop()


def fit_sensor(rows, field, min_ratio, max_rms_mm):
    validation = rows[::5]
    training = [row for i, row in enumerate(rows) if i % 5]
    n_s = np.stack([row["normal_S"] for row in training])
    n_f = np.stack([row["normal_F"] for row in training])
    normal_singular = np.linalg.svd(n_f, compute_uv=False)
    normal_ratio = normal_singular[-1]/normal_singular[0]
    if normal_ratio < min_ratio:
        raise ValueError(f"TCP orientation diversity is insufficient (normal ratio {normal_ratio:.5f}); "
                         "collect tilts about two independent tangential axes")
    candidates = []
    for sign in (1, -1):
        u, _, vt = np.linalg.svd((sign*n_s).T @ n_f)
        rotation = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
        error = np.mean(np.linalg.norm((sign*n_s) @ rotation.T-n_f, axis=1)**2)
        candidates.append((error, rotation))
    _, rotation = min(candidates, key=lambda item: item[0])
    rhs = np.array([row["normal_F"] @ (row["anchor_F"]-rotation @ row["points"].mean(axis=0))
                    for row in training])
    translation = np.linalg.lstsq(n_f, rhs, rcond=None)[0]
    seed = np.eye(4)
    seed[:3, :3], seed[:3, 3] = rotation, translation

    def pack(selected_rows):
        points, rotations, offsets, weights = [], [], [], []
        total = sum(min(len(row["points"]), 150) for row in selected_rows)
        for row in selected_rows:
            # Deterministic sampling limits runtime while preserving the full patch extent.
            indices = np.linspace(0, len(row["points"])-1, min(len(row["points"]), 150), dtype=int)
            cloud = row["points"][indices]
            points.append(cloud)
            rotations.append(np.broadcast_to(row["T_OF"][:3, :3], (len(cloud), 3, 3)))
            offsets.append(np.broadcast_to(row["T_OF"][:3, 3], (len(cloud), 3)))
            weights.append(np.full(len(cloud), np.sqrt(total/(len(selected_rows)*len(cloud)))))
        return np.vstack(points), np.concatenate(rotations), np.vstack(offsets), np.concatenate(weights)

    low = np.array([axis[0] for axis in field.grid])
    high = np.array([axis[-1] for axis in field.grid])

    def pose(step):
        transform = seed.copy()
        transform[:3, :3] = Rotation.from_rotvec(step[3:]/15).as_matrix() @ rotation
        transform[:3, 3] += step[:3]/1000
        return transform

    def distances(transform, packed):
        points, rotations, offsets, _ = packed
        points_f = points @ transform[:3, :3].T + transform[:3, 3]
        local = np.einsum("nij,nj->ni", rotations, points_f) + offsets
        clipped = np.clip(local, low, high)
        error = field(clipped) + np.linalg.norm(local-clipped, axis=1)
        return error*1000, np.linalg.norm(local-clipped, axis=1)*1000

    train = pack(training)
    result = least_squares(lambda step: distances(pose(step), train)[0]*train[3],
                           np.zeros(6), jac="3-point", loss="huber", f_scale=0.5, max_nfev=100)
    transform = pose(result.x)
    train_errors, train_outside_mm = distances(transform, train)
    check_errors, check_outside_mm = distances(transform, pack(validation))
    singular = np.linalg.svd(result.jac, compute_uv=False)
    relative = singular/max(singular[0], 1e-12)
    rank = int(np.sum(relative > min_ratio))
    train_rms = float(np.sqrt(np.mean(train_errors**2)))
    check_rms = float(np.sqrt(np.mean(check_errors**2)))
    if not result.success:
        raise ValueError(f"Optimizer stopped after {result.nfev} evaluations: {result.message}")
    outside_count = int(np.count_nonzero(train_outside_mm > 1e-9) +
                        np.count_nonzero(check_outside_mm > 1e-9))
    if outside_count:
        maximum = max(float(train_outside_mm.max()), float(check_outside_mm.max()))
        raise ValueError(f"Optimizer converged, but {outside_count} sampled points exceed the SDF grid "
                         f"by up to {maximum:.3f} mm; inspect alignment and --sdf-padding-mm")
    if rank < 6:
        raise ValueError(f"Only {rank}/6 extrinsic directions are constrained; collect more diverse tilts")
    if max(train_rms, check_rms) > max_rms_mm:
        raise ValueError(f"Calibration RMS is too large (train {train_rms:.3f}, held-out {check_rms:.3f} mm)")
    report = {"frames": len(rows), "training_frames": len(training), "held_out_frames": len(validation),
              "normal_excitation_ratio": float(normal_ratio), "rank": rank,
              "relative_singular_values": relative.tolist(), "training_rms_mm": train_rms,
              "held_out_rms_mm": check_rms, "optimizer_evaluations": int(result.nfev)}
    # Compare plane-normal agreement with the amount of known normal motion.
    aligned = n_s @ transform[:3, :3].T
    cosines = np.sum(aligned*n_f, axis=1)
    if np.mean(cosines) < 0:
        cosines = -cosines
    report["normal_alignment_rms_deg"] = float(np.sqrt(np.mean(
        np.degrees(np.arccos(np.clip(cosines, -1, 1)))**2)))
    mean_normal = n_f.mean(axis=0)
    mean_normal /= np.linalg.norm(mean_normal)
    report["target_normal_spread_rms_deg"] = float(np.sqrt(np.mean(
        np.degrees(np.arccos(np.clip(n_f @ mean_normal, -1, 1)))**2)))
    return transform, report


def calibrate(records, scale, field, left_sign=1, threshold_mm=0.1,
              plane_rms_mm=0.3, min_ratio=0.01, max_rms_mm=1.0, sdf_padding_mm=0.0):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Set the verified SDK mesh-to-metre scale")
    config = json.loads((HERE / "config.example.json").read_text())
    T_GF, T_FO = initial_transforms()
    config.update(reference_frame="fingertip_center", T_GF=T_GF.tolist(), T_GO_initial=T_FO.tolist(),
                  contact_threshold_mm=threshold_mm, sdf_padding_mm=sdf_padding_mm)
    reports = {}
    for side, sign in zip(SIDES, (left_sign, -left_sign)):
        rows, serial = calibration_rows(records, side, scale, sign, field, threshold_mm, plane_rms_mm)
        try:
            transform, reports[side] = fit_sensor(rows, field, min_ratio, max_rms_mm)
        except ValueError as exc:
            raise ValueError(f"{side} ({serial}): {exc}") from exc
        config[side].update(serial=serial, mesh_unit_m=scale, T_GS=transform.tolist())
    if config["left"]["serial"] == config["right"]["serial"]:
        raise ValueError("Left and right serials must be different")
    config["initialization"] = {"method": "fixed_nut_multiframe_sdf", "calibration": reports,
                                "assumptions": ["nut pose fixed in base", "fixed sensor mounts and jaw width",
                                                "opposite nut Y faces and calibrated mesh metric scale"]}
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="+")
    parser.add_argument("--mesh-unit-m", type=float, required=True,
                        help="Metres per SDK mesh unit; use 0.01 for the centimetre Mesh3D")
    parser.add_argument("--left-face", choices=["positive-y", "negative-y"], required=True)
    parser.add_argument("--sdf", type=Path, default=HERE / "nut_sdf.npz")
    parser.add_argument("--sdf-padding-mm", type=float, default=5.0,
                        help="Extend the voxel field's exterior by this margin; original values are preserved")
    parser.add_argument("--nut-pose", type=Path, help="Optional JSON 4 x 4 T_WO in metres")
    parser.add_argument("--reference-tcp-pose", nargs=6, type=float,
                        help="Tracking-start TCP x y z rx ry rz (m, rad); defaults to collector ABS_TCP_BD")
    parser.add_argument("--contact-threshold-mm", type=float, default=0.1)
    parser.add_argument("--max-plane-rms-mm", type=float, default=0.3)
    parser.add_argument("--min-ratio", type=float, default=0.01)
    parser.add_argument("--max-rms-mm", type=float, default=1.0)
    parser.add_argument("--max-skew-ms", type=float, default=20)
    parser.add_argument("--max-gripper-range", type=float, default=0.01)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = [args.contact_threshold_mm, args.max_plane_rms_mm, args.min_ratio,
              args.max_rms_mm, args.max_skew_ms, args.max_gripper_range]
    if not np.isfinite(values).all() or min(values) <= 0 or args.min_ratio >= 1:
        parser.error("All limits must be positive and finite; min-ratio must be below 1")
    if not np.isfinite(args.sdf_padding_mm) or args.sdf_padding_mm < 0:
        parser.error("--sdf-padding-mm must be finite and nonnegative")
    T_WO = fixed_nut_pose() if args.nut_pose is None else rigid(json.loads(args.nut_pose.read_text()), "T_WO")
    records, skipped = read_records(args.episodes, T_WO, args.max_skew_ms, args.max_gripper_range)
    field, _ = load_sdf(args.sdf, padding_mm=args.sdf_padding_mm)
    config = calibrate(records, args.mesh_unit_m, field,
                       left_sign=1 if args.left_face == "positive-y" else -1,
                       threshold_mm=args.contact_threshold_mm, plane_rms_mm=args.max_plane_rms_mm,
                       min_ratio=args.min_ratio, max_rms_mm=args.max_rms_mm,
                       sdf_padding_mm=args.sdf_padding_mm)
    config["initialization"].update(T_WO=T_WO.tolist(), input_episodes=[str(p.resolve()) for p in args.episodes],
                                    synchronized_frames=len(records), time_rejected_frames=skipped)
    # The robot reference can change independently of the stationary nut.
    tcp_reference = (reference_tcp_pose() if args.reference_tcp_pose is None
                     else np.asarray(args.reference_tcp_pose, dtype=float))
    if not np.isfinite(tcp_reference).all():
        parser.error("--reference-tcp-pose must be finite")
    T_WG_reference = np.eye(4)
    T_WG_reference[:3, :3] = Rotation.from_rotvec(tcp_reference[3:]).as_matrix()
    T_WG_reference[:3, 3] = tcp_reference[:3]
    T_GF, _ = initial_transforms()
    T_WF_reference = T_WG_reference @ T_GF
    config["T_GO_initial"] = np.linalg.solve(T_WF_reference, T_WO).tolist()
    config["initialization"]["T_WF_tracking_reference"] = T_WF_reference.tolist()
    config["initialization"]["tracking_reference_tcp_pose"] = tcp_reference.tolist()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2)
    print(json.dumps(config["initialization"], ensure_ascii=False, indent=2))
    print("Saved fixed-width T_FS calibration:", args.output)
    print("T_FO_initial uses the recorded tracking reference TCP pose; start live at that pose.")


if __name__ == "__main__":
    main()
