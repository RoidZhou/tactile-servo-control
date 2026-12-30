"""Create a dual-Xense configuration in the shared fingertip-centre frame F."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from .estimator import load_sdf, rigid
from .frames import contact_nodes, SIDES
from .track import HERE, episode_pairs


def initial_transforms():
    # Confirmed setup: R_WG = Ry(pi), centre 100 mm below TCP in base,
    # object axes aligned with base, object origin 9 mm below its centre.
    T_GF = np.eye(4)
    T_GF[2, 3] = 0.100
    T_FO = np.diag([-1.0, 1.0, -1.0, 1.0])
    T_FO[2, 3] = 0.009
    return T_GF, T_FO


def axis_vector(label):
    value = np.zeros(3)
    value["xyz".index(label[1])] = 1 if label[0] == "+" else -1
    return value


def fit_grid_orientation(rest, mask, row_axis, col_axis):
    """Use operator-supplied grid directions to resolve the plane's in-plane rotation."""
    row = np.nanmedian(np.gradient(rest, axis=0)[mask], axis=0)
    col = np.nanmedian(np.gradient(rest, axis=1)[mask], axis=0)
    row_length = np.linalg.norm(row)
    if not np.isfinite(row_length) or row_length < 1e-10:
        raise ValueError("Cannot determine mesh row direction")
    row /= row_length
    col -= row * (row @ col)
    col_length = np.linalg.norm(col)
    if not np.isfinite(col_length) or col_length < 1e-10:
        raise ValueError("Cannot determine independent mesh column direction")
    col /= col_length
    source = np.column_stack((row, col, np.cross(row, col)))
    target_row, target_col = axis_vector(row_axis), axis_vector(col_axis)
    if abs(target_row @ target_col) > 0.01:
        raise ValueError("Row and column must point along different F axes")
    target = np.column_stack((target_row, target_col, np.cross(target_row, target_col)))
    return target @ source.T


def face_anchor(field, sign, T_FO):
    """Outer SDF zero crossing at a side face centre; object Z=9 mm."""
    axis = field.grid[1]
    y = axis[axis >= 0] if sign > 0 else axis[axis <= 0][::-1]
    points = np.column_stack((np.zeros(len(y)), y, np.full(len(y), 0.009)))
    values = field(points)
    crossing = np.flatnonzero((values[:-1] <= 0) & (values[1:] > 0))
    if not len(crossing):
        raise ValueError("Cannot locate an outer side face in this SDF")
    i = crossing[-1]

    def distance(value):
        return float(field([[0.0, value, 0.009]])[0])

    y_zero = brentq(distance, min(y[i:i+2]), max(y[i:i+2]))
    point_o = np.array([0.0, y_zero, 0.009])
    return T_FO[:3, :3] @ point_o + T_FO[:3, 3]


def bootstrap(frames, scale, directions, left_sign, sdf_path, threshold_mm, anchors=None):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Verify the SDK mesh scale and supply a positive --mesh-unit-m")
    if not np.isfinite(threshold_mm) or threshold_mm <= 0:
        raise ValueError("Use a positive contact threshold")
    stamps = np.array([frame["capture_timestamp"] for frame in frames], dtype=float)
    if not np.isfinite(stamps).all() or min(stamps) <= 0 or np.ptp(stamps) > 0.020:
        raise ValueError("Reference captures must be a valid pair within 20 ms")
    config = json.loads((HERE / "config.example.json").read_text())
    T_GF, T_FO = initial_transforms()
    config.update(reference_frame="fingertip_center", T_GF=T_GF.tolist(),
                  T_GO_initial=T_FO.tolist(), contact_threshold_mm=threshold_mm)
    if anchors is not None and (not isinstance(anchors, dict) or set(anchors) != set(SIDES)):
        raise ValueError("Anchors must provide left and right entries")
    field, _ = load_sdf(sdf_path)
    report = {}
    for side, frame, sign in zip(SIDES, frames, (left_sign, -left_sign)):
        mesh, rest, mask = contact_nodes(frame, scale, threshold_mm / 1000)
        selected = mesh[mask]
        if len(selected) < config["min_points_per_side"]:
            raise ValueError(f"{side}: too few contact nodes; capture a stable grasp first")
        rotation = fit_grid_orientation(rest, mask, *directions[side])
        if anchors is None:
            anchor = face_anchor(field, sign, T_FO)
            source_point = selected.mean(axis=0)
            anchor_info = {"assumed_contact_centroid_F_m": anchor.tolist()}
        else:
            entry = anchors[side]
            if not isinstance(entry, dict):
                raise ValueError(f"{side}: anchor entry must contain node and point_O_mm")
            node = np.asarray(entry.get("node"), dtype=float)
            point_o = np.asarray(entry.get("point_O_mm"), dtype=float)
            if (node.shape != (2,) or not np.isfinite(node).all() or
                    not np.equal(node, np.floor(node)).all() or
                    np.any(node < 0) or np.any(node >= np.array(mask.shape))):
                raise ValueError(f"{side}: supply an integer mesh node [row, col] within 35 x 20")
            if point_o.shape != (3,) or not np.isfinite(point_o).all():
                raise ValueError(f"{side}: supply the corresponding nut-model XYZ in point_O_mm")
            index = tuple(node.astype(int))
            if not mask[index]:
                raise ValueError(f"{side}: anchor node is not in the detected contact region")
            point_o = point_o / 1000
            if sign * point_o[1] <= 0:
                raise ValueError(f"{side}: anchor is on the wrong nut Y side; check --left-face")
            if abs(float(field(point_o[None])[0])) * 1000 > config["max_rms_mm"]:
                raise ValueError(f"{side}: point_O_mm is too far from the nut surface")
            anchor = T_FO[:3, :3] @ point_o + T_FO[:3, 3]
            source_point = mesh[index]
            anchor_info = {"anchor_node": node.astype(int).tolist(),
                           "anchor_point_O_mm": (point_o * 1000).tolist(),
                           "anchor_point_S_m": source_point.tolist(),
                           "anchor_point_F_m": anchor.tolist()}
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = anchor - rotation @ source_point
        points_f = selected @ rotation.T + transform[:3, 3]
        local = (points_f - T_FO[:3, 3]) @ T_FO[:3, :3]
        try:
            errors = field(local)
        except ValueError as exc:
            raise ValueError(f"{side}: mapped contact patch is outside the SDF; "
                             "check directions, scale and the anchor correspondence") from exc
        rms_mm = float(np.sqrt(np.mean(errors**2)) * 1000)
        if rms_mm > config["max_rms_mm"]:
            raise ValueError(f"{side}: initial RMS {rms_mm:.3f} mm exceeds limit; check axes/anchors")
        config[side].update(serial=frame["serial"], mesh_unit_m=scale, T_GS=transform.tolist())
        report[side] = {"row_axis_F": directions[side][0], "col_axis_F": directions[side][1],
                        "face_sign_y_F": sign, "contact_nodes": len(selected),
                        "initial_rms_mm": rms_mm, **anchor_info}
    config["initialization"] = {
        "method": "known_contact_landmarks" if anchors is not None else "centered_contact_bootstrap",
        "assumptions": [
            "first grasp at the confirmed calibrated TCP pose",
            "nut axes aligned with base and centre 100 mm below TCP",
            ("selected contact nodes match the supplied nut-model landmarks"
             if anchors is not None else
             "opposite Y faces grasped, each contact centroid at its face centre"),
            "supplied grid directions and SDK metric scale are correct",
            "mounts and grasp width remain fixed",
        ],
        "capture_timestamp": stamps.tolist(), "sides": report,
    }
    return config


def read_reference(args):
    if args.episode:
        pairs = episode_pairs(args.episode, args.frame_index)
        try:
            frames, meta = next(pairs)
        finally:
            pairs.close()
        return frames, {"file": str(args.episode.resolve()), "frame_index": meta["frame_index"]}
    with np.load(args.snapshot, allow_pickle=False) as data:
        if "capture_timestamp" not in data:
            raise ValueError("Re-capture with track inspect so the snapshot includes capture timestamps")
        frames = [{"mesh": data[side], "rest": data[side + "_rest"],
                   "serial": str(data[side + "_serial"]),
                   "capture_timestamp": float(data["capture_timestamp"][i])}
                  for i, side in enumerate(SIDES)]
    return frames, {"file": str(args.snapshot.resolve())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    rough = modes.add_parser("bootstrap", help="Mounting from grid directions and landmarks or a centred grasp")
    source = rough.add_mutually_exclusive_group(required=True)
    source.add_argument("--snapshot", type=Path)
    source.add_argument("--episode", type=Path)
    rough.add_argument("--frame-index", type=int, default=0)
    rough.add_argument("--mesh-unit-m", type=float, required=True,
                       help="Metres per SDK mesh unit; use 0.01 for the centimetre Mesh3D")
    rough.add_argument("--left-face", choices=["positive-y", "negative-y"], required=True)
    for side in SIDES:
        for grid_axis in ("row", "col"):
            rough.add_argument(f"--{side}-{grid_axis}-axis", required=True,
                               choices=["+x", "-x", "+z", "-z"])
    rough.add_argument("--contact-threshold-mm", type=float, default=0.1)
    rough.add_argument("--anchors", type=Path, help="JSON with left/right node and matching point_O_mm")
    rough.add_argument("--sdf", type=Path, default=HERE / "nut_sdf.npz")
    measured = modes.add_parser("from-tcp", help="Transform an existing measured TCP configuration into F")
    measured.add_argument("tcp_config", type=Path)
    for sub in (rough, measured):
        sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "bootstrap":
        if args.snapshot and args.frame_index != 0:
            parser.error("--frame-index is used with --episode")
        frames, reference = read_reference(args)
        directions = {s: (getattr(args, s + "_row_axis"), getattr(args, s + "_col_axis"))
                      for s in SIDES}
        config = bootstrap(frames, args.mesh_unit_m, directions,
                           1 if args.left_face == "positive-y" else -1,
                           args.sdf, args.contact_threshold_mm,
                           anchors=json.loads(args.anchors.read_text()) if args.anchors else None)
        config["initialization"]["reference"] = reference
        if args.anchors:
            config["initialization"]["anchor_file"] = str(args.anchors.resolve())
        print("Initialization:", config["initialization"]["method"], config["initialization"]["sides"])
    else:
        config = json.loads(args.tcp_config.read_text())
        if config.get("reference_frame", "tcp") != "tcp":
            parser.error("from-tcp requires a configuration expressed in TCP")
        T_GF, _ = initial_transforms()
        T_FG = np.linalg.inv(T_GF)
        config["T_GO_initial"] = (T_FG @ rigid(config["T_GO_initial"], "T_GO_initial")).tolist()
        for side in SIDES:
            config[side]["T_GS"] = (T_FG @ rigid(config[side]["T_GS"], side + ".T_GS")).tolist()
        config.update(reference_frame="fingertip_center", T_GF=T_GF.tolist(),
                      initialization={"method": "converted_tcp_calibration",
                                      "source": str(args.tcp_config.resolve())})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2)
    print("Saved", args.output)
    print("Initial T_FO (m):", config["T_GO_initial"])


if __name__ == "__main__":
    main()
