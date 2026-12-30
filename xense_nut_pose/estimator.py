"""Local SE(3) tracking in the gripper frame. Geometry uses metres."""
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .frames import contact_nodes, SIDES


def rigid(value, name):
    t = np.asarray(value, dtype=float)
    if (t.shape != (4, 4) or not np.isfinite(t).all() or
            not np.allclose(t[3], [0, 0, 0, 1]) or
            not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5) or
            not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-5)):
        raise ValueError(f"Provide a calibrated rigid 4 x 4 matrix for {name} (translation in m)")
    return t


def load_sdf(sdf_path, *, padding_mm=0.0):
    with np.load(sdf_path, allow_pickle=False) as data:
        sdf, tf = data["sdf"], data["tf"]
    if tf.shape != (4, 4):
        raise ValueError("Expected a 4 x 4 SDF grid transform")
    pitch = np.diag(tf)[:3]
    if (sdf.ndim != 3 or min(sdf.shape) < 2 or not np.isfinite(sdf).all() or
            not np.isfinite(tf).all() or
            not np.allclose(tf[:3, :3], np.diag(pitch)) or min(pitch) <= 0):
        raise ValueError("Expected an XYZ metric SDF on an axis-aligned grid")
    axes = [tf[i, 3] + pitch[i] * np.arange(n) for i, n in enumerate(sdf.shape)]
    if not np.isfinite(padding_mm) or padding_mm < 0:
        raise ValueError("SDF padding must be finite and nonnegative")
    if padding_mm:
        cells = np.ceil(padding_mm / 1000 / pitch).astype(int)
        occupied = np.pad(sdf < 0, [(int(n), int(n)) for n in cells])
        if not occupied.any():
            raise ValueError("SDF padding requires a voxel field with an interior negative region")
        extended = (distance_transform_edt(~occupied, sampling=pitch)
                    - distance_transform_edt(occupied, sampling=pitch))
        original = tuple(slice(int(n), int(n)+sdf.shape[i]) for i, n in enumerate(cells))
        extended[original] = sdf
        sdf = extended
        axes = [tf[i, 3] - cells[i]*pitch[i] + pitch[i]*np.arange(n)
                for i, n in enumerate(sdf.shape)]
    return RegularGridInterpolator(axes, sdf), pitch


def euler_xyz(rotation):
    """Return fixed-axis XYZ angles in degrees and expose Euler gimbal lock."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        angles = rotation.as_euler("xyz", degrees=True)
    locked = any("Gimbal lock" in str(w.message) for w in caught)
    return angles.tolist(), locked


def pose_change(current, reference):
    rotation = (Rotation.identity() if np.array_equal(current, reference)
                else Rotation.from_matrix(current[:3, :3] @ reference[:3, :3].T))
    angles, locked = euler_xyz(rotation)
    return {"translation_mm": ((current[:3, 3] - reference[:3, 3]) * 1000).tolist(),
            "rotvec_deg": rotation.as_rotvec(degrees=True).tolist(),
            "euler_xyz_deg": angles, "euler_gimbal_lock": locked}


class Tracker:
    def __init__(self, config_path, sdf_path):
        cfg = json.loads(Path(config_path).read_text())
        self.initial = rigid(cfg["T_GO_initial"], "T_GO_initial")
        self.previous = self.initial.copy()
        # The configuration seeds the solver; comparison zero is captured only after acceptance.
        self.session_initial = None
        self.session_reference = None
        self.reference_frame = cfg.get("reference_frame", "tcp")
        self.initialization = cfg.get("initialization", {"method": "supplied_calibration"})
        self.T_GF = (rigid(cfg["T_GF"], "T_GF") if self.reference_frame == "fingertip_center"
                     else None)
        self.sensors = {}
        for side in SIDES:
            sensor = cfg[side]
            scale = float(sensor["mesh_unit_m"] or 0)
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"Set verified mesh_unit_m for {side}")
            self.sensors[side] = (sensor["serial"], scale, rigid(sensor["T_GS"], side + ".T_GS"))
        if self.sensors["left"][0] == self.sensors["right"][0]:
            raise ValueError("Expected distinct sensor serials")
        self.threshold = float(cfg["contact_threshold_mm"]) / 1000
        self.max_rms_mm = float(cfg["max_rms_mm"])
        self.rank_ratio = float(cfg["rank_ratio"])
        self.max_skew_ms = float(cfg["max_pair_skew_ms"])
        self.min_points = int(cfg["min_points_per_side"])
        settings = [self.threshold, self.max_rms_mm, self.rank_ratio, self.max_skew_ms]
        if not np.all(np.isfinite(settings)) or min(settings) <= 0 or self.rank_ratio >= 1 or self.min_points < 1:
            raise ValueError("Invalid tracker settings")
        self.field, self.pitch = load_sdf(sdf_path, padding_mm=float(cfg.get("sdf_padding_mm", 0)))
        self.low = np.array([a[0] for a in self.field.grid])
        self.high = np.array([a[-1] for a in self.field.grid])

    def points(self, frame, side):
        serial, scale, transform = self.sensors[side]
        if frame["serial"] != serial:
            raise ValueError(f"Expected {serial} on {side}, received {frame['serial']}")
        mesh, _, mask = contact_nodes(frame, scale, self.threshold)
        selected = mesh[mask]
        return selected @ transform[:3, :3].T + transform[:3, 3]

    def update(self, frames):
        captures = np.array([f["capture_timestamp"] for f in frames], dtype=float)
        if captures.shape != (2,) or not np.isfinite(captures).all() or min(captures) <= 0:
            raise ValueError("Invalid capture timestamps")
        log = {"capture_timestamp": captures.tolist(), "T_GO": None,
               "reference_frame": self.reference_frame, "initialization": self.initialization,
               "from_initial_reference": "first_accepted_pose", "baseline": self.session_reference,
               "pair_skew_ms": float(abs(captures[1] - captures[0]) * 1000)}
        if self.T_GF is not None:
            log["T_FO"] = None
        if log["pair_skew_ms"] > self.max_skew_ms:
            return dict(log, status="pair_skew")
        clouds = [self.points(frame, side) for frame, side in zip(frames, SIDES)]
        counts = [len(cloud) for cloud in clouds]
        log["points_left_right"] = counts
        if min(counts) < self.min_points:
            return dict(log, status="insufficient_contact")
        points = np.vstack(clouds)
        weights = np.repeat(np.sqrt(len(points) / (2 * np.array(counts))), counts)
        prev = self.previous
        arm = 15.0  # mm, converts a rotation increment to comparable surface displacement

        def pose(step):
            t = prev.copy()
            t[:3, :3] = Rotation.from_rotvec(step[3:] / arm).as_matrix() @ prev[:3, :3]
            t[:3, 3] += step[:3] / 1000
            return t

        def object_points(t):
            return (points - t[:3, 3]) @ t[:3, :3]

        def in_grid(local):
            return np.all((local >= self.low) & (local <= self.high))

        if not in_grid(object_points(prev)):
            return dict(log, status="initial_outside_grid")

        def residual(step):
            local = object_points(pose(step))
            clipped = np.clip(local, self.low, self.high)
            values = self.field(clipped) + np.linalg.norm(local - clipped, axis=1)
            # Small motion prior selects a local solution in poorly observed directions.
            return np.r_[values * 1000 * weights, 0.03 * step]

        result = least_squares(residual, np.zeros(6), loss="huber", f_scale=0.5,
                               jac="3-point", max_nfev=60)
        estimate = pose(result.x)
        if not result.success or not in_grid(object_points(estimate)):
            return dict(log, status="fit_failed")
        rms = np.sqrt(np.mean(self.field(object_points(estimate)) ** 2)) * 1000
        # Only measurement rows contribute to the observability check.
        singular = np.linalg.svd(result.jac[:len(points)], compute_uv=False)
        relative = singular / max(singular[0], 1e-12)
        rank = int(np.sum(relative > self.rank_ratio))
        log.update(rms_mm=float(rms), relative_singular_values=relative.tolist(), rank=rank)
        if rms > self.max_rms_mm or rank == 0:
            return dict(log, status="poor_fit")
        status = "ok" if rank == 6 else "partial"
        first_accepted = self.session_initial is None
        if first_accepted:
            self.session_initial = estimate.copy()
            self.session_reference = {
                "method": "first_accepted_pose", "reference_frame": self.reference_frame,
                "capture_timestamp": captures.tolist(), "T_GO": estimate.tolist(),
                "status": status, "rank": rank, "rms_mm": float(rms),
            }
            if self.T_GF is not None:
                self.session_reference["T_FO"] = estimate.tolist()
        delta_reference = estimate if first_accepted else prev
        angles, locked = euler_xyz(Rotation.from_matrix(estimate[:3, :3]))
        log.update(status=status, T_GO=estimate.tolist(), baseline=self.session_reference,
                   translation_mm=(estimate[:3, 3]*1000).tolist(),
                   euler_xyz_deg=angles, euler_gimbal_lock=locked,
                   euler_convention="extrinsic_xyz",
                   delta=pose_change(estimate, delta_reference),
                   from_initial=pose_change(estimate, self.session_initial),
                   from_config_initial=pose_change(estimate, self.initial))
        if self.T_GF is not None:
            # Generic T_GO uses the configured reference; explicit names remove ambiguity.
            log.update(T_FO=estimate.tolist(), T_tcp_O=(self.T_GF @ estimate).tolist())
            log["sensor_poses"] = {}
            for side, (serial, _, T_FS) in self.sensors.items():
                T_SF = np.linalg.inv(T_FS)
                local = T_SF @ estimate
                log["sensor_poses"][side] = {
                    "serial": serial, "T_SO": local.tolist(),
                    "delta": pose_change(local, local if first_accepted else T_SF @ prev),
                    "from_initial": pose_change(local, T_SF @ self.session_initial),
                    "from_config_initial": pose_change(local, T_SF @ self.initial),
                }
        self.previous = estimate
        return log
