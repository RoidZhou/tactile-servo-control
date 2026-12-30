"""Rigid landmark fit: CSV columns sx,sy,sz,gx,gy,gz, with target XYZ in metres."""
import argparse
import json

import numpy as np


def fit(pairs, scale):
    if pairs.ndim != 2 or pairs.shape[1] != 6 or len(pairs) < 3 or not np.isfinite(pairs).all():
        raise ValueError("Expected at least 3 finite rows of source XYZ and gripper XYZ")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Scale must be positive")
    a, b = pairs[:, :3] * scale, pairs[:, 3:]
    a0, b0 = a - a.mean(axis=0), b - b.mean(axis=0)
    cov = a0.T @ b0
    u, s, vt = np.linalg.svd(cov)
    if s[1] < 1e-8 * s[0] or s[0] == 0:
        raise ValueError("Use noncollinear corresponding landmarks")
    rot = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
    t = np.eye(4)
    t[:3, :3] = rot
    t[:3, 3] = b.mean(axis=0) - rot @ a.mean(axis=0)
    residuals = np.linalg.norm(a @ rot.T + t[:3, 3] - b, axis=1)
    return t, residuals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--unit-m", type=float, required=True,
                        help="Metres per source XYZ unit; use 0.01 for centimetre Mesh3D")
    args = parser.parse_args()
    transform, errors = fit(np.loadtxt(args.csv, delimiter=",", ndmin=2), args.unit_m)
    print("Transform =", json.dumps(transform.tolist()))
    print("RMS (mm) =", np.sqrt(np.mean(errors**2)) * 1000)
