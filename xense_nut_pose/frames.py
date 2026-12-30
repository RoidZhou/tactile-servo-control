"""Mesh wire format shared by the recorder and estimator."""
import numpy as np


SIDES = ("left", "right")


def meshes(frame):
    arrays = []
    for key in ("mesh", "rest"):
        if key not in frame or frame[key] is None:
            raise ValueError(f"Missing {key}; launch the mesh-enabled xense_nut_pose.nodes")
        xyz = np.asarray(frame[key], dtype=np.float32)
        if xyz.shape != (35, 20, 3) or not np.any(np.isfinite(xyz).all(axis=-1)):
            raise ValueError(f"Invalid {key}: expected 35 x 20 x 3 XYZ with usable nodes")
        arrays.append(xyz)
    if not frame.get("serial"):
        raise ValueError("Expected an Xense serial; use serial selection for both sensors")
    return tuple(arrays)


def contact_nodes(frame, scale, threshold_m):
    """Select nodes using normal displacement from the unloaded mesh."""
    mesh, rest = (xyz.astype(float) * scale for xyz in meshes(frame))
    normal = np.cross(np.gradient(rest, axis=0), np.gradient(rest, axis=1))
    norm = np.linalg.norm(normal, axis=2)
    normal /= np.maximum(norm[..., None], 1e-20)
    indentation = np.sum((mesh - rest) * normal, axis=2)
    mask = ((norm > 1e-16) & np.isfinite(indentation) &
            (np.abs(indentation) > threshold_m))
    return mesh, rest, mask
