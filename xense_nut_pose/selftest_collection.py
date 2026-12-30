"""Exercise collection extensions without creating a robot or opening sensors."""
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from .collect import MeshSynchronizer, rotate_about_fingertip_z, run_collector
from .fingertip import initial_transforms


if __name__ == "__main__":
    T_GF, _ = initial_transforms()
    tcp = np.r_[[0.0365, -0.5474, 0.137],
                Rotation.from_euler("xyz", [10, 170, 20], degrees=True).as_rotvec()]
    initial = np.eye(4)
    initial[:3, :3], initial[:3, 3] = Rotation.from_rotvec(tcp[3:]).as_matrix(), tcp[:3]
    tilted = rotate_about_fingertip_z(tcp, T_GF, 3)
    actual = np.eye(4)
    actual[:3, :3], actual[:3, 3] = Rotation.from_rotvec(tilted[3:]).as_matrix(), tilted[:3]
    np.testing.assert_allclose((actual @ T_GF)[:3, 3], (initial @ T_GF)[:3, 3], atol=1e-12)
    expected_rotation = (initial @ T_GF)[:3, :3] @ Rotation.from_euler("z", 3, degrees=True).as_matrix()
    np.testing.assert_allclose((actual @ T_GF)[:3, :3], expected_rotation, atol=1e-12)

    # Supply a fake collector, preserving the real argument flow and sampler extension.
    for z_range in (0, 3):
        collector = SimpleNamespace(__name__="test_servo_control", T_TCP_FINGERTIP=T_GF,
                                    sample_random_reset_tcp=lambda: tcp.copy())
        def parse():
            assert sys.argv[1:] == ["--collect-tactile"]
            return SimpleNamespace(collect_tactile=True, tactile_time_sync=True)
        collector.parse_args = parse
        def main():
            collector.parse_args()
            result = collector.sample_random_reset_tcp()
            assert MeshSynchronizer.collection_metadata["extra_z_range_deg"] == z_range
            if z_range == 0:
                np.testing.assert_array_equal(result, tcp)
            else:
                assert np.linalg.norm(result-tcp) > 1e-8
        collector.main = main
        with patch.object(sys, "argv", ["collect", "--collect-tactile", "--mesh-calibration-z-range-deg", str(z_range)]):
            run_collector(collector)
    print("Optional Z tilt, fixed fingertip pivot, argument forwarding and provenance: PASS")

    # Verify the two-axis samples provide three independent normal directions.
    rng = np.random.default_rng(42)
    x = rng.uniform(-5, 5, 200)
    z = rng.uniform(-3, 3, 200)
    rotations = Rotation.from_euler("xyz", np.column_stack((x, np.zeros(200), z)), degrees=True)
    normals = rotations.inv().apply(np.broadcast_to([0, 1, 0], (200, 3)))
    s = np.linalg.svd(normals, compute_uv=False)
    assert s[-1]/s[0] > 0.01
    print("Synthetic +/-5 deg X and +/-3 deg Z normal ratio:", s[-1]/s[0])
