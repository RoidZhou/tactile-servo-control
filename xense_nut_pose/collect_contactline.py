"""Record Mesh3D alongside the contactline collector's synchronized LeRobot frames."""
from real_ur5rg2 import collect_lerobot_xenstactile_contactline

from .collect import run_collector


if __name__ == "__main__":
    run_collector(collect_lerobot_xenstactile_contactline)
