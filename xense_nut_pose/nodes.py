"""Hardware entry point with RG2 Tool I/O and augmented tactile frames."""
from dataclasses import dataclass
import time
from typing import Literal

import numpy as np

import launch_nodes
from gello.tactile.xense import XenseTactileReader, _XENSE_SDK_LOCK, format_xense_tactile_frame


@dataclass
class Args(launch_nodes.Args):
    gripper: Literal["rg2-io", "rg2", "90d"] = "rg2-io"


class MeshReader(XenseTactileReader):
    def read(self):
        ot = self._Sensor.OutputType
        with _XENSE_SDK_LOCK:
            ts, wrench, force, depth, image, capture, mesh, rest = self._sensor.selectSensorInfo(
                *self._outputs, ot.Mesh3D, ot.Mesh3DInit
            )
            # Own the SDK arrays before another device or capture reuses its buffers.
            fields = {k: np.array(v, copy=True) if v is not None else None
                      for k, v in (("force", force), ("force6d", wrench), ("depth", depth),
                                   ("rectify", image), ("mesh", mesh), ("rest", rest))}
            fields.update(timestamp=ts, capture_timestamp=capture, host_timestamp=time.time(),
                          valid=force is not None and wrench is not None)
        frame = format_xense_tactile_frame(fields, self.force_height, self.force_width)
        frame.update(mesh=fields["mesh"], rest=fields["rest"], serial=self.serial_number)
        return frame


def main():
    # Reuse the launcher lifecycle with the mesh reader and the gripper selected above.
    launch_nodes.XenseTactileReader = MeshReader
    launch_nodes.main(launch_nodes.tyro.cli(Args))


if __name__ == "__main__":
    main()
