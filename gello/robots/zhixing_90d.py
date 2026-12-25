"""Control a Zhixing 90D using UR Tool Outputs TO0 and TO1."""

import math
import time


class Zhixing90D:
    PRESETS = {"light": (True, False), "medium": (False, True), "heavy": (True, True)}
    OPEN = (False, False)

    def __init__(self, io, receiver, preset: str, settle_s: float):
        self.io = io
        self.receiver = receiver
        self.closed_outputs = self.PRESETS[preset]
        self.settle_s = settle_s
        self.ready_at = 0.0
        self.error: str | None = None
        self.scalar = float(any(self._read_outputs()))

    @property
    def busy(self) -> bool:
        return time.monotonic() < self.ready_at

    def _read_outputs(self) -> tuple[bool, bool]:
        # RTDE readback lists the tool outputs after the 16 other digital outputs.
        return self.receiver.getDigitalOutState(16), self.receiver.getDigitalOutState(17)

    def move(self, scalar: float) -> None:
        if self.error is not None:
            raise RuntimeError(self.error)
        if not math.isfinite(scalar):
            raise ValueError("90D command must be finite")
        closed = scalar >= 0.5
        # Preserve an already closed preset until the next open/close transition.
        if closed == self.scalar:
            return
        target = self.closed_outputs if closed else self.OPEN
        try:
            current = self._read_outputs()
            # Clear unwanted outputs before setting new ones to avoid a transient heavy preset.
            for pin in sorted(range(2), key=target.__getitem__):
                if current[pin] == target[pin]:
                    continue
                if not self.io.setToolDigitalOut(pin, target[pin]):
                    raise RuntimeError(f"TO{pin} write rejected")
                deadline = time.monotonic() + 0.25
                while self.receiver.getDigitalOutState(16 + pin) != target[pin]:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"TO{pin} readback timed out")
                    time.sleep(0.002)
            if self._read_outputs() != target:
                raise RuntimeError("Tool outputs changed during the command")
        except Exception as exc:
            self.error = f"90D: {exc}"
            raise RuntimeError(self.error) from exc
        self.scalar = float(closed)
        if current != target:
            self.ready_at = time.monotonic() + self.settle_s
