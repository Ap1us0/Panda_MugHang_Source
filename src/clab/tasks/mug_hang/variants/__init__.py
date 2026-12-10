"""Choose the MugHang binding once, before the task is imported."""
import os

_robot = os.environ.get("CLAB_MUG_HANG_ROBOT", "panda").strip().lower()
if _robot == "panda":
    from .panda import BINDING as DEFAULT_ROBOT
elif _robot == "arx5":
    from .arx5 import BINDING as DEFAULT_ROBOT
else:
    raise ValueError(f"CLAB_MUG_HANG_ROBOT must be panda or arx5, got {_robot!r}")

__all__ = ["DEFAULT_ROBOT"]
