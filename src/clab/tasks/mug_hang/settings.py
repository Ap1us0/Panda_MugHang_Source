"""MugHang objective constants and reset categories."""

import os

from .variants import DEFAULT_ROBOT

EPISODE_SECONDS = 16.0
STABLE_SECONDS = 0.5
COLLECTED_TYPES = (
    "ObjectAnywhereEEAnywhere",
    "ObjectRestingEEGrasped",
    "ObjectAirborneEEGrasped",
    "HandleThreadedEEGrasped",
)
# Set CLAB_MUG_HANG_PREGRASP=0 when re-evaluating legacy 4-category v1-v3/PPO banks.
_USE_PREGRASP = (
    DEFAULT_ROBOT.name == "panda"
    and os.environ.get("CLAB_MUG_HANG_PREGRASP", "1") != "0"
)
RESET_TYPES = (
    *COLLECTED_TYPES,
    # Open hand directly above the mug rim, derived physically from
    # ObjectRestingEEGrasped rows (clab.tasks.pregrasp): bridges Type 0 (free
    # gripper) to Type 1 (held mug). Last, so indices 0..3 stay identical.
    "ObjectRestingEEPregrasp",
) if _USE_PREGRASP else COLLECTED_TYPES
