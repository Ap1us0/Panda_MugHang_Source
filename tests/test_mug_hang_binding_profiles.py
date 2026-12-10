"""Run with .venv/bin/python tests/test_mug_hang_binding_profiles.py on CPU."""

import os
import subprocess
import sys

CHECK = """
import mjlab
from clab.tasks.mug_hang.task import TASK
from clab.tasks.mug_hang.supermimic import MugHangMDP
from clab.tasks.mug_hang.reset_data import SPEC
from clab.tasks.mug_hang.proposals import DEFAULT_ROBOT
cfg = TASK.make_env_cfg()
robot = TASK.robot
assert DEFAULT_ROBOT is robot is SPEC.robot
assert sum(MugHangMDP.actor_widths)*5 == robot.actor_dim
assert len(robot.joints)==MugHangMDP.actor_widths[2]
assert len(SPEC.reset_types)==len(TASK.reset_types)
got=(robot.name,len(robot.arm_joints),robot.actor_dim,len(TASK.reset_types),cfg.actions[robot.action_name].open_position)
assert got==expected,(got,expected)
m=cfg.scene.entities['robot'].spec_fn().compile()
assert m.nq==len(robot.joints)
print('PROFILE PASS',got,flush=True)
"""


def test_profiles():
    for profile, expected in [
        ({}, ("panda", 7, 215, 5, 0.032)),
        (
            dict(
                CLAB_MUG_HANG_ROBOT="panda", CLAB_MUG_HANG_PREGRASP="0", CLAB_PANDA_OPEN_POS="0.04"
            ),
            ("panda", 7, 215, 4, 0.04),
        ),
        (dict(CLAB_MUG_HANG_ROBOT="arx5"), ("arx5", 6, 210, 4, 0.044)),
    ]:
        env = os.environ.copy()
        for key in ("CLAB_MUG_HANG_ROBOT", "CLAB_MUG_HANG_PREGRASP", "CLAB_PANDA_OPEN_POS"):
            env.pop(key, None)
        subprocess.run(
            [sys.executable, "-c", f"expected={expected!r}\n" + CHECK],
            env=env | profile,
            check=True,
        )


if __name__ == "__main__":
    test_profiles()
