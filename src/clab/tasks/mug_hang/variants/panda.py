"""MugHang observation contract on the Franka Emika Panda binding."""

from clab.robots.panda.binding import PandaBinding


class Binding(PandaBinding):
    task_id = "Mjlab-Manipulation-MugHang-Panda"
    # actor per-frame: 6 + 7 + 9 + 6 + 6 + 6 + 3 = 43; 5 frames = 215
    actor_dim = 215
    # critic_dim will be verified against live env manager
    critic_dim = 290
    experiment_name = "clab_panda_mug_hang_state"
    wandb_project = "clab_panda_mug_hang_state"


BINDING = Binding()
