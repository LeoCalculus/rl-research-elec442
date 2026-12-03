from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import p2_four_to_stand_env_cfg
from .rl_cfg import p2_four_to_stand_ppo_cfg

# Register Expert 3: four-feet standing -> kneel-down standing.
register_mjlab_task(
  task_id="P2-four-to-stand",
  env_cfg=p2_four_to_stand_env_cfg(),
  play_env_cfg=p2_four_to_stand_env_cfg(play=True),
  rl_cfg=p2_four_to_stand_ppo_cfg(),
)
