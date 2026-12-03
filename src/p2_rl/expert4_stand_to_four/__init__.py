from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import p2_stand_to_four_env_cfg
from .rl_cfg import p2_stand_to_four_ppo_cfg

# Register Expert 4: kneel-down standing -> four-feet standing.
register_mjlab_task(
  task_id="P2-stand-to-four",
  env_cfg=p2_stand_to_four_env_cfg(),
  play_env_cfg=p2_stand_to_four_env_cfg(play=True),
  rl_cfg=p2_stand_to_four_ppo_cfg(),
)
