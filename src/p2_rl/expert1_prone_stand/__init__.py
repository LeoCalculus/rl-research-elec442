from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import p2_prone_stand_env_cfg
from .rl_cfg import p2_prone_stand_ppo_cfg

# register the training task:
register_mjlab_task(
  task_id="P2-lay-stand",
  env_cfg=p2_prone_stand_env_cfg(),
  play_env_cfg=p2_prone_stand_env_cfg(play=True),
  rl_cfg=p2_prone_stand_ppo_cfg(),
)
