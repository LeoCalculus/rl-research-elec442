"""Environment configuration for Expert 4 (P2-stand-to-four, reverse residual RL)."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg

from p2_rl.expert3_four_to_stand.commands import TransformCommandCfg
from p2_rl.expert3_four_to_stand.env_cfg import COMMAND_NAME, p2_four_to_stand_env_cfg

# Reverse playback speed along the 2.0x kneel reference (1.2x original sequence speed).
# Gravity-assisted descent from 101 deg upright tips past ~0.75x at high tyre friction,
# whereas 0.60x stays within <5 deg of the reference open-loop across the full DR range.
REVERSE_PLAYBACK_SPEED = 0.60


def p2_stand_to_four_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Build Expert 4 by reversing Expert 3's shared transform environment."""
  cfg = p2_four_to_stand_env_cfg(play=play)

  cmd_cfg = cfg.commands[COMMAND_NAME]
  assert isinstance(cmd_cfg, TransformCommandCfg)
  cmd_cfg.direction = "reverse"
  cmd_cfg.playback_speed = REVERSE_PLAYBACK_SPEED

  # Full reverse descent (~14.62 s / 0.60 = 24.4 s) + ready_time + settle + brake hold.
  if not play:
    cfg.episode_length_s = 28.0

  return cfg
