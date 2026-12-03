"""RL configuration for Expert 4 (P2-stand-to-four, reverse residual trajectory tracking)."""

from mjlab.rl import RslRlOnPolicyRunnerCfg
from p2_rl.p2.rl_cfg import make_p2_ppo_cfg


def p2_stand_to_four_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  # Tight exploration around the reverse kneel trajectory: smooth residuals only.
  return make_p2_ppo_cfg(
    experiment_name="expert4_stand_to_four",
    init_std=0.35,
    entropy_coef=0.003,
    max_iterations=3000,
  )
