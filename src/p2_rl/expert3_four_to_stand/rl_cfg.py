"""RL configuration for Expert 3 (P2-four-to-stand, residual trajectory tracking)."""

from mjlab.rl import RslRlOnPolicyRunnerCfg
from p2_rl.p2.rl_cfg import make_p2_ppo_cfg


def p2_four_to_stand_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  # Tight exploration around the approved kneel trajectory: smooth residuals only.
  return make_p2_ppo_cfg(
    experiment_name="expert3_four_to_stand",
    init_std=0.35,
    entropy_coef=0.003,
    max_iterations=3000,
  )


# Backwards-compatible alias if referenced elsewhere.
p3_four_to_stand_ppo_cfg = p2_four_to_stand_ppo_cfg
