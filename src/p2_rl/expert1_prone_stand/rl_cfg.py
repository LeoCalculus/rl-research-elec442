"""Pure RL from prone to standing, this expert need a bit exploring"""

from mjlab.rl import RslRlOnPolicyRunnerCfg
from p2_rl.p2.rl_cfg import make_p2_ppo_cfg


def p2_prone_stand_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  # Residual tracking around the approved kneel trajectory: keep exploration tight.
  return make_p2_ppo_cfg(
    experiment_name="expert1_prone_stand",
    # 0.3, not 1.0: with the 0.8 rad action scale, std 1.0 flings the legs so hard the
    # reward rate is -72/s and PPO only learns to be quiet (tyres off, never rises).
    init_std=0.3,
    entropy_coef=0.005,
    max_iterations=3000,
  )