"""Stage 3 PPO Post-Training (Fine-Tuning) architecture and configuration for Student MLP.

Loads weights from Stage 1 (BC) or Stage 2 (On-Policy DAgger) into a matching
Actor-Critic (512 -> 256 -> 128, ELU) with conservative fine-tuning hyperparameters
and an optional frozen-teacher anchor loss so RL smooths cross-skill transitions
without forgetting low-frequency skills (E3 / E4).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Normal

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from .model import StudentMlpCfg, StudentMlpPolicy, _make_activation


##
# Conservative PPO fine-tuning hyperparameters (aligned with p2/rl_cfg.py)
##

@dataclass
class PpoFinetuneCfg:
  """Stage 3 PPO post-training settings starting from a distilled StudentMlpPolicy."""

  experiment_name: str = "student_b_ppo_finetune"
  critic_hidden_dims: tuple[int, ...] = (512, 256, 128)
  activation: str = "elu"

  # Low exploration & conservative clipping to refine transitions without forgetting skills.
  init_std: float = 0.10
  learning_rate: float = 1.0e-4
  clip_param: float = 0.15
  entropy_coef: float = 0.001
  value_loss_coef: float = 1.0
  gamma: float = 0.99
  lam: float = 0.95
  desired_kl: float = 0.008
  max_grad_norm: float = 0.5
  num_learning_epochs: int = 5
  num_mini_batches: int = 4
  num_steps_per_env: int = 24
  max_iterations: int = 1000

  # Anchor penalty toward the Stage 2 DAgger checkpoint (prevents skill forgetting).
  teacher_anchor_coef: float = 0.20
  brake_anchor_coef: float = 0.50


def make_student_ppo_cfg(cfg: PpoFinetuneCfg | None = None) -> RslRlOnPolicyRunnerCfg:
  """Build an mjlab/rsl_rl PPO runner config matching our Student MLP architecture."""
  c = cfg or PpoFinetuneCfg()
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation=c.activation,
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": c.init_std,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=c.critic_hidden_dims,
      activation=c.activation,
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=c.value_loss_coef,
      use_clipped_value_loss=True,
      clip_param=c.clip_param,
      entropy_coef=c.entropy_coef,
      num_learning_epochs=c.num_learning_epochs,
      num_mini_batches=c.num_mini_batches,
      learning_rate=c.learning_rate,
      schedule="adaptive",
      gamma=c.gamma,
      lam=c.lam,
      desired_kl=c.desired_kl,
      max_grad_norm=c.max_grad_norm,
    ),
    experiment_name=c.experiment_name,
    save_interval=100,
    num_steps_per_env=c.num_steps_per_env,
    max_iterations=c.max_iterations,
  )


##
# Student Actor-Critic wrapper for Stage 3 PPO post-training (continuous 20D + brake 1D)
##

class StudentActorCritic(nn.Module):
  """Combines pretrained StudentMlpPolicy actor with a matching (512-256-128) critic."""

  def __init__(
    self,
    actor: StudentMlpPolicy,
    critic_obs_dim: int,
    ppo_cfg: PpoFinetuneCfg | None = None,
  ):
    super().__init__()
    self.ppo_cfg = ppo_cfg or PpoFinetuneCfg()
    self.actor = actor

    # Privileged critic normalizer + (512 -> 256 -> 128 -> 1) value network.
    self.register_buffer("critic_mean", torch.zeros(critic_obs_dim, dtype=torch.float32))
    self.register_buffer("critic_std", torch.ones(critic_obs_dim, dtype=torch.float32))

    layers: list[nn.Module] = []
    in_dim = critic_obs_dim
    for h_dim in self.ppo_cfg.critic_hidden_dims:
      layers.append(nn.Linear(in_dim, h_dim))
      layers.append(_make_activation(self.ppo_cfg.activation))
      in_dim = h_dim
    layers.append(nn.Linear(in_dim, 1))
    self.critic = nn.Sequential(*layers)

  @classmethod
  def from_pretrained(
    cls,
    ckpt_path: Path | str,
    critic_obs_dim: int,
    ppo_cfg: PpoFinetuneCfg | None = None,
    device: str | torch.device = "cpu",
  ) -> StudentActorCritic:
    """Warm-start Stage 3 Actor-Critic directly from a Stage 1 BC or Stage 2 DAgger .pt."""
    c = ppo_cfg or PpoFinetuneCfg()
    actor, _ = StudentMlpPolicy.load_checkpoint(ckpt_path, device=device)
    # Reset exploration std to conservative fine-tuning scale.
    with torch.no_grad():
      actor.log_std.fill_(math.log(c.init_std))
    ac = cls(actor=actor, critic_obs_dim=critic_obs_dim, ppo_cfg=c).to(device)
    return ac

  def value(self, critic_obs: torch.Tensor) -> torch.Tensor:
    x = (critic_obs - self.critic_mean) / (self.critic_std + 1e-8)
    return self.critic(x).squeeze(-1)

  def distribution(self, actor_obs: torch.Tensor) -> tuple[Normal, Bernoulli]:
    cont_mean, brk_logit = self.actor(actor_obs)
    std = self.actor.action_std.expand_as(cont_mean)
    return Normal(cont_mean, std), Bernoulli(logits=brk_logit.squeeze(-1))

  def sample_action(
    self, actor_obs: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample (action_21, log_prob, entropy) for on-policy PPO rollouts."""
    cont_dist, brk_dist = self.distribution(actor_obs)
    cont_act = cont_dist.sample()
    brk_act = brk_dist.sample()
    log_prob = cont_dist.log_prob(cont_act).sum(dim=-1) + brk_dist.log_prob(brk_act)
    entropy = cont_dist.entropy().sum(dim=-1) + brk_dist.entropy()
    action_21 = torch.cat([cont_act, brk_act.unsqueeze(-1)], dim=-1)
    return action_21, log_prob, entropy

  def evaluate_actions(
    self, actor_obs: torch.Tensor, critic_obs: torch.Tensor, actions_21: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate (log_prob, entropy, value) during PPO minibatch updates."""
    cont_dist, brk_dist = self.distribution(actor_obs)
    cont_act = actions_21[..., :20]
    brk_act = actions_21[..., 20]
    log_prob = cont_dist.log_prob(cont_act).sum(dim=-1) + brk_dist.log_prob(brk_act)
    entropy = cont_dist.entropy().sum(dim=-1) + brk_dist.entropy()
    val = self.value(critic_obs)
    return log_prob, entropy, val

  def teacher_anchor_loss(
    self, actor_obs: torch.Tensor, anchor_policy: StudentMlpPolicy
  ) -> torch.Tensor:
    """MSE + KL anchor toward frozen Stage 2 checkpoint to prevent skill forgetting."""
    cont_cur, brk_cur = self.actor(actor_obs)
    with torch.no_grad():
      cont_ref, brk_ref = anchor_policy(actor_obs)
    cont_mse = (cont_cur - cont_ref).pow(2).mean()
    brk_kl = nn.functional.binary_cross_entropy_with_logits(
      brk_cur, torch.sigmoid(brk_ref)
    )
    return (
      self.ppo_cfg.teacher_anchor_coef * cont_mse
      + self.ppo_cfg.brake_anchor_coef * brk_kl
    )
