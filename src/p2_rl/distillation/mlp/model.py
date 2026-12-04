"""Student MLP policy architecture matching P2 PPO experts (512 -> 256 -> 128, ELU)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from p2_rl.distillation.codec import ACTION_DIM, CMD_DIM, CONT_ACTION_DIM, FRAME_DIM


##
# Student MLP config (same hidden backbone & activation as make_p2_ppo_cfg in p2/rl_cfg.py)
##

@dataclass
class StudentMlpCfg:
  """Architecture hyperparameters shared across Stage 1 BC, Stage 2 DAgger, and Stage 3 PPO."""

  history_len: int = 5                           # H frames of 50D proprioception (no prev_action)
  hidden_dims: tuple[int, ...] = (512, 256, 128) # exact match to PPO expert MLPs
  activation: str = "elu"                        # exact match to make_p2_ppo_cfg()
  init_std: float = 0.12                         # initial exploration std for Stage 3 PPO
  min_std: float = 0.02                          # floor on PPO std during fine-tuning

  @property
  def obs_dim(self) -> int:
    return self.history_len * FRAME_DIM + CMD_DIM


def _make_activation(name: str) -> nn.Module:
  if name.lower() == "elu":
    return nn.ELU()
  if name.lower() == "relu":
    return nn.ReLU()
  if name.lower() == "silu":
    return nn.SiLU()
  raise ValueError(f"Unsupported activation '{name}'.")


##
# Unified single-policy Student MLP (continuous 20D targets + 1D RH-17 brake logit)
##

class StudentMlpPolicy(nn.Module):
  """Single end-to-end Student MLP replacing all 4 experts + state machine + phase clock.

  Input : obs = [H x 50D proprio, 5D user_cmd] (default H=5 -> 255D)
  Output:
    - cont_mean   : (B, 20) normalized [leg_pos(12), wheel_vel(4), fold_pos(2), arm_deploy(2)]
    - brake_logit : (B, 1)  RH-17 mechanical brake logit (sigmoid >= 0.5 -> locked)
  """

  def __init__(self, cfg: StudentMlpCfg | None = None):
    super().__init__()
    self.cfg = cfg or StudentMlpCfg()
    obs_dim = self.cfg.obs_dim

    # Frozen input normalizer stats (fitted on Stage 1 dataset, preserved through Stage 2/3).
    self.register_buffer("obs_mean", torch.zeros(obs_dim, dtype=torch.float32))
    self.register_buffer("obs_std", torch.ones(obs_dim, dtype=torch.float32))

    # MLP backbone matching rsl_rl actor architecture (512 -> 256 -> 128 -> 21).
    layers: list[nn.Module] = []
    in_dim = obs_dim
    for h_dim in self.cfg.hidden_dims:
      layers.append(nn.Linear(in_dim, h_dim))
      layers.append(_make_activation(self.cfg.activation))
      in_dim = h_dim
    layers.append(nn.Linear(in_dim, ACTION_DIM))
    self.mlp = nn.Sequential(*layers)

    # Learnable diagonal log-std for Stage 3 PPO fine-tuning (unused in BC / deterministic play).
    self.log_std = nn.Parameter(
      torch.full((CONT_ACTION_DIM,), math.log(self.cfg.init_std), dtype=torch.float32)
    )

  def set_normalizer(self, mean: np.ndarray | torch.Tensor, std: np.ndarray | torch.Tensor) -> None:
    """Store dataset observation mean and std inside the model checkpoint."""
    mean_t = torch.as_tensor(mean, dtype=torch.float32, device=self.obs_mean.device)
    std_t = torch.as_tensor(std, dtype=torch.float32, device=self.obs_std.device).clamp(min=1e-3)
    self.obs_mean.copy_(mean_t)
    self.obs_std.copy_(std_t)

  def normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
    return (obs - self.obs_mean) / (self.obs_std + 1e-8)

  def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (cont_mean[B, 20], brake_logit[B, 1])."""
    raw = self.mlp(self.normalize_obs(obs))
    return raw[..., :CONT_ACTION_DIM], raw[..., CONT_ACTION_DIM:]

  @property
  def action_std(self) -> torch.Tensor:
    return self.log_std.exp().clamp(min=self.cfg.min_std, max=1.0)

  @torch.no_grad()
  def act_deterministic(self, obs_np: np.ndarray) -> np.ndarray:
    """Run one deterministic 50 Hz forward pass, returning 21D [cont(20), brake_prob(1)]."""
    device = self.obs_mean.device
    x = torch.from_numpy(obs_np).to(device=device, dtype=torch.float32).unsqueeze(0)
    cont, brk_logit = self.forward(x)
    brk_prob = torch.sigmoid(brk_logit)
    out = torch.cat([cont, brk_prob], dim=-1).squeeze(0)
    return out.cpu().numpy().astype(np.float32, copy=False)

  ##
  # Self-contained checkpoint I/O (carries StudentMlpCfg + normalizer + weights)
  ##

  def save_checkpoint(self, path: Path | str, meta: dict[str, Any] | None = None) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload = {
      "cfg": asdict(self.cfg),
      "state_dict": self.state_dict(),
      "meta": meta or {},
    }
    torch.save(payload, str(dst))
    return dst

  @classmethod
  def load_checkpoint(
    cls, path: Path | str, device: str | torch.device = "cpu"
  ) -> tuple[StudentMlpPolicy, dict[str, Any]]:
    payload = torch.load(str(path), map_location=device, weights_only=False)
    cfg_dict = dict(payload["cfg"])
    cfg_dict["hidden_dims"] = tuple(cfg_dict["hidden_dims"])
    model = cls(StudentMlpCfg(**cfg_dict)).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, dict(payload.get("meta", {}))
