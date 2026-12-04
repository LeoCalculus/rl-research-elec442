"""Stage 1 Offline Behavior Cloning (BC) trainer for StudentMlpPolicy.

Trains the unified (512 -> 256 -> 128, ELU) Student MLP on collected A1 trajectories
using vectorized GPU-resident minibatches (~10-15 s for 60 epochs on RTX 4090/5080),
saving checkpoints ready for Stage 2 On-Policy DAgger and Stage 3 PPO Fine-Tuning.

Usage:
  python -m p2_rl.distillation.mlp.train_bc --epochs 60 --batch-size 2048
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn

from p2_rl.distillation.codec import (
  ARM_SCALE,
  CONT_ACTION_DIM,
  EXPERT_TO_INT,
  FOLD_SCALE,
  LEG_SCALE,
  WHEEL_VEL_SCALE,
)
from p2_rl.distillation.collect_data import DEFAULT_OUTPUT

from .dataset import load_train_val_datasets
from .model import StudentMlpCfg, StudentMlpPolicy


##
# Default checkpoint location and per-channel continuous loss weights
##

CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoint"

# Emphasize legs, folds, and arm_deploy (key for balance and kneel clearance).
CHANNEL_WEIGHTS = np.array(
  [2.0] * 12   # 12 leg joint position targets
  + [1.0] * 4  # 4 M3508 wheel velocity targets
  + [2.5] * 2  # 2 RH-17 fold joint targets
  + [1.5] * 2, # 2 arm_deploy targets
  dtype=np.float32,
)
BRAKE_LOSS_WEIGHT = 0.5


##
# Vectorized tensor builder + weighted BC loss (MSE + label-smoothed BCE)
##

def _materialize_tensors(
  ds,
  device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Pre-build contiguous (obs, cont_tgt, brk_tgt, eid) tensors on device for fast training."""
  idx = ds.indices
  seq = ds.frames[ds.hist_idx[idx]].reshape(len(idx), -1)
  obs = np.concatenate([seq, ds.user_cmd[idx]], axis=-1).astype(np.float32, copy=False)
  act = ds.action[idx]
  eid = ds.expert_id[idx].astype(np.int64, copy=False)
  return (
    torch.from_numpy(obs).to(device),
    torch.from_numpy(act[:, :CONT_ACTION_DIM].copy()).to(device),
    torch.from_numpy(act[:, CONT_ACTION_DIM:].copy()).to(device),
    torch.from_numpy(eid).to(device),
  )


def compute_bc_loss(
  cont_pred: torch.Tensor,
  brk_logit: torch.Tensor,
  cont_tgt: torch.Tensor,
  brk_tgt: torch.Tensor,
  w_ch: torch.Tensor,
  bce: nn.BCEWithLogitsLoss,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  sq_err = (cont_pred - cont_tgt).pow(2)
  cont_loss = (sq_err * w_ch).mean()
  # Light label smoothing (0.02) prevents BCE logit explosion on 1-tick brake-flip edges.
  brk_smooth = brk_tgt * 0.96 + 0.02
  brk_loss = bce(brk_logit, brk_smooth)
  total = cont_loss + BRAKE_LOSS_WEIGHT * brk_loss
  return total, cont_loss, brk_loss


@torch.no_grad()
def _evaluate_tensors(
  model: StudentMlpPolicy,
  obs_all: torch.Tensor,
  cont_all: torch.Tensor,
  brk_all: torch.Tensor,
  eid_all: torch.Tensor,
  batch_size: int,
  w_ch: torch.Tensor,
  bce: nn.BCEWithLogitsLoss,
  device: torch.device,
) -> dict[str, float]:
  model.eval()
  leg_scale_t = torch.from_numpy(LEG_SCALE).to(device)
  fold_scale_t = torch.from_numpy(FOLD_SCALE).to(device)
  arm_scale_t = torch.from_numpy(ARM_SCALE).to(device)

  n = len(obs_all)
  total_loss = 0.0
  total_cont = 0.0
  leg_rad_err = 0.0
  wheel_err = 0.0
  fold_rad_err = 0.0
  arm_rad_err = 0.0
  brk_correct = 0
  per_exp_loss = {code: 0.0 for code in EXPERT_TO_INT.values()}
  per_exp_n = {code: 0 for code in EXPERT_TO_INT.values()}

  for start in range(0, n, batch_size):
    end = min(start + batch_size, n)
    obs = obs_all[start:end]
    cont_tgt = cont_all[start:end]
    brk_tgt = brk_all[start:end]
    eid = eid_all[start:end]

    cont_pred, brk_logit = model(obs)
    loss, cont_loss, _ = compute_bc_loss(cont_pred, brk_logit, cont_tgt, brk_tgt, w_ch, bce)

    bs = end - start
    total_loss += float(loss.item()) * bs
    total_cont += float(cont_loss.item()) * bs

    diff = (cont_pred - cont_tgt).abs()
    leg_rad_err += float((diff[:, 0:12] * leg_scale_t).mean(dim=1).sum().item())
    wheel_err += float((diff[:, 12:16] * WHEEL_VEL_SCALE).mean(dim=1).sum().item())
    fold_rad_err += float((diff[:, 16:18] * fold_scale_t).mean(dim=1).sum().item())
    arm_rad_err += float((diff[:, 18:20] * arm_scale_t).mean(dim=1).sum().item())

    brk_correct += int(((brk_logit >= 0.0).float() == brk_tgt).sum().item())

    sample_mse = ((cont_pred - cont_tgt).pow(2) * w_ch).mean(dim=1)
    for code in per_exp_loss:
      mask = eid == code
      cnt = int(mask.sum().item())
      if cnt > 0:
        per_exp_loss[code] += float(sample_mse[mask].sum().item())
        per_exp_n[code] += cnt

  metrics = {
    "val_loss": total_loss / max(n, 1),
    "val_cont": total_cont / max(n, 1),
    "leg_mae_deg": math.degrees(leg_rad_err / max(n, 1)),
    "wheel_mae_rads": wheel_err / max(n, 1),
    "fold_mae_deg": math.degrees(fold_rad_err / max(n, 1)),
    "arm_mae_deg": math.degrees(arm_rad_err / max(n, 1)),
    "brake_acc_pct": 100.0 * brk_correct / max(n, 1),
  }
  for code in per_exp_loss:
    metrics[f"e{code + 1}_mse"] = per_exp_loss[code] / max(per_exp_n[code], 1)
  return metrics


##
# Main Stage 1 BC training loop
##

def train_bc(
  data_path: Path = DEFAULT_OUTPUT,
  output_dir: Path = CHECKPOINT_DIR,
  history_len: int = 5,
  epochs: int = 80,
  batch_size: int = 2048,
  lr: float = 1e-3,
  weight_decay: float = 1e-4,
  skip_stall: bool = True,
  seed: int = 42,
  device_str: str | None = None,
) -> Path:
  torch.manual_seed(seed)
  np.random.seed(seed)
  device = torch.device(device_str or ("cuda:0" if torch.cuda.is_available() else "cpu"))

  train_ds, val_ds, obs_mean, obs_std = load_train_val_datasets(
    data_path, history_len=history_len, val_fraction=0.10, skip_stall=skip_stall, seed=seed
  )
  tr_obs, tr_cont, tr_brk, _ = _materialize_tensors(train_ds, device)
  va_obs, va_cont, va_brk, va_eid = _materialize_tensors(val_ds, device)

  cfg = StudentMlpCfg(history_len=history_len, hidden_dims=(512, 256, 128), activation="elu")
  model = StudentMlpPolicy(cfg).to(device)
  model.set_normalizer(obs_mean, obs_std)

  w_ch = torch.from_numpy(CHANNEL_WEIGHTS).to(device)
  bce = nn.BCEWithLogitsLoss()
  optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)

  n_train = len(tr_obs)
  n_params = sum(p.numel() for p in model.parameters())
  print(
    f"[STAGE 1 BC] device={device} | obs_dim={cfg.obs_dim} (H={history_len}) | "
    f"mlp={cfg.hidden_dims} ({n_params:,} params) | train={n_train:,} val={len(va_obs):,}",
    flush=True,
  )

  best_val = float("inf")
  best_path = output_dir / "student_bc_best.pt"
  last_path = output_dir / "student_bc_last.pt"
  t0 = time.perf_counter()

  for ep in range(1, epochs + 1):
    model.train()
    perm = torch.randperm(n_train, device=device)
    tr_cont_sum = 0.0
    for start in range(0, n_train, batch_size):
      idx = perm[start : start + batch_size]
      optimizer.zero_grad(set_to_none=True)
      cont_pred, brk_logit = model(tr_obs[idx])
      loss, cont_loss, _ = compute_bc_loss(
        cont_pred, brk_logit, tr_cont[idx], tr_brk[idx], w_ch, bce
      )
      loss.backward()
      nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
      optimizer.step()
      tr_cont_sum += float(cont_loss.item()) * len(idx)
    scheduler.step()

    val = _evaluate_tensors(model, va_obs, va_cont, va_brk, va_eid, batch_size, w_ch, bce, device)
    # Select best checkpoint by continuous physical control error (not noisy brake-edge BCE).
    improved = val["val_cont"] < best_val
    if improved:
      best_val = val["val_cont"]
      model.save_checkpoint(best_path, meta={"stage": "bc", "epoch": ep, **val})

    if ep == 1 or ep % 5 == 0 or ep == epochs:
      mark = "*" if improved else " "
      print(
        f"  ep {ep:3d}/{epochs} {mark} | tr_cont={tr_cont_sum/max(n_train,1):.5f} "
        f"val_cont={val['val_cont']:.5f} | leg={val['leg_mae_deg']:.2f}deg "
        f"wh={val['wheel_mae_rads']:.2f} fold={val['fold_mae_deg']:.2f}deg "
        f"arm={val['arm_mae_deg']:.2f}deg brk={val['brake_acc_pct']:.2f}% | "
        f"E1..4=({val['e1_mse']:.4f},{val['e2_mse']:.4f},{val['e3_mse']:.4f},{val['e4_mse']:.4f})",
        flush=True,
      )

  model.save_checkpoint(last_path, meta={"stage": "bc", "epoch": epochs, **val})
  print(f"[DONE] Stage 1 BC finished in {time.perf_counter()-t0:.1f}s | best={best_path} (val_cont={best_val:.5f})")
  return best_path


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Stage 1 Offline BC trainer for P2 Student MLP.")
  parser.add_argument("--data", type=Path, default=DEFAULT_OUTPUT)
  parser.add_argument("--output-dir", type=Path, default=CHECKPOINT_DIR)
  parser.add_argument("--history-len", type=int, default=5)
  parser.add_argument("--epochs", type=int, default=80)
  parser.add_argument("--batch-size", type=int, default=2048)
  parser.add_argument("--lr", type=float, default=1e-3)
  parser.add_argument("--no-skip-stall", action="store_true")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--device", type=str, default=None)
  args = parser.parse_args()
  train_bc(
    data_path=args.data,
    output_dir=args.output_dir,
    history_len=args.history_len,
    epochs=args.epochs,
    batch_size=args.batch_size,
    lr=args.lr,
    skip_stall=not args.no_skip_stall,
    seed=args.seed,
    device_str=args.device,
  )
