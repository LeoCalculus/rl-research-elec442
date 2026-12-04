"""Episode-safe sliding history dataset with Skip-Stall Lookahead for Stage 1 BC."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from p2_rl.distillation.codec import (
  CONT_ACTION_DIM,
  FOLD_CENTER,
  FOLD_SCALE,
  FRAME_DIM,
  LEG_SCALE,
  hold_fold_target,
)
from p2_rl.p2.p2_constants import BODY_JOINTS, PRONE_JOINT_POS

# Fold zero-point of the proprioception (joint_pos_rel is relative to the prone pose).
_DEFAULT_FOLD_POS = np.array([PRONE_JOINT_POS.get(n, 0.0) for n in BODY_JOINTS], dtype=np.float32)


##
# Sliding history window builder (zero cross-episode leakage)
##

def build_history_indices(episode_id: np.ndarray, history_len: int) -> np.ndarray:
  """For every step t, return H frame indices [t-H+1, ..., t] clamped to episode start."""
  n = len(episode_id)
  if history_len == 1:
    return np.arange(n, dtype=np.int64)[:, None]

  ep_starts = np.zeros(n, dtype=np.int64)
  cur_start = 0
  for i in range(1, n):
    if episode_id[i] != episode_id[i - 1]:
      cur_start = i
    ep_starts[i] = cur_start

  offsets = np.arange(-(history_len - 1), 1, dtype=np.int64)[None, :] # (1, H)
  idx = np.arange(n, dtype=np.int64)[:, None] + offsets
  return np.maximum(idx, ep_starts[:, None])


def split_episodes(
  episode_id: np.ndarray,
  val_fraction: float = 0.10,
  seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
  """Split sample indices strictly by episode_id so train and val never share an episode."""
  unique_eps = np.unique(episode_id)
  rng = np.random.default_rng(seed)
  perm = rng.permutation(unique_eps)
  n_val = max(1, int(round(len(unique_eps) * val_fraction)))
  val_eps = set(perm[:n_val].tolist())
  is_val = np.array([int(e) in val_eps for e in episode_id], dtype=bool)
  return np.flatnonzero(~is_val), np.flatnonzero(is_val)


##
# Skip-Stall Lookahead: unblock motionless E3 / E4 settle pauses (0.0s, 3.0s, 7.5s)
##

def compute_skip_stall_targets(
  action: np.ndarray,
  proprio_clean: np.ndarray,
  user_cmd: np.ndarray,
  episode_id: np.ndarray,
  stall_thresh_rad: float = 0.0015,
  min_step_rad: float = 0.0035,
  max_step_rad: float = 0.04,
  max_lookahead: int = 80,
) -> tuple[np.ndarray, int]:
  """Advance target action past motionless dwell frames during unfinished E3 / E4 motions.

  During kneel ascent (target_posture=1, rear_fold_rel < 2.25 rad) or kneel descent
  (target_posture=0, rear_fold_rel > 0.12 rad), the teacher trajectory contains brief
  0.2-0.9 s static pauses (brake ready_time and intermediate settle holds). Supervising
  the motionless frame directly traps an MLP in a fixed point. Instead, for any static
  frame inside an unfinished transform, we look ahead within the same episode and posture
  command to the first frame that unlocks brakes and moves by >= min_step_rad (~0.2 deg).
  """
  n = len(action)
  targets = action.copy()
  leg_rad = action[:, 0:12] * LEG_SCALE[None, :]
  fold_rad = action[:, 16:18] * FOLD_SCALE[None, :]
  brk = action[:, 20]
  rear_fold_rel = proprio_clean[:, 46]
  posture = user_cmd[:, 3]
  vel_cmd = np.abs(user_cmd[:, 1]) + np.abs(user_cmd[:, 2])

  # Precompute episode end indices (exclusive).
  ep_ends = np.empty(n, dtype=np.int64)
  cur_end = n
  for i in range(n - 1, -1, -1):
    if i < n - 1 and episode_id[i] != episode_id[i + 1]:
      cur_end = i + 1
    ep_ends[i] = cur_end

  # Active unfinished transform frames:
  #   - Kneeling up: target_posture >= 0.5, fold not yet upright (< 2.25 rad)
  #   - Returning down: target_posture < 0.5, fold still kneeling (> 0.12 rad)
  in_e3 = (posture >= 0.5) & (rear_fold_rel < 2.25)
  in_e4 = (posture < 0.5) & (rear_fold_rel > 0.12)
  candidates = np.flatnonzero(in_e3 | in_e4)

  shifted = 0
  for t in candidates:
    # Only touch truly motionless dwell frames (< 0.09 deg over 2 ticks) or locked brakes;
    # never speed up slow balance segments like 'unload rear wheels' (~5.4 deg/s).
    t_next = min(int(ep_ends[t]) - 1, t + 2)
    cur_move = max(
      float(np.max(np.abs(leg_rad[t_next] - leg_rad[t]))),
      float(np.max(np.abs(fold_rad[t_next] - fold_rad[t]))),
    )
    if cur_move >= stall_thresh_rad and brk[t] < 0.5:
      continue

    # Ignore frames where user is still driving in E2 (let A1 brake cleanly first).
    if in_e3[t] and vel_cmd[t] > 0.05:
      continue

    end_k = min(int(ep_ends[t]), t + max_lookahead)
    p0 = posture[t]
    for k in range(t + 1, end_k):
      if posture[k] != p0:
        break
      d_leg = float(np.max(np.abs(leg_rad[k] - leg_rad[t])))
      d_fold = float(np.max(np.abs(fold_rad[k] - fold_rad[t])))
      d_max = max(d_leg, d_fold)
      if d_max > max_step_rad:
        # Take previous safe step if available so we never command a large jump.
        if k - 1 > t:
          targets[t] = action[k - 1]
          shifted += 1
        break
      if brk[k] < 0.5 and d_max >= min_step_rad:
        targets[t] = action[k]
        shifted += 1
        break

  return targets, shifted


##
# PyTorch Dataset returning (obs[H*50+5], cont_target[20], brake_target[1], expert_id)
##

class DistillationDataset(Dataset):
  """Memory-efficient pure-proprioception history dataset over collected A1 .npz."""

  def __init__(
    self,
    frames: np.ndarray,
    user_cmd: np.ndarray,
    action: np.ndarray,
    expert_id: np.ndarray,
    hist_idx: np.ndarray,
    sample_indices: np.ndarray,
  ):
    self.frames = frames       # (T, 50) float32 pure proprioception (no prev_action!)
    self.user_cmd = user_cmd   # (T, 5)  float32
    self.action = action       # (T, 21) float32
    self.expert_id = expert_id # (T,)    uint8
    self.hist_idx = hist_idx   # (T, H)  int64
    self.indices = sample_indices

  def __len__(self) -> int:
    return len(self.indices)

  def __getitem__(
    self, i: int
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t = int(self.indices[i])
    seq = self.frames[self.hist_idx[t]].reshape(-1) # (H * 50,)
    obs = np.concatenate([seq, self.user_cmd[t]], axis=0)
    act = self.action[t]
    return (
      torch.from_numpy(obs),
      torch.from_numpy(act[:CONT_ACTION_DIM]),
      torch.from_numpy(act[CONT_ACTION_DIM:]),
      torch.tensor(int(self.expert_id[t]), dtype=torch.long),
    )


def load_train_val_datasets(
  npz_path: Path | str,
  history_len: int = 5,
  val_fraction: float = 0.10,
  skip_stall: bool = True,
  seed: int = 42,
) -> tuple[DistillationDataset, DistillationDataset, np.ndarray, np.ndarray]:
  """Load .npz dataset, apply Skip-Stall Lookahead, and compute train-only normalizer."""
  data = np.load(npz_path)
  proprio = data["proprio"].astype(np.float32)
  proprio_clean = data["proprio_clean"].astype(np.float32)
  user_cmd = data["user_cmd"].astype(np.float32)
  action = data["action"].astype(np.float32)
  expert_id = data["expert_id"].astype(np.uint8)
  episode_id = data["episode_id"].astype(np.int32)

  assert proprio.shape[1] == FRAME_DIM
  if skip_stall:
    action, shifted = compute_skip_stall_targets(action, proprio_clean, user_cmd, episode_id)
    print(f"[DATA] Skip-Stall Lookahead unblocked {shifted:,} / {len(action):,} dwell frames")

  # Braked frames: use the fixed fold target that holds that end pose, as encode_control now
  # does (recordings made before that stored the measured fold angle; this is a no-op on new ones).
  braked = action[:, 20] >= 0.5
  fold_abs = proprio_clean[braked, 46:48] + _DEFAULT_FOLD_POS[None, :]
  action[braked, 16:18] = (hold_fold_target(fold_abs) - FOLD_CENTER[None, :]) / FOLD_SCALE[None, :]

  hist_idx = build_history_indices(episode_id, history_len)
  train_idx, val_idx = split_episodes(episode_id, val_fraction=val_fraction, seed=seed)

  # Compute observation normalizer stats strictly on training samples (no val leakage).
  frame_mean = proprio[train_idx].mean(axis=0)
  frame_std = proprio[train_idx].std(axis=0).clip(min=1e-3)
  cmd_mean = user_cmd[train_idx].mean(axis=0)
  cmd_std = user_cmd[train_idx].std(axis=0).clip(min=1e-3)
  obs_mean = np.concatenate([np.tile(frame_mean, history_len), cmd_mean]).astype(np.float32)
  obs_std = np.concatenate([np.tile(frame_std, history_len), cmd_std]).astype(np.float32)

  train_ds = DistillationDataset(proprio, user_cmd, action, expert_id, hist_idx, train_idx)
  val_ds = DistillationDataset(proprio, user_cmd, action, expert_id, hist_idx, val_idx)
  return train_ds, val_ds, obs_mean, obs_std
