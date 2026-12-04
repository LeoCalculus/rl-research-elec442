"""Automated headless data collection using A1 + 4 Experts for Stage 1 BC training.

Runs randomized user-command scenarios across multiple CPU workers via HeadlessRunner
(zero GUI, shared noise_cfg domain randomization), filters out any unhealthy episodes,
and saves clean teacher trajectories into src/p2_rl/distillation/data/.

Usage:
  python -m p2_rl.distillation.collect_data --episodes 180 --workers 10
  python -m p2_rl.distillation.collect_data --episodes 24 --workers 4 --output data/dev.npz
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import torch

from p2_rl.p2.p2_constants import PRONE_HEIGHT, STAND_HEIGHT
from p2_rl.statemachine.a0_fsm import UserCommand
from p2_rl.statemachine.a1_fsm import KNEEL_DRIVE_MAX_SPEED
from p2_rl.statemachine.experts import ExpertId
from p2_rl.statemachine.headless import HeadlessRunner
from p2_rl.statemachine.p2_plant import POLICY_DT

from .codec import ACTION_DIM, CMD_DIM, EXPERT_TO_INT, encode_control, encode_user_cmd


##
# Output directory and balanced 6-scenario sampling weights
##

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_OUTPUT = DATA_DIR / "a1_dataset.npz"

SCENARIOS = (
  "prone_stand",         # 0: E1 height changes + prone->W / prone->V handoffs
  "locomotion",          # 1: E2 drive/turn/height/stop + mid-drive V / lower-to-prone
  "four_to_kneel",       # 2: E3 full & RSI ascent + stray key distractors
  "kneel_drive_recover", # 3: E3 upright W/S/P rolling + blocked keys + H recovery
  "kneel_to_four",       # 4: E4 full & RSI descent + post-landing E2/E1 handoff
  "full_routine",        # 5: Long end-to-end chain across all 4 experts
)
SCENARIO_WEIGHTS = np.array([0.16, 0.28, 0.18, 0.14, 0.18, 0.06], dtype=np.float64)
SCENARIO_WEIGHTS /= SCENARIO_WEIGHTS.sum()


##
# Randomized user-command generators per scenario (simulating diverse human operators)
##

def _step_segment(
  runner: HeadlessRunner,
  steps: int,
  cmd: UserCommand,
  target_posture: float,
  prev_action: np.ndarray,
  buf: dict[str, list],
  noisy_student: bool,
  pulse_first_only: bool = True,
) -> tuple[np.ndarray, bool]:
  """Run one command segment, recording (proprio, user_cmd, prev_action, action, expert)."""
  for i in range(steps):
    if i > 0 and pulse_first_only:
      step_cmd = UserCommand(
        target_height=cmd.target_height,
        forward_vel=cmd.forward_vel,
        yaw_rate=cmd.yaw_rate,
        height_input=False,
        stop_input=False,
        request_kneel=False,
        request_four_feet=False,
      )
    else:
      step_cmd = cmd

    # Record observations BEFORE stepping physics (causal s_t -> a_t pair).
    prop_clean = runner.plant.read_proprio()
    prop_student = runner.read_student_proprio(noisy=noisy_student)
    u_cmd_5 = encode_user_cmd(
      target_height=step_cmd.target_height,
      forward_vel=step_cmd.forward_vel,
      yaw_rate=step_cmd.yaw_rate,
      target_posture=target_posture,
    )

    ctrl = runner.step(step_cmd, dt=POLICY_DT)
    act_21 = encode_control(ctrl)
    eid = EXPERT_TO_INT[runner.fsm.active_expert]

    buf["proprio"].append(prop_student)
    buf["proprio_clean"].append(prop_clean)
    buf["user_cmd"].append(u_cmd_5)
    buf["prev_action"].append(prev_action.copy())
    buf["action"].append(act_21)
    buf["expert_id"].append(eid)

    prev_action = act_21
    if not runner.is_healthy():
      return prev_action, False
  return prev_action, True


def _sample_drive_cmd(rng: np.random.Generator, cur_h: float) -> tuple[UserCommand, float]:
  """Sample diverse locomotion modes: straight, spin, curve+height, or full stop."""
  mode = int(rng.choice(4, p=[0.30, 0.20, 0.30, 0.20]))
  h = float(rng.uniform(0.26, STAND_HEIGHT)) if rng.random() < 0.6 else cur_h
  if mode == 0: # straight forward / backward
    v = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.30, 1.00))
    return UserCommand(target_height=h, forward_vel=v), h
  if mode == 1: # in-place turn
    w = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.50, 1.50))
    return UserCommand(target_height=h, yaw_rate=w), h
  if mode == 2: # curved driving + height change
    v = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.30, 0.85))
    w = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.40, 1.30))
    return UserCommand(target_height=h, forward_vel=v, yaw_rate=w), h
  # symmetric stop (P)
  return UserCommand(target_height=h, forward_vel=0.0, yaw_rate=0.0, stop_input=True), h


def _run_episode(
  runner: HeadlessRunner,
  scenario_idx: int,
  rng: np.random.Generator,
  dr_prob: float,
) -> dict[str, np.ndarray] | None:
  """Generate one clean multi-segment episode under the chosen scenario."""
  scenario = SCENARIOS[scenario_idx]
  use_dr = bool(rng.random() < dr_prob)
  buf: dict[str, list] = {
    "proprio": [],
    "proprio_clean": [],
    "user_cmd": [],
    "prev_action": [],
    "action": [],
    "expert_id": [],
  }

  def _seg(dur_s: float, cmd: UserCommand, posture: float, prev_a: np.ndarray) -> tuple[np.ndarray, bool]:
    return _step_segment(
      runner, int(round(dur_s / POLICY_DT)), cmd, posture, prev_a, buf, noisy_student=use_dr
    )

  if scenario == "prone_stand":
    ctrl0 = runner.reset(scenario="prone", enable_dr=use_dr)
    prev_a = encode_control(ctrl0)
    # 1. Brief prone hold
    prev_a, ok = _seg(float(rng.uniform(0.4, 0.9)), UserCommand(target_height=PRONE_HEIGHT), 0.0, prev_a)
    if not ok:
      return None
    branch = int(rng.choice(3, p=[0.45, 0.35, 0.20]))
    if branch == 0:
      # Multi-height E1 cycling (including full stand & back to prone)
      for h_tgt in (
        float(rng.uniform(0.28, STAND_HEIGHT)),
        STAND_HEIGHT,
        float(rng.uniform(0.22, 0.38)),
        PRONE_HEIGHT,
      ):
        prev_a, ok = _seg(float(rng.uniform(2.0, 2.8)), UserCommand(target_height=h_tgt, height_input=True), 0.0, prev_a)
        if not ok:
          return None
    elif branch == 1:
      # Direct W/S/A/D from prone OR from mid-height (teaches E1 -> E2 handoff!)
      if rng.random() < 0.5:
        mid_h = float(rng.uniform(0.28, 0.42))
        prev_a, ok = _seg(1.8, UserCommand(target_height=mid_h, height_input=True), 0.0, prev_a)
        if not ok:
          return None
      else:
        mid_h = 0.28
      drv_cmd, mid_h = _sample_drive_cmd(rng, mid_h)
      if abs(drv_cmd.forward_vel) < 1e-4 and abs(drv_cmd.yaw_rate) < 1e-4:
        drv_cmd.forward_vel = float(rng.uniform(0.45, 0.85))
      prev_a, ok = _seg(3.0, drv_cmd, 0.0, prev_a)
      if not ok:
        return None
      prev_a, ok = _seg(1.5, UserCommand(target_height=mid_h, stop_input=True), 0.0, prev_a)
      if not ok:
        return None
    else:
      # Direct V from prone (teaches A1's rise-to-0.45 -> E3 kneel sequence!)
      prev_a, ok = _seg(20.0, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), 1.0, prev_a)
      if not ok:
        return None

  elif scenario == "locomotion":
    ctrl0 = runner.reset(scenario="drive", enable_dr=use_dr)
    prev_a = encode_control(ctrl0)
    cur_h = STAND_HEIGHT
    # 4-6 randomized locomotion segments
    for _ in range(int(rng.integers(4, 7))):
      cmd, cur_h = _sample_drive_cmd(rng, cur_h)
      prev_a, ok = _seg(float(rng.uniform(1.6, 2.8)), cmd, 0.0, prev_a)
      if not ok:
        return None
    # Tail transition: either lower to prone (E2->E1) or trigger kneel mid-move (E2->E3)
    tail = int(rng.choice(3, p=[0.40, 0.35, 0.25]))
    if tail == 0:
      prev_a, ok = _seg(1.4, UserCommand(target_height=cur_h, stop_input=True), 0.0, prev_a)
      if not ok:
        return None
      prev_a, ok = _seg(2.8, UserCommand(target_height=PRONE_HEIGHT, height_input=True), 0.0, prev_a)
      if not ok:
        return None
    elif tail == 1:
      # Trigger V directly while moving -> A1 brakes, rises to 0.45 m, enters E3!
      prev_a, ok = _seg(4.5, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), 1.0, prev_a)
      if not ok:
        return None

  elif scenario == "four_to_kneel":
    # 50% full ascent from stand, 50% RSI mid-ascent
    if rng.random() < 0.5:
      ctrl0 = runner.reset(scenario="stand", enable_dr=use_dr)
      prev_a = encode_control(ctrl0)
      rem_s = 17.2
      first = UserCommand(target_height=STAND_HEIGHT, request_kneel=True)
    else:
      ctrl0 = runner.reset(scenario="e3_phase", enable_dr=use_dr)
      # Brief 0.1 s physics settle (unrecorded)
      for _ in range(5):
        ctrl0 = runner.step(UserCommand(target_height=STAND_HEIGHT), dt=POLICY_DT)
      if not runner.is_healthy():
        return None
      prev_a = encode_control(ctrl0)
      rem_s = max(2.5, (runner.fsm.kneel_ref.duration - runner.fsm.phase) + 2.0)
      first = UserCommand(target_height=STAND_HEIGHT)

    # Split ascent into chunks with occasional blocked-key distractors (A/D or Down)
    t_left = rem_s
    is_first = True
    while t_left > 0.05:
      chunk = min(t_left, float(rng.uniform(2.0, 4.5)))
      if is_first:
        cmd = first
        is_first = False
      elif rng.random() < 0.25:
        # Inject distractor yaw/height while kneeling (A1 blocks it!)
        cmd = UserCommand(
          target_height=float(rng.uniform(0.25, STAND_HEIGHT)),
          yaw_rate=float(rng.choice([-1.2, 0.0, 1.2])),
          height_input=bool(rng.random() < 0.5),
        )
      else:
        cmd = UserCommand(target_height=STAND_HEIGHT)
      prev_a, ok = _seg(chunk, cmd, 1.0, prev_a)
      if not ok:
        return None
      t_left -= chunk

  elif scenario == "kneel_drive_recover":
    ctrl0 = runner.reset(scenario="kneel", enable_dr=use_dr)
    # 0.2 s contact settle on upright front wheels before recording
    for _ in range(10):
      ctrl0 = runner.step(UserCommand(target_height=STAND_HEIGHT), dt=POLICY_DT)
    if not runner.is_healthy():
      return None
    prev_a = encode_control(ctrl0)

    # 3-4 upright rolling segments (W/S/P + blocked A/D/Down distractors)
    for _ in range(int(rng.integers(3, 5))):
      choice = int(rng.choice(4, p=[0.35, 0.35, 0.15, 0.15]))
      if choice == 0:
        v = float(rng.uniform(0.15, KNEEL_DRIVE_MAX_SPEED))
        cmd = UserCommand(target_height=STAND_HEIGHT, forward_vel=v)
      elif choice == 1:
        v = -float(rng.uniform(0.15, KNEEL_DRIVE_MAX_SPEED))
        cmd = UserCommand(target_height=STAND_HEIGHT, forward_vel=v)
      elif choice == 2:
        cmd = UserCommand(target_height=STAND_HEIGHT, stop_input=True)
      else:
        # Stray blocked A/D + Down keys while upright
        cmd = UserCommand(
          target_height=0.25,
          yaw_rate=float(rng.choice([-1.2, 1.2])),
          height_input=True,
        )
      prev_a, ok = _seg(float(rng.uniform(1.8, 3.0)), cmd, 1.0, prev_a)
      if not ok:
        return None
    # Trigger H recovery (even mid-roll -> A1 brakes to 0, then enters E4!)
    prev_a, ok = _seg(4.5, UserCommand(target_height=STAND_HEIGHT, request_four_feet=True), 0.0, prev_a)
    if not ok:
      return None

  elif scenario == "kneel_to_four":
    # 50% full descent from upright kneel, 50% RSI mid-descent
    if rng.random() < 0.5:
      ctrl0 = runner.reset(scenario="kneel", enable_dr=use_dr)
      for _ in range(10):
        ctrl0 = runner.step(UserCommand(target_height=STAND_HEIGHT), dt=POLICY_DT)
      if not runner.is_healthy():
        return None
      prev_a = encode_control(ctrl0)
      rem_s = 27.5
      first = UserCommand(target_height=STAND_HEIGHT, request_four_feet=True)
    else:
      ctrl0 = runner.reset(scenario="e4_phase", enable_dr=use_dr)
      for _ in range(5):
        ctrl0 = runner.step(UserCommand(target_height=STAND_HEIGHT), dt=POLICY_DT)
      if not runner.is_healthy():
        return None
      prev_a = encode_control(ctrl0)
      rem_s = max(3.0, runner.fsm.phase / 0.60 + 2.5)
      first = UserCommand(target_height=STAND_HEIGHT)

    prev_a, ok = _seg(rem_s, first, 0.0, prev_a)
    if not ok:
      return None
    # Post-landing E4 -> E2 drive handoff
    drv_cmd, _ = _sample_drive_cmd(rng, STAND_HEIGHT)
    prev_a, ok = _seg(2.5, drv_cmd, 0.0, prev_a)
    if not ok:
      return None

  else: # full_routine: prone -> stand -> drive -> stop -> kneel -> roll -> return -> drive -> prone
    ctrl0 = runner.reset(scenario="prone", enable_dr=use_dr)
    prev_a = encode_control(ctrl0)
    plan = [
      (2.5, UserCommand(target_height=STAND_HEIGHT, height_input=True), 0.0),
      (2.2, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.70), 0.0),
      (1.8, UserCommand(target_height=0.35, forward_vel=0.45, yaw_rate=float(rng.choice([-1.0, 1.0]))), 0.0),
      (1.5, UserCommand(target_height=STAND_HEIGHT, stop_input=True), 0.0),
      (18.0, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), 1.0),
      (2.2, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.30), 1.0),
      (2.2, UserCommand(target_height=STAND_HEIGHT, forward_vel=-0.30), 1.0),
      (28.0, UserCommand(target_height=STAND_HEIGHT, request_four_feet=True), 0.0),
      (2.2, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.60), 0.0),
      (1.4, UserCommand(target_height=STAND_HEIGHT, stop_input=True), 0.0),
      (2.8, UserCommand(target_height=PRONE_HEIGHT, height_input=True), 0.0),
    ]
    for dur_s, cmd, posture in plan:
      prev_a, ok = _seg(dur_s, cmd, posture, prev_a)
      if not ok:
        return None

  if len(buf["action"]) == 0:
    return None

  return {
    "proprio": np.asarray(buf["proprio"], dtype=np.float32),
    "proprio_clean": np.asarray(buf["proprio_clean"], dtype=np.float32),
    "user_cmd": np.asarray(buf["user_cmd"], dtype=np.float32),
    "prev_action": np.asarray(buf["prev_action"], dtype=np.float32),
    "action": np.asarray(buf["action"], dtype=np.float32),
    "expert_id": np.asarray(buf["expert_id"], dtype=np.uint8),
    "scenario_id": np.full(len(buf["action"]), scenario_idx, dtype=np.uint8),
  }


##
# Parallel worker entry point
##

def _worker_collect(args: tuple[int, list[int], float, int]) -> tuple[list[dict[str, np.ndarray]], int]:
  """Collect a shard of episodes inside one CPU process."""
  worker_id, scenario_indices, dr_prob, base_seed = args
  torch.set_num_threads(1)
  seed = base_seed + worker_id * 10007
  rng = np.random.default_rng(seed)
  runner = HeadlessRunner(mode="a1", enable_dr=True, seed=seed, device="cpu")

  episodes: list[dict[str, np.ndarray]] = []
  dropped = 0
  for sc_idx in scenario_indices:
    ep = _run_episode(runner, sc_idx, rng, dr_prob=dr_prob)
    if ep is None:
      dropped += 1
    else:
      episodes.append(ep)
  return episodes, dropped


def collect_dataset(
  num_episodes: int = 160,
  workers: int | None = None,
  dr_prob: float = 0.75,
  seed: int = 42,
  output: Path = DEFAULT_OUTPUT,
) -> Path:
  """Collect multi-scenario A1 trajectories in parallel and save compressed .npz."""
  t0 = time.perf_counter()
  if workers is None:
    workers = max(1, min(12, (os.cpu_count() or 4) // 2))

  rng = np.random.default_rng(seed)
  # Deterministic balanced scenario list shuffled across workers.
  counts = np.round(SCENARIO_WEIGHTS * num_episodes).astype(int)
  counts[1] += num_episodes - int(counts.sum())
  plan: list[int] = []
  for sc_idx, cnt in enumerate(counts):
    plan.extend([sc_idx] * int(cnt))
  rng.shuffle(plan)

  shards = [plan[i::workers] for i in range(workers)]
  tasks = [(wid, shard, dr_prob, seed) for wid, shard in enumerate(shards) if shard]

  print(
    f"[COLLECT] Starting A1 data collection: {num_episodes} episodes, "
    f"{len(tasks)} CPU workers, dr_prob={dr_prob:.2f}..."
  )

  all_eps: list[dict[str, np.ndarray]] = []
  total_dropped = 0
  if len(tasks) == 1:
    eps, drop = _worker_collect(tasks[0])
    all_eps.extend(eps)
    total_dropped += drop
  else:
    with ProcessPoolExecutor(
      max_workers=len(tasks), mp_context=mp.get_context("spawn")
    ) as pool:
      for eps, drop in pool.map(_worker_collect, tasks):
        all_eps.extend(eps)
        total_dropped += drop

  if not all_eps:
    raise RuntimeError("No valid episodes were collected!")

  # Concatenate episodes with explicit episode_id boundaries (for clean history windows).
  ep_ids = np.concatenate(
    [np.full(len(ep["action"]), idx, dtype=np.int32) for idx, ep in enumerate(all_eps)]
  )
  merged = {
    key: np.concatenate([ep[key] for ep in all_eps], axis=0)
    for key in ("proprio", "proprio_clean", "user_cmd", "prev_action", "action", "expert_id", "scenario_id")
  }
  merged["episode_id"] = ep_ids

  output.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(output, **merged)

  n_steps = len(ep_ids)
  sim_min = n_steps * POLICY_DT / 60.0
  wall_s = time.perf_counter() - t0
  size_mb = output.stat().st_size / (1024 * 1024)

  print(f"[DONE] Saved {output} ({size_mb:.1f} MB) in {wall_s:.1f}s wall time")
  print(
    f"  episodes={len(all_eps)} kept / {total_dropped} dropped | "
    f"transitions={n_steps:,} ({sim_min:.1f} sim min @ 50 Hz)"
  )
  print("  Expert sample share:")
  for eid, code in EXPERT_TO_INT.items():
    cnt = int((merged["expert_id"] == code).sum())
    print(f"    {eid.name:<18s}: {cnt:7,} ({100.0 * cnt / n_steps:5.1f}%)")
  print("  Scenario sample share:")
  for sc_idx, sc_name in enumerate(SCENARIOS):
    cnt = int((merged["scenario_id"] == sc_idx).sum())
    print(f"    {sc_name:<20s}: {cnt:7,} ({100.0 * cnt / n_steps:5.1f}%)")
  return output


if __name__ == "__main__":
  parser = argparse.ArgumentParser(
    description="Collect randomized multi-scenario A1 trajectories for Stage 1 BC."
  )
  parser.add_argument("--episodes", type=int, default=160, help="Total episodes to collect.")
  parser.add_argument("--workers", type=int, default=None, help="Parallel CPU workers.")
  parser.add_argument("--dr-prob", type=float, default=0.75, help="Fraction of episodes with DR.")
  parser.add_argument("--seed", type=int, default=42, help="Random seed.")
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output .npz path.")
  args = parser.parse_args()
  collect_dataset(
    num_episodes=args.episodes,
    workers=args.workers,
    dr_prob=args.dr_prob,
    seed=args.seed,
    output=args.output,
  )
