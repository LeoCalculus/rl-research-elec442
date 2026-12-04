"""Stage 2 On-Policy DAgger trainer for P2 single-policy distillation (Method B).

Warm-starts from Stage 1 Offline BC (student_bc_best.pt), rolls out the Student policy
in parallel headless MuJoCo workers across all 6 scenarios (with shared noise_cfg DR),
queries the State-Aligned A1 Teacher on every visited state to compute exact recovery
labels (Teacher - Student), aggregates into a GPU replay buffer, and evaluates true
closed-loop physics performance on 6 benchmark tasks every round.

Zero GUI / GLFW imports — runs cleanly on headless Vast.ai Linux GPU servers.

Usage (Vast.ai recommended):
  python -m p2_rl.distillation.mlp.train_dagger --rounds 25 --episodes-per-round 64 --workers 16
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
import torch.nn as nn

from p2_rl.distillation.codec import (
  ACTION_DIM,
  CONT_ACTION_DIM,
  build_student_obs,
  decode_control,
  encode_control,
  encode_user_cmd,
)
from p2_rl.distillation.collect_data import DEFAULT_OUTPUT, SCENARIOS, _sample_drive_cmd
from p2_rl.distillation.teacher_align import AlignedA1Teacher
from p2_rl.p2.p2_constants import PRONE_HEIGHT, STAND_HEIGHT
from p2_rl.statemachine.a0_fsm import PostureMode, UserCommand
from p2_rl.statemachine.a1_fsm import KNEEL_DRIVE_MAX_SPEED
from p2_rl.statemachine.experts import ExpertId
from p2_rl.statemachine.headless import HeadlessRunner
from p2_rl.statemachine.p2_plant import P2Plant, POLICY_DT, PROPRIO_DIM

from .dataset import load_train_val_datasets
from .model import StudentMlpCfg, StudentMlpPolicy
from .train_bc import CHECKPOINT_DIR, CHANNEL_WEIGHTS, _materialize_tensors, compute_bc_loss


##
# DAgger scenario weights: extra emphasis on long-horizon E3 / E4 and transitions
##

DAGGER_SCENARIO_WEIGHTS = np.array([0.10, 0.16, 0.26, 0.12, 0.26, 0.10], dtype=np.float64)
DAGGER_SCENARIO_WEIGHTS /= DAGGER_SCENARIO_WEIGHTS.sum()


##
# Single-episode on-policy rollout worker (Student acts, AlignedA1Teacher labels)
##

def _is_dagger_healthy(
  plant: P2Plant, active_expert: ExpertId, max_roll_deg: float = 22.0
) -> bool:
  """Check physical stability using the shadow Teacher's true active expert."""
  if np.isnan(plant.data.qpos).any() or np.isnan(plant.data.qvel).any():
    return False
  if abs(plant.roll_deg) > max_roll_deg:
    return False
  if plant.base_height < 0.11:
    return False
  if active_expert in (ExpertId.E1_PRONE_STAND, ExpertId.E2_LOCOMOTION):
    if plant.tilt_deg > 28.0:
      return False
  elif plant.tilt_deg > 130.0:
    return False
  return True


def _run_dagger_segment(
  runner: HeadlessRunner,
  teacher: AlignedA1Teacher,
  student: StudentMlpPolicy,
  prop_hist: np.ndarray,
  steps: int,
  cmd: UserCommand,
  target_posture: float,
  beta: float,
  noisy_student: bool,
  rng: np.random.Generator,
  out_obs: list[np.ndarray],
  out_act: list[np.ndarray],
) -> tuple[bool, float]:
  """Roll out one command segment; record (student_obs, teacher_21D_label) pairs."""
  err_sum = 0.0
  n_rec = 0
  H = len(prop_hist)

  for i in range(steps):
    step_cmd = (
      cmd
      if i == 0
      else UserCommand(
        target_height=cmd.target_height,
        forward_vel=cmd.forward_vel,
        yaw_rate=cmd.yaw_rate,
      )
    )

    # 1. Build Student observation from noisy proprioception history + 5D user command.
    prop_stu = runner.read_student_proprio(noisy=noisy_student)
    if H > 1:
      prop_hist[:-1] = prop_hist[1:]
    prop_hist[-1] = prop_stu
    u_cmd_5 = encode_user_cmd(
      target_height=step_cmd.target_height,
      forward_vel=step_cmd.forward_vel,
      yaw_rate=step_cmd.yaw_rate,
      target_posture=target_posture,
    )
    obs = build_student_obs(prop_hist, u_cmd_5)

    # 2. Query Student AND State-Aligned A1 Teacher at the exact current physical state.
    stu_act = student.act_deterministic(obs)
    tea_ctrl, tea_expert = teacher.label(step_cmd, dt=POLICY_DT)
    tea_act = encode_control(tea_ctrl)

    # Record Teacher label BEFORE stepping physics (exact s_t -> a*_t supervision).
    out_obs.append(obs)
    out_act.append(tea_act)
    err_sum += float(np.mean((stu_act[:CONT_ACTION_DIM] - tea_act[:CONT_ACTION_DIM]) ** 2))
    n_rec += 1

    # 3. Execute Teacher with prob beta, else Student on-policy!
    if beta > 0.0 and rng.random() < beta:
      exec_ctrl = tea_ctrl
    else:
      exec_ctrl = decode_control(stu_act, current_fold_pos=runner.plant.fold_pos, brake_is_logit=False)
    runner.plant.step_50hz(exec_ctrl)

    # Stop early on severe fall so we keep pre-fall recovery labels without upside-down noise.
    if not _is_dagger_healthy(runner.plant, tea_expert, max_roll_deg=22.0):
      return False, err_sum / max(n_rec, 1)

  return True, err_sum / max(n_rec, 1)


def _dagger_episode(
  runner: HeadlessRunner,
  teacher: AlignedA1Teacher,
  student: StudentMlpPolicy,
  scenario_idx: int,
  beta: float,
  dr_prob: float,
  rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, bool, float]:
  """Execute one on-policy DAgger episode and return (obs[T, D], tea_act[T, 21], survived, mse)."""
  scenario = SCENARIOS[scenario_idx]
  use_dr = bool(rng.random() < dr_prob)
  H = student.cfg.history_len
  prop_hist = np.zeros((H, PROPRIO_DIM), dtype=np.float32)

  def _init_scenario(sc_name: str, phase: float | None = None) -> None:
    runner.reset(scenario=sc_name, phase=phase, enable_dr=use_dr)
    # Brief unrecorded contact settle for airborne RSI spawns (kneel / mid-transform).
    if sc_name == "kneel":
      for _ in range(10):
        runner.step(UserCommand(target_height=STAND_HEIGHT), dt=POLICY_DT)
    elif sc_name in ("e3_phase", "e4_phase"):
      for _ in range(5):
        runner.step(UserCommand(target_height=STAND_HEIGHT), dt=POLICY_DT)
    # Mirror settled runner.fsm state into the shadow AlignedA1Teacher.
    teacher.sync_to_scenario(
      active=runner.fsm.active_expert,
      posture=runner.fsm.posture,
      phase=runner.fsm.phase,
      braked=runner.plant.braked,
    )
    prop0 = runner.read_student_proprio(noisy=use_dr)
    prop_hist[:] = prop0[None, :]

  out_obs: list[np.ndarray] = []
  out_act: list[np.ndarray] = []
  seg_mses: list[float] = []

  def _seg(dur_s: float, cmd: UserCommand, posture: float) -> bool:
    ok, mse = _run_dagger_segment(
      runner,
      teacher,
      student,
      prop_hist,
      int(round(dur_s / POLICY_DT)),
      cmd,
      posture,
      beta,
      use_dr,
      rng,
      out_obs,
      out_act,
    )
    seg_mses.append(mse)
    return ok

  survived = True
  if scenario == "prone_stand":
    _init_scenario("prone")
    branch = int(rng.choice(3, p=[0.40, 0.30, 0.30]))
    if branch == 0:
      for h_tgt in (float(rng.uniform(0.28, STAND_HEIGHT)), STAND_HEIGHT, PRONE_HEIGHT):
        if not _seg(2.4, UserCommand(target_height=h_tgt, height_input=True), 0.0):
          survived = False
          break
    elif branch == 1:
      drv_cmd, h = _sample_drive_cmd(rng, 0.32)
      if abs(drv_cmd.forward_vel) < 1e-4 and abs(drv_cmd.yaw_rate) < 1e-4:
        drv_cmd.forward_vel = 0.70
      survived = _seg(3.2, drv_cmd, 0.0) and _seg(1.4, UserCommand(target_height=h, stop_input=True), 0.0)
    else:
      # Direct V from prone (teaches A1 stand-first guard -> full E3 kneel!)
      survived = _seg(19.0, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), 1.0)

  elif scenario == "locomotion":
    _init_scenario("drive")
    cur_h = STAND_HEIGHT
    for _ in range(int(rng.integers(3, 6))):
      cmd, cur_h = _sample_drive_cmd(rng, cur_h)
      if not _seg(float(rng.uniform(1.6, 2.4)), cmd, 0.0):
        survived = False
        break
    if survived and rng.random() < 0.45:
      # Mid-move kneel request (E2 brake + rise 0.45 -> E3)
      survived = _seg(6.0, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), 1.0)

  elif scenario == "four_to_kneel":
    if rng.random() < 0.65:
      _init_scenario("stand")
      survived = _seg(17.5, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), 1.0)
    else:
      _init_scenario("e3_phase")
      rem_s = max(3.0, (teacher.fsm.kneel_ref.duration - teacher.fsm.phase) + 2.5)
      survived = _seg(rem_s, UserCommand(target_height=STAND_HEIGHT), 1.0)

  elif scenario == "kneel_drive_recover":
    _init_scenario("kneel")
    for _ in range(3):
      v = float(rng.choice([-1.0, 0.0, 1.0]) * rng.uniform(0.18, KNEEL_DRIVE_MAX_SPEED))
      if not _seg(2.2, UserCommand(target_height=STAND_HEIGHT, forward_vel=v), 1.0):
        survived = False
        break
    if survived:
      survived = _seg(5.0, UserCommand(target_height=STAND_HEIGHT, request_four_feet=True), 0.0)

  elif scenario == "kneel_to_four":
    if rng.random() < 0.65:
      _init_scenario("kneel")
      survived = _seg(27.5, UserCommand(target_height=STAND_HEIGHT, request_four_feet=True), 0.0)
    else:
      _init_scenario("e4_phase")
      rem_s = max(3.5, teacher.fsm.phase / 0.60 + 2.5)
      survived = _seg(rem_s, UserCommand(target_height=STAND_HEIGHT), 0.0)
    if survived:
      drv_cmd, _ = _sample_drive_cmd(rng, STAND_HEIGHT)
      survived = _seg(2.2, drv_cmd, 0.0)

  else: # full_routine
    _init_scenario("prone")
    plan = [
      (2.4, UserCommand(target_height=STAND_HEIGHT, height_input=True), 0.0),
      (2.2, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.75), 0.0),
      (1.4, UserCommand(target_height=STAND_HEIGHT, stop_input=True), 0.0),
      (17.5, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), 1.0),
      (2.2, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.30), 1.0),
      (27.5, UserCommand(target_height=STAND_HEIGHT, request_four_feet=True), 0.0),
      (2.0, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.60), 0.0),
    ]
    for dur_s, cmd, posture in plan:
      # A1 finishes the kneel before it honours H. The Student cannot see that pending
      # request, so "H while still kneeling up" would label one pose with two opposite
      # motions (keep going up here, go down in E4). Stop here if the kneel is not done.
      if cmd.request_four_feet and not teacher.kneel_locked:
        survived = False
        break
      if not _seg(dur_s, cmd, posture):
        survived = False
        break

  if not out_obs:
    return (
      np.zeros((0, student.cfg.obs_dim), dtype=np.float32),
      np.zeros((0, ACTION_DIM), dtype=np.float32),
      False,
      0.0,
    )
  return (
    np.asarray(out_obs, dtype=np.float32),
    np.asarray(out_act, dtype=np.float32),
    survived,
    float(np.mean(seg_mses)) if seg_mses else 0.0,
  )


# Persistent per-worker MuJoCo + Teacher cache (avoids reloading 4 experts every round)
_WORKER_RUNNER: HeadlessRunner | None = None
_WORKER_TEACHER: AlignedA1Teacher | None = None


def _init_dagger_worker(base_seed: int) -> None:
  """Initialize one CPU MuJoCo plant + shared ExpertBank once per worker process."""
  global _WORKER_RUNNER, _WORKER_TEACHER
  os.environ.setdefault("OMP_NUM_THREADS", "1")
  torch.set_num_threads(1)
  pid_seed = base_seed + (os.getpid() % 100000)
  _WORKER_RUNNER = HeadlessRunner(mode="a1", enable_dr=True, seed=pid_seed, device="cpu")
  _WORKER_TEACHER = AlignedA1Teacher(
    plant=_WORKER_RUNNER.plant, experts=_WORKER_RUNNER.experts, device="cpu"
  )


def _worker_rollout(
  args: tuple[int, list[int], dict, dict, float, float, int]
) -> tuple[np.ndarray, np.ndarray, int, int, float]:
  """Run a shard of on-policy DAgger episodes inside a persistent CPU worker."""
  global _WORKER_RUNNER, _WORKER_TEACHER
  wid, sc_list, cfg_dict, state_dict, beta, dr_prob, seed = args
  rng = np.random.default_rng(seed + wid * 10007)

  if _WORKER_RUNNER is None or _WORKER_TEACHER is None:
    _init_dagger_worker(seed + wid * 10007)
  runner = _WORKER_RUNNER
  teacher = _WORKER_TEACHER
  assert runner is not None and teacher is not None
  runner.rng = np.random.default_rng(seed + wid * 10007 + 1)

  # Load latest Student weights on CPU for fast single-robot rollout.
  cfg_copy = dict(cfg_dict)
  cfg_copy["hidden_dims"] = tuple(cfg_copy["hidden_dims"])
  student = StudentMlpPolicy(StudentMlpCfg(**cfg_copy))
  student.load_state_dict(state_dict)
  student.eval()

  obs_list: list[np.ndarray] = []
  act_list: list[np.ndarray] = []
  n_ok = 0
  mses: list[float] = []
  for sc_idx in sc_list:
    ep_obs, ep_act, survived, mse = _dagger_episode(
      runner, teacher, student, sc_idx, beta=beta, dr_prob=dr_prob, rng=rng
    )
    if len(ep_obs) > 0:
      obs_list.append(ep_obs)
      act_list.append(ep_act)
      mses.append(mse)
    if survived:
      n_ok += 1

  if not obs_list:
    return (
      np.zeros((0, student.cfg.obs_dim), dtype=np.float32),
      np.zeros((0, ACTION_DIM), dtype=np.float32),
      0,
      len(sc_list),
      0.0,
    )
  return (
    np.concatenate(obs_list, axis=0),
    np.concatenate(act_list, axis=0),
    n_ok,
    len(sc_list),
    float(np.mean(mses)),
  )


##
# Automated 6-task closed-loop physics evaluator (selects true best .pt!)
##

def evaluate_closed_loop(
  model: StudentMlpPolicy,
  runner: HeadlessRunner | None = None,
) -> tuple[int, float, dict[str, bool]]:
  """Evaluate Student closed-loop (zero FSM/phase) across all 6 core skills & guards."""
  cpu_model = StudentMlpPolicy(model.cfg)
  cpu_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
  cpu_model.eval()

  if runner is None:
    runner = HeadlessRunner(mode="a1", enable_dr=False, seed=0, device="cpu")
  # Re-seed evaluator every call so every round is scored on identical initial poses.
  runner.rng = np.random.default_rng(0)
  plant = runner.plant
  H = cpu_model.cfg.history_len
  prop_hist = np.zeros((H, PROPRIO_DIM), dtype=np.float32)

  def _sync(target_posture: float) -> float:
    prop_hist[:] = plant.read_proprio()[None, :]
    return target_posture

  def _run(dur_s: float, cmd: UserCommand, posture: float) -> tuple[float, float]:
    max_roll = 0.0
    travel_fwd = 0.0
    for i in range(int(round(dur_s / POLICY_DT))):
      step_cmd = cmd if i == 0 else UserCommand(
        target_height=cmd.target_height, forward_vel=cmd.forward_vel, yaw_rate=cmd.yaw_rate
      )
      if H > 1:
        prop_hist[:-1] = prop_hist[1:]
      prop_hist[-1] = plant.read_proprio()
      u5 = encode_user_cmd(step_cmd.target_height, step_cmd.forward_vel, step_cmd.yaw_rate, posture)
      act = cpu_model.act_deterministic(build_student_obs(prop_hist, u5))
      ctrl = decode_control(act, current_fold_pos=plant.fold_pos, brake_is_logit=False)
      plant.step_50hz(ctrl)
      max_roll = max(max_roll, abs(plant.roll_deg))
      travel_fwd += plant.forward_speed * POLICY_DT
    return max_roll, travel_fwd

  results: dict[str, bool] = {}
  rolls: list[float] = []

  # 1. E1 prone -> stand
  runner.reset("prone")
  p = _sync(0.0)
  r1, _ = _run(2.8, UserCommand(target_height=STAND_HEIGHT, height_input=True), p)
  results["E1_stand"] = bool(plant.base_height > 0.41 and plant.tilt_deg < 6.0 and r1 < 3.0)
  rolls.append(r1)

  # 2. E2 drive +0.80 -> stop (independent reset from stand)
  runner.reset("stand")
  _sync(0.0)
  r2a, _ = _run(2.2, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.80), 0.0)
  v_drv = plant.forward_speed
  r2b, _ = _run(1.5, UserCommand(target_height=STAND_HEIGHT, stop_input=True), 0.0)
  r2 = max(r2a, r2b)
  results["E2_drive"] = bool(v_drv > 0.55 and abs(plant.forward_speed) < 0.12 and r2 < 4.0)
  rolls.append(r2)

  # 3. E3 full kneel from stand (V)
  runner.reset("stand")
  _sync(1.0)
  r3, _ = _run(17.5, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), 1.0)
  results["E3_kneel"] = bool(
    plant.base_height > 0.78 and plant.tilt_deg > 85.0 and plant.braked and r3 < 8.0
  )
  rolls.append(r3)

  # 4. E3 upright W/S rolling (settled upright kneel, yaw-invariant heading travel)
  runner.reset("kneel")
  for _ in range(10):
    runner.step(UserCommand(target_height=STAND_HEIGHT), dt=POLICY_DT)
  _sync(1.0)
  r4a, dx_fwd = _run(2.2, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.35), 1.0)
  r4b, dx_rev = _run(3.0, UserCommand(target_height=STAND_HEIGHT, forward_vel=-0.35), 1.0)
  r4 = max(r4a, r4b)
  results["E3_roll"] = bool(
    dx_fwd > 0.30 and dx_rev < -0.20 and plant.base_height > 0.78 and r4 < 5.0
  )
  rolls.append(r4)

  # 5. E4 full return from upright kneel (H)
  runner.reset("kneel")
  for _ in range(10):
    runner.step(UserCommand(target_height=STAND_HEIGHT), dt=POLICY_DT)
  _sync(0.0)
  r5, _ = _run(27.5, UserCommand(target_height=STAND_HEIGHT, request_four_feet=True), 0.0)
  results["E4_return"] = bool(
    0.38 < plant.base_height < 0.50 and plant.tilt_deg < 10.0 and plant.braked and r5 < 8.0
  )
  rolls.append(r5)

  # 6. Guard: prone + direct V (stand up first, then kneel!)
  runner.reset("prone")
  _sync(1.0)
  r6, _ = _run(20.0, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), 1.0)
  results["Guard_V"] = bool(
    plant.base_height > 0.78 and plant.tilt_deg > 85.0 and plant.braked and r6 < 8.0
  )
  rolls.append(r6)

  passed = sum(int(v) for v in results.values())
  mean_roll = float(np.mean(rolls))
  return passed, mean_roll, results


##
# Main Stage 2 On-Policy DAgger loop
##

def train_dagger(
  init_ckpt: Path | None = None,
  anchor_data: Path = DEFAULT_OUTPUT,
  output_dir: Path = CHECKPOINT_DIR,
  rounds: int = 25,
  episodes_per_round: int = 64,
  workers: int | None = None,
  beta_rounds: int = 5,
  beta_start: float = 0.50,
  dr_prob: float = 0.75,
  max_buffer: int = 600_000,
  updates_per_round: int = 400,
  batch_size: int = 2048,
  lr: float = 3e-4,
  anchor_ratio: float = 0.30,
  seed: int = 42,
  device_str: str | None = None,
) -> Path:
  torch.manual_seed(seed)
  np.random.seed(seed)
  device = torch.device(device_str or ("cuda:0" if torch.cuda.is_available() else "cpu"))
  if workers is None:
    workers = max(1, min(16, (os.cpu_count() or 4) // 2))

  if init_ckpt is None:
    search_cands = (
      output_dir / "student_bc_best.pt",
      output_dir / "student_bc_last.pt",
      CHECKPOINT_DIR / "student_bc_best.pt",
      CHECKPOINT_DIR / "student_bc_last.pt",
    )
    init_ckpt = next((p for p in search_cands if p.exists()), CHECKPOINT_DIR / "student_bc_best.pt")
  if not init_ckpt.exists():
    raise FileNotFoundError(
      f"Stage 1 BC checkpoint not found at {init_ckpt}. Run train_bc.py first."
    )

  model, init_meta = StudentMlpPolicy.load_checkpoint(init_ckpt, device=device)
  obs_dim = model.cfg.obs_dim
  history_len = model.cfg.history_len

  # Load Stage 1 offline dataset as GPU-resident anchor buffer (prevents skill forgetting).
  train_ds, _, _, _ = load_train_val_datasets(
    anchor_data, history_len=history_len, val_fraction=0.05, skip_stall=True, seed=seed
  )
  anc_obs, anc_cont, anc_brk, _ = _materialize_tensors(train_ds, device)
  n_anc = len(anc_obs)

  # Pre-allocate GPU FIFO ring buffer for fresh on-policy DAgger transitions.
  dag_obs = torch.empty((max_buffer, obs_dim), dtype=torch.float32, device=device)
  dag_cont = torch.empty((max_buffer, CONT_ACTION_DIM), dtype=torch.float32, device=device)
  dag_brk = torch.empty((max_buffer, 1), dtype=torch.float32, device=device)
  dag_size = 0
  dag_ptr = 0

  w_ch = torch.from_numpy(CHANNEL_WEIGHTS).to(device)
  bce = nn.BCEWithLogitsLoss()
  optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=max(rounds, 1), eta_min=lr * 0.1
  )

  best_path = output_dir / "student_dagger_best.pt"
  last_path = output_dir / "student_dagger_last.pt"
  best_score = (-1, -1e9) # (passed_tasks, -mean_roll)

  print(
    f"[STAGE 2 DAGGER] device={device} | init={init_ckpt.name} | obs_dim={obs_dim} (H={history_len}) "
    f"| rounds={rounds} x {episodes_per_round} eps | workers={workers} | anchor={n_anc:,}",
    flush=True,
  )

  # Reuse a single deterministic CPU evaluator across all rounds (avoids reloading MuJoCo).
  eval_runner = HeadlessRunner(mode="a1", enable_dr=False, seed=0, device="cpu")

  # Baseline closed-loop evaluation before round 1.
  p0, r0, res0 = evaluate_closed_loop(model, runner=eval_runner)
  print(f"  [Init BC Eval] passed={p0}/6 mean_roll={r0:.2f}deg | {res0}", flush=True)

  t_all = time.perf_counter()
  rng = np.random.default_rng(seed)

  # Single persistent spawn worker pool across all rounds (safe with CUDA on Linux Vast.ai!).
  pool: ProcessPoolExecutor | None = None
  if workers > 1:
    pool = ProcessPoolExecutor(
      max_workers=workers,
      mp_context=mp.get_context("spawn"),
      initializer=_init_dagger_worker,
      initargs=(seed,),
    )

  try:
    for rd in range(1, rounds + 1):
      t_rd = time.perf_counter()
      if rd <= beta_rounds and beta_rounds > 0:
        beta = beta_start * max(0.0, 1.0 - (rd - 1) / beta_rounds)
      else:
        beta = 0.0

      # Build balanced scenario list for this round and dispatch across CPU workers.
      counts = np.round(DAGGER_SCENARIO_WEIGHTS * episodes_per_round).astype(int)
      counts[2] += episodes_per_round - int(counts.sum())
      plan: list[int] = []
      for sc_idx, cnt in enumerate(counts):
        plan.extend([sc_idx] * int(cnt))
      rng.shuffle(plan)

      cfg_dict = {
        "history_len": model.cfg.history_len,
        "hidden_dims": list(model.cfg.hidden_dims),
        "activation": model.cfg.activation,
        "init_std": model.cfg.init_std,
        "min_std": model.cfg.min_std,
      }
      cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
      shards = [plan[i::workers] for i in range(workers)]
      tasks = [
        (wid, shard, cfg_dict, cpu_sd, beta, dr_prob, seed + rd * 100_000)
        for wid, shard in enumerate(shards)
        if shard
      ]

      new_obs_list: list[np.ndarray] = []
      new_act_list: list[np.ndarray] = []
      tot_ok, tot_eps = 0, 0
      roll_mses: list[float] = []
      if pool is None or len(tasks) == 1:
        o, a, ok, tot, m = _worker_rollout(tasks[0])
        if len(o) > 0:
          new_obs_list.append(o)
          new_act_list.append(a)
          roll_mses.append(m)
        tot_ok += ok
        tot_eps += tot
      else:
        for o, a, ok, tot, m in pool.map(_worker_rollout, tasks):
          if len(o) > 0:
            new_obs_list.append(o)
            new_act_list.append(a)
            roll_mses.append(m)
          tot_ok += ok
          tot_eps += tot

      new_obs = np.concatenate(new_obs_list, axis=0)
      new_act = np.concatenate(new_act_list, axis=0)
      n_new = len(new_obs)

      # Insert new on-policy (obs, teacher_action) transitions into GPU FIFO ring buffer.
      obs_t = torch.from_numpy(new_obs).to(device)
      cont_t = torch.from_numpy(new_act[:, :CONT_ACTION_DIM].copy()).to(device)
      brk_t = torch.from_numpy(new_act[:, CONT_ACTION_DIM:].copy()).to(device)
      if n_new >= max_buffer:
        dag_obs.copy_(obs_t[-max_buffer:])
        dag_cont.copy_(cont_t[-max_buffer:])
        dag_brk.copy_(brk_t[-max_buffer:])
        dag_size = max_buffer
        dag_ptr = 0
      else:
        end_ptr = dag_ptr + n_new
        if end_ptr <= max_buffer:
          dag_obs[dag_ptr:end_ptr] = obs_t
          dag_cont[dag_ptr:end_ptr] = cont_t
          dag_brk[dag_ptr:end_ptr] = brk_t
        else:
          first = max_buffer - dag_ptr
          dag_obs[dag_ptr:] = obs_t[:first]
          dag_cont[dag_ptr:] = cont_t[:first]
          dag_brk[dag_ptr:] = brk_t[:first]
          rem = n_new - first
          dag_obs[:rem] = obs_t[first:]
          dag_cont[:rem] = cont_t[first:]
          dag_brk[:rem] = brk_t[first:]
        dag_ptr = end_ptr % max_buffer
        dag_size = min(max_buffer, dag_size + n_new)

      # GPU supervised update minimizing (Teacher - Student) loss on mixed DAgger + anchor batches.
      # Ramp DAgger minibatch share smoothly as the ring buffer fills so Round 1 never overfits.
      model.train()
      dag_frac = min(1.0 - anchor_ratio, max(0.30, dag_size / (dag_size + 40_000.0)))
      n_b_dag = int(round(batch_size * dag_frac))
      n_b_anc = batch_size - n_b_dag
      loss_sum = 0.0
      for _ in range(updates_per_round):
        d_idx = torch.randint(0, dag_size, (n_b_dag,), device=device)
        a_idx = torch.randint(0, n_anc, (n_b_anc,), device=device)
        b_obs = torch.cat([dag_obs[d_idx], anc_obs[a_idx]], dim=0)
        b_cont = torch.cat([dag_cont[d_idx], anc_cont[a_idx]], dim=0)
        b_brk = torch.cat([dag_brk[d_idx], anc_brk[a_idx]], dim=0)

        optimizer.zero_grad(set_to_none=True)
        c_pred, b_logit = model(b_obs)
        loss, cont_loss, _ = compute_bc_loss(c_pred, b_logit, b_cont, b_brk, w_ch, bce)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        loss_sum += float(cont_loss.item())
      scheduler.step()

      # True closed-loop evaluation across all 6 core skills & guards.
      passed, mean_roll, res = evaluate_closed_loop(model, runner=eval_runner)
      score = (passed, -mean_roll)
      improved = score > best_score
      meta = {
        "stage": "dagger",
        "round": rd,
        "passed": passed,
        "mean_roll": mean_roll,
        "tasks": res,
        "dagger_buf": dag_size,
      }
      if improved:
        best_score = score
        model.save_checkpoint(best_path, meta=meta)
      model.save_checkpoint(last_path, meta=meta)

      mark = "*" if improved else " "
      ok_tags = " ".join(k for k, v in res.items() if v)
      print(
        f"  rd {rd:2d}/{rounds} {mark} | beta={beta:.2f} | surv={tot_ok:2d}/{tot_eps:2d} "
        f"| +{n_new:6,} (buf={dag_size:7,}) | tea_stu_mse={np.mean(roll_mses):.4f} "
        f"upd_cont={loss_sum/updates_per_round:.5f} | EVAL {passed}/6 roll={mean_roll:5.2f}deg "
        f"[{ok_tags}] ({time.perf_counter()-t_rd:.1f}s)",
        flush=True,
      )
  finally:
    if pool is not None:
      pool.shutdown(wait=True)

  print(
    f"[DONE] Stage 2 DAgger finished in {time.perf_counter()-t_all:.1f}s | "
    f"best={best_path} (passed={best_score[0]}/6, roll={-best_score[1]:.2f}deg)"
  )
  return best_path


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Stage 2 On-Policy DAgger for P2 Student MLP.")
  parser.add_argument("--init-ckpt", type=Path, default=None)
  parser.add_argument("--anchor-data", type=Path, default=DEFAULT_OUTPUT)
  parser.add_argument("--output-dir", type=Path, default=CHECKPOINT_DIR)
  parser.add_argument("--rounds", type=int, default=25)
  parser.add_argument("--episodes-per-round", type=int, default=64)
  parser.add_argument("--workers", type=int, default=None)
  parser.add_argument("--beta-rounds", type=int, default=5)
  parser.add_argument("--beta-start", type=float, default=0.50)
  parser.add_argument("--dr-prob", type=float, default=0.75)
  parser.add_argument("--max-buffer", type=int, default=600_000)
  parser.add_argument("--updates-per-round", type=int, default=400)
  parser.add_argument("--batch-size", type=int, default=2048)
  parser.add_argument("--lr", type=float, default=3e-4)
  parser.add_argument("--anchor-ratio", type=float, default=0.30)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--device", type=str, default=None)
  args = parser.parse_args()
  train_dagger(
    init_ckpt=args.init_ckpt,
    anchor_data=args.anchor_data,
    output_dir=args.output_dir,
    rounds=args.rounds,
    episodes_per_round=args.episodes_per_round,
    workers=args.workers,
    beta_rounds=args.beta_rounds,
    beta_start=args.beta_start,
    dr_prob=args.dr_prob,
    max_buffer=args.max_buffer,
    updates_per_round=args.updates_per_round,
    batch_size=args.batch_size,
    lr=args.lr,
    anchor_ratio=args.anchor_ratio,
    seed=args.seed,
    device_str=args.device,
  )
