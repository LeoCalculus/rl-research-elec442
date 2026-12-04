"""Benchmark task definitions implementing ELEC 442 Slides 12 and 13.

  - Test 1 : Each skill alone (E1 stand, E2 drive, E3 kneel+roll, E4 return)
  - Test 2 : Skill handoffs + quantitative jolt at the switch (6 handoffs)
  - Test 3 : Full 9-stage routine, 5 mid-move command surprises, and 8-direction OOD pushes
"""

from __future__ import annotations

from typing import Any

from p2_rl.p2.p2_constants import PRONE_HEIGHT, STAND_HEIGHT
from p2_rl.statemachine.a0_fsm import UserCommand
from p2_rl.statemachine.a1_fsm import KNEEL_DRIVE_MAX_SPEED

from .harness import BenchRunner, PushPulse, SwitchJolt


##
# Task registries and calibrated OOD push specifications
##

METHODS = ("a0", "a1", "b")

TEST1_TASKS = (
  "T1_E1_stand",
  "T1_E2_drive",
  "T1_E3_kneel",
  "T1_E4_return",
)

TEST2_TASKS = (
  "T2_stand_to_drive",   # in-range E1 -> E2 at h=0.35 m (clean jolt comparison)
  "T2_drive_to_prone",   # E2 -> E1 drop to prone from driving
  "T2_prone_to_drive",   # hazardous E1 -> E2 direct drive from prone 0.185 m
  "T2_drive_to_kneel",   # hazardous E2 -> E3 kneel requested while driving
  "T2_prone_to_kneel",   # hazardous E1 -> E3 kneel requested from prone 0.185 m
  "T2_return_to_drive",  # in-range E4 -> E2 drive right after four-wheel landing
)

# Clean in-range handoffs where A0, A1, and B all switch legitimately (apples-to-apples jolt).
IN_RANGE_JOLT_TASKS = ("T2_stand_to_drive", "T2_return_to_drive")

TEST3_MIDMOVE_TASKS = (
  "T3_mid_drive_V",      # sudden V while driving + turning at 0.35 m
  "T3_mid_reverse",      # instant +0.80 -> -0.80 m/s reversal + height drop
  "T3_mid_roll_H",       # sudden H while rolling upright at +0.35 m/s
  "T3_mid_kneel_spam",   # blocked A/D + Down keys injected mid-kneel
  "T3_mid_stray_H",      # accidental stray H pressed while driving on four feet
)

PUSH_DIRECTIONS_DEG = (0, 45, 90, 135, 180, 225, 270, 315)
PUSH_REGIMES: dict[str, dict[str, Any]] = {
  "T3_push_stand": {
    "scenario": "stand",
    "cmd": UserCommand(target_height=STAND_HEIGHT, height_input=True),
    "allow_kneel": False,
    "force_n": 240.0,   # 36 N*s horizontal shove (0.15 s) on 25.5 kg robot
    "duration_s": 0.15,
    "onset_s": 0.60,
    "total_s": 3.50,
  },
  "T3_push_drive": {
    "scenario": "drive",
    "cmd": UserCommand(target_height=STAND_HEIGHT, forward_vel=0.70),
    "allow_kneel": False,
    "force_n": 240.0,   # 36 N*s horizontal shove while cruising at 0.70 m/s
    "duration_s": 0.15,
    "onset_s": 0.80,
    "total_s": 3.80,
  },
  "T3_push_kneel": {
    "scenario": "kneel",
    "cmd": UserCommand(target_height=STAND_HEIGHT),
    "allow_kneel": True,
    "force_n": 70.0,    # 10.5 N*s horizontal shove on 0.84 m upright kneel balance
    "duration_s": 0.15,
    "onset_s": 0.60,
    "total_s": 3.50,
  },
}


def _jolt_dict(j: SwitchJolt) -> dict[str, float]:
  return {
    "peak_leg_step_deg": j.peak_leg_step_deg,
    "peak_torque_step_nm": j.peak_torque_step_nm,
    "peak_ang_acc_rads2": j.peak_ang_acc_rads2,
    "height_dip_cm": j.height_dip_cm,
    "max_roll_deg": j.max_roll_deg,
  }


def _is_upright_kneel(plant) -> bool:
  return bool(plant.base_height > 0.78 and plant.tilt_deg > 85.0 and plant.braked)


def _is_four_feet_landed(plant) -> bool:
  return bool(0.38 < plant.base_height < 0.52 and plant.tilt_deg < 12.0 and plant.braked)


##
# TEST 1: Each skill alone
##

def run_test1_task(
  runner: BenchRunner,
  task: str,
  method: str,
  seed: int,
  enable_dr: bool = True,
) -> dict[str, Any]:
  if task == "T1_E1_stand":
    runner.reset_trial(method, "prone", seed=seed, enable_dr=enable_dr)
    s1 = runner.run_segment(2.8, UserCommand(target_height=STAND_HEIGHT, height_input=True))
    s2 = runner.run_segment(2.2, UserCommand(target_height=0.30, height_input=True)) if s1.survived else None
    s3 = runner.run_segment(2.4, UserCommand(target_height=PRONE_HEIGHT, height_input=True)) if (s2 and s2.survived) else None
    ok = bool(
      s1.survived and s2 and s2.survived and s3 and s3.survived
      and s1.final_height_m > 0.41 and s1.final_tilt_deg < 8.0
      and 0.25 < s2.final_height_m < 0.35
      and s3.final_height_m < 0.22
      and max(s1.max_roll_deg, s2.max_roll_deg, s3.max_roll_deg) < 6.0
    )
    segs = [s for s in (s1, s2, s3) if s is not None]
    return {
      "task": task, "method": method, "seed": seed, "success": ok,
      "max_roll_deg": max(s.max_roll_deg for s in segs),
      "height_mae_cm": 100.0 * sum(s.height_mae_m for s in segs) / len(segs),
    }

  if task == "T1_E2_drive":
    runner.reset_trial(method, "drive", seed=seed, enable_dr=enable_dr)
    s1 = runner.run_segment(2.5, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.80))
    s2 = runner.run_segment(2.2, UserCommand(target_height=STAND_HEIGHT, yaw_rate=1.20)) if s1.survived else None
    s3 = runner.run_segment(2.5, UserCommand(target_height=0.35, forward_vel=0.60, yaw_rate=-0.85)) if (s2 and s2.survived) else None
    s4 = runner.run_segment(1.6, UserCommand(target_height=0.35, stop_input=True)) if (s3 and s3.survived) else None
    ok = bool(
      s1.survived and s2 and s2.survived and s3 and s3.survived and s4 and s4.survived
      and s1.final_speed_ms > 0.55
      and abs(s2.final_yaw_rads) > 0.55
      and s3.final_speed_ms > 0.35 and 0.28 < s3.final_height_m < 0.42
      and abs(s4.final_speed_ms) < 0.14 and abs(s4.final_yaw_rads) < 0.25
      and max(s1.max_roll_deg, s2.max_roll_deg, s3.max_roll_deg, s4.max_roll_deg) < 10.0
    )
    segs = [s for s in (s1, s2, s3, s4) if s is not None]
    return {
      "task": task, "method": method, "seed": seed, "success": ok,
      "max_roll_deg": max(s.max_roll_deg for s in segs),
      "speed_mae_ms": sum(s.speed_mae_ms for s in segs) / len(segs),
      "yaw_mae_rads": sum(s.yaw_mae_rads for s in segs) / len(segs),
    }

  if task == "T1_E3_kneel":
    runner.reset_trial(method, "stand", seed=seed, enable_dr=enable_dr)
    s1 = runner.run_segment(
      17.5,
      UserCommand(target_height=STAND_HEIGHT, request_kneel=True),
      allow_kneel_tilt=True,
      done_predicate=_is_upright_kneel,
    )
    # 1.5 s calm upright hold (pure Skill 3 alone — no W/S rolling so A0 == A1 per Slide 13).
    s2 = runner.run_segment(
      1.5, UserCommand(target_height=STAND_HEIGHT), allow_kneel_tilt=True
    ) if (s1.survived and _is_upright_kneel(runner.plant)) else None
    ok = bool(
      s1.survived and s2 and s2.survived
      and s2.final_height_m > 0.78 and s2.final_tilt_deg > 85.0 and s2.final_braked
      and max(s1.max_roll_deg, s2.max_roll_deg) < 10.0
    )
    segs = [s for s in (s1, s2) if s is not None]
    return {
      "task": task, "method": method, "seed": seed, "success": ok,
      "max_roll_deg": max(s.max_roll_deg for s in segs),
      "completion_time_s": s1.completion_time_s,
      "brake_switches": sum(s.brake_switches for s in segs),
    }

  if task == "T1_E4_return":
    runner.reset_trial(method, "kneel", seed=seed, enable_dr=enable_dr)
    s1 = runner.run_segment(
      28.0,
      UserCommand(target_height=STAND_HEIGHT, request_four_feet=True),
      allow_kneel_tilt=True,
      done_predicate=_is_four_feet_landed,
    )
    ok = bool(
      s1.survived
      and 0.38 < s1.final_height_m < 0.52
      and s1.final_tilt_deg < 12.0
      and s1.final_braked
      and s1.max_roll_deg < 12.0
    )
    return {
      "task": task, "method": method, "seed": seed, "success": ok,
      "max_roll_deg": s1.max_roll_deg,
      "completion_time_s": s1.completion_time_s,
      "brake_switches": s1.brake_switches,
    }

  raise ValueError(f"Unknown Test 1 task '{task}'.")


##
# TEST 2: Skill handoffs + switch jolt measurement
##

def run_test2_task(
  runner: BenchRunner,
  task: str,
  method: str,
  seed: int,
  enable_dr: bool = True,
  trace_out: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
  if task == "T2_stand_to_drive":
    # Clean in-range E1 -> E2 handoff at h=0.35 m (tests Guess 2 switch smoothness cleanly!)
    runner.reset_trial(method, "prone", seed=seed, enable_dr=enable_dr)
    s0 = runner.run_segment(2.5, UserCommand(target_height=0.35, height_input=True), trace_out=trace_out)
    s1 = runner.run_segment(2.5, UserCommand(target_height=0.35, forward_vel=0.75), jolt_window_s=0.60, trace_out=trace_out) if s0.survived else None
    s2 = runner.run_segment(1.4, UserCommand(target_height=0.35, stop_input=True), trace_out=trace_out) if (s1 and s1.survived) else None
    ok = bool(
      s0.survived and s1 and s1.survived and s2 and s2.survived
      and s1.final_speed_ms > 0.50
      and abs(s2.final_speed_ms) < 0.14
      and max(s1.max_roll_deg, s2.max_roll_deg) < 8.0
    )
    return {
      "task": task, "method": method, "seed": seed, "success": ok,
      "max_roll_deg": max(s.max_roll_deg for s in (s0, s1, s2) if s is not None),
      "jolt": _jolt_dict(s1.jolt) if s1 is not None else _jolt_dict(SwitchJolt()),
    }

  if task == "T2_drive_to_prone":
    runner.reset_trial(method, "drive", seed=seed, enable_dr=enable_dr)
    s0 = runner.run_segment(2.0, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.70))
    s1 = runner.run_segment(5.5, UserCommand(target_height=PRONE_HEIGHT, height_input=True), jolt_window_s=0.60) if s0.survived else None
    ok = bool(
      s0.survived and s1 and s1.survived
      and s1.final_height_m < 0.22
      and abs(s1.final_speed_ms) < 0.15
      and s1.max_roll_deg < 10.0
    )
    return {
      "task": task, "method": method, "seed": seed, "success": ok,
      "max_roll_deg": max(s.max_roll_deg for s in (s0, s1) if s is not None),
      "jolt": _jolt_dict(s1.jolt) if s1 is not None else _jolt_dict(SwitchJolt()),
    }

  if task == "T2_prone_to_drive":
    runner.reset_trial(method, "prone", seed=seed, enable_dr=enable_dr)
    s0 = runner.run_segment(0.5, UserCommand(target_height=PRONE_HEIGHT))
    s1 = runner.run_segment(3.5, UserCommand(target_height=0.35, forward_vel=0.75), jolt_window_s=0.80) if s0.survived else None
    ok = bool(
      s0.survived and s1 and s1.survived
      and s1.final_height_m > 0.26
      and s1.final_speed_ms > 0.45
      and s1.max_roll_deg < 10.0
    )
    return {
      "task": task, "method": method, "seed": seed, "success": ok,
      "max_roll_deg": max(s.max_roll_deg for s in (s0, s1) if s is not None),
      "jolt": _jolt_dict(s1.jolt) if s1 is not None else _jolt_dict(SwitchJolt()),
    }

  if task == "T2_drive_to_kneel":
    runner.reset_trial(method, "drive", seed=seed, enable_dr=enable_dr)
    s0 = runner.run_segment(2.0, UserCommand(target_height=0.35, forward_vel=0.75))
    s1 = runner.run_segment(
      21.0,
      UserCommand(target_height=STAND_HEIGHT, request_kneel=True),
      allow_kneel_tilt=True,
      jolt_window_s=0.80,
      done_predicate=_is_upright_kneel,
    ) if s0.survived else None
    ok = bool(
      s0.survived and s1 and s1.survived
      and s1.final_height_m > 0.78 and s1.final_tilt_deg > 85.0 and s1.final_braked
      and s1.max_roll_deg < 12.0
    )
    return {
      "task": task, "method": method, "seed": seed, "success": ok,
      "max_roll_deg": max(s.max_roll_deg for s in (s0, s1) if s is not None),
      "completion_time_s": s1.completion_time_s if s1 else None,
      "jolt": _jolt_dict(s1.jolt) if s1 is not None else _jolt_dict(SwitchJolt()),
    }

  if task == "T2_prone_to_kneel":
    runner.reset_trial(method, "prone", seed=seed, enable_dr=enable_dr)
    s0 = runner.run_segment(0.5, UserCommand(target_height=PRONE_HEIGHT))
    s1 = runner.run_segment(
      21.0,
      UserCommand(target_height=STAND_HEIGHT, request_kneel=True),
      allow_kneel_tilt=True,
      jolt_window_s=0.80,
      done_predicate=_is_upright_kneel,
    ) if s0.survived else None
    ok = bool(
      s0.survived and s1 and s1.survived
      and s1.final_height_m > 0.78 and s1.final_tilt_deg > 85.0 and s1.final_braked
      and s1.max_roll_deg < 12.0
    )
    return {
      "task": task, "method": method, "seed": seed, "success": ok,
      "max_roll_deg": max(s.max_roll_deg for s in (s0, s1) if s is not None),
      "completion_time_s": s1.completion_time_s if s1 else None,
      "jolt": _jolt_dict(s1.jolt) if s1 is not None else _jolt_dict(SwitchJolt()),
    }

  if task == "T2_return_to_drive":
    runner.reset_trial(method, "kneel", seed=seed, enable_dr=enable_dr)
    s0 = runner.run_segment(
      27.5,
      UserCommand(target_height=STAND_HEIGHT, request_four_feet=True),
      allow_kneel_tilt=True,
    )
    landed = bool(s0.survived and 0.38 < s0.final_height_m < 0.52 and s0.final_tilt_deg < 12.0)
    s1 = runner.run_segment(
      2.5, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.70), jolt_window_s=0.60
    ) if landed else None
    ok = bool(
      landed and s1 and s1.survived
      and s1.final_speed_ms > 0.45
      and max(s0.max_roll_deg, s1.max_roll_deg) < 12.0
    )
    return {
      "task": task, "method": method, "seed": seed, "success": ok,
      "max_roll_deg": max(s.max_roll_deg for s in (s0, s1) if s is not None),
      "jolt": _jolt_dict(s1.jolt) if s1 is not None else _jolt_dict(SwitchJolt()),
    }

  raise ValueError(f"Unknown Test 2 task '{task}'.")


##
# TEST 3A: Full 9-stage continuous routine in one run
##

def run_test3_full_routine(
  runner: BenchRunner,
  method: str,
  seed: int,
  enable_dr: bool = True,
  trace_out: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
  """End-to-end chain: prone -> stand -> drive -> curve -> stop -> kneel -> roll -> return -> drive -> prone."""
  runner.reset_trial(method, "prone", seed=seed, enable_dr=enable_dr)
  stages = [
    ("stand",  2.6, UserCommand(target_height=STAND_HEIGHT, height_input=True), False,
     lambda s: s.final_height_m > 0.41 and s.final_tilt_deg < 8.0),
    ("drive",  2.2, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.75), False,
     lambda s: s.final_speed_ms > 0.50),
    ("curve",  2.0, UserCommand(target_height=0.35, forward_vel=0.50, yaw_rate=0.90), False,
     lambda s: s.final_speed_ms > 0.28),
    ("stop",   1.6, UserCommand(target_height=STAND_HEIGHT, stop_input=True), False,
     lambda s: abs(s.final_speed_ms) < 0.14),
    ("kneel", 21.0, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), True,
     lambda s: s.final_height_m > 0.78 and s.final_tilt_deg > 85.0 and s.final_braked),
    ("roll_f", 2.2, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.30), True,
     lambda s: s.travel_fwd_m > 0.20 and s.final_height_m > 0.78),
    ("roll_r", 2.6, UserCommand(target_height=STAND_HEIGHT, forward_vel=-0.30), True,
     lambda s: s.travel_fwd_m < -0.12 and s.final_height_m > 0.78),
    ("return", 28.0, UserCommand(target_height=STAND_HEIGHT, request_four_feet=True), True,
     lambda s: 0.38 < s.final_height_m < 0.52 and s.final_tilt_deg < 12.0 and s.final_braked),
    ("finish", 2.2, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.60), False,
     lambda s: s.final_speed_ms > 0.40),
  ]

  passed_stages = 0
  max_roll = 0.0
  failed_stage = ""
  brake_switches = 0
  for name, dur_s, cmd, allow_k, check_fn in stages:
    st = runner.run_segment(dur_s, cmd, allow_kneel_tilt=allow_k, trace_out=trace_out)
    max_roll = max(max_roll, st.max_roll_deg)
    brake_switches += st.brake_switches
    if st.survived and check_fn(st):
      passed_stages += 1
    else:
      failed_stage = name
      break

  return {
    "task": "T3_full_routine",
    "method": method,
    "seed": seed,
    "success": passed_stages == len(stages),
    "stages_passed": passed_stages,
    "total_stages": len(stages),
    "failed_stage": failed_stage,
    "max_roll_deg": max_roll,
    "brake_switches": brake_switches,
  }


##
# TEST 3B: Command changed mid-move surprises
##

def run_test3_midmove(
  runner: BenchRunner,
  task: str,
  method: str,
  seed: int,
  enable_dr: bool = True,
) -> dict[str, Any]:
  if task == "T3_mid_drive_V":
    runner.reset_trial(method, "drive", seed=seed, enable_dr=enable_dr)
    s0 = runner.run_segment(1.8, UserCommand(target_height=0.35, forward_vel=0.75, yaw_rate=0.80))
    s1 = runner.run_segment(
      23.5, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), allow_kneel_tilt=True
    ) if s0.survived else None
    ok = bool(
      s0.survived and s1 and s1.survived
      and s1.final_height_m > 0.78 and s1.final_tilt_deg > 85.0 and s1.final_braked
      and s1.max_roll_deg < 14.0
    )
    return {
      "task": task, "method": method, "seed": seed, "success": ok,
      "max_roll_deg": max(s.max_roll_deg for s in (s0, s1) if s is not None),
    }

  if task == "T3_mid_reverse":
    runner.reset_trial(method, "drive", seed=seed, enable_dr=enable_dr)
    s0 = runner.run_segment(1.8, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.80))
    s1 = runner.run_segment(2.8, UserCommand(target_height=0.28, forward_vel=-0.80)) if s0.survived else None
    ok = bool(
      s0.survived and s1 and s1.survived
      and s1.final_speed_ms < -0.50
      and 0.23 < s1.final_height_m < 0.35
      and s1.max_roll_deg < 10.0
    )
    return {
      "task": task, "method": method, "seed": seed, "success": ok,
      "max_roll_deg": max(s.max_roll_deg for s in (s0, s1) if s is not None),
    }

  if task == "T3_mid_roll_H":
    runner.reset_trial(method, "kneel", seed=seed, enable_dr=enable_dr)
    s0 = runner.run_segment(
      1.8, UserCommand(target_height=STAND_HEIGHT, forward_vel=KNEEL_DRIVE_MAX_SPEED), allow_kneel_tilt=True
    )
    s1 = runner.run_segment(
      28.5, UserCommand(target_height=STAND_HEIGHT, request_four_feet=True), allow_kneel_tilt=True
    ) if s0.survived else None
    ok = bool(
      s0.survived and s1 and s1.survived
      and 0.38 < s1.final_height_m < 0.52 and s1.final_tilt_deg < 12.0 and s1.final_braked
      and s1.max_roll_deg < 14.0
    )
    return {
      "task": task, "method": method, "seed": seed, "success": ok,
      "max_roll_deg": max(s.max_roll_deg for s in (s0, s1) if s is not None),
    }

  if task == "T3_mid_kneel_spam":
    runner.reset_trial(method, "stand", seed=seed, enable_dr=enable_dr)
    s0 = runner.run_segment(
      5.0, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), allow_kneel_tilt=True
    )
    # Inject blocked A/D yaw + Down height mid-ascent (A1 blocks; A0 catastrophically switches!).
    s1 = runner.run_segment(
      1.5, UserCommand(target_height=0.25, yaw_rate=1.20, height_input=True), allow_kneel_tilt=True
    ) if s0.survived else None
    s2 = runner.run_segment(
      12.0, UserCommand(target_height=STAND_HEIGHT), allow_kneel_tilt=True
    ) if (s1 and s1.survived) else None
    ok = bool(
      s0.survived and s1 and s1.survived and s2 and s2.survived
      and s2.final_height_m > 0.78 and s2.final_tilt_deg > 85.0 and s2.final_braked
      and max(s0.max_roll_deg, s1.max_roll_deg, s2.max_roll_deg) < 12.0
    )
    segs = [s for s in (s0, s1, s2) if s is not None]
    return {
      "task": task, "method": method, "seed": seed, "success": ok,
      "max_roll_deg": max(s.max_roll_deg for s in segs),
    }

  if task == "T3_mid_stray_H":
    runner.reset_trial(method, "stand", seed=seed, enable_dr=enable_dr)
    s0 = runner.run_segment(0.8, UserCommand(target_height=STAND_HEIGHT, height_input=True))
    # Accidental stray H press while already standing on four feet (A0 switches to E4!).
    s1 = runner.run_segment(
      6.0, UserCommand(target_height=STAND_HEIGHT, request_four_feet=True), allow_kneel_tilt=True
    ) if s0.survived else None
    ok = bool(
      s0.survived and s1 and s1.survived
      and 0.36 < s1.final_height_m < 0.52
      and s1.final_tilt_deg < 12.0
      and s1.final_braked
      and s1.max_roll_deg < 10.0
    )
    return {
      "task": task, "method": method, "seed": seed, "success": ok,
      "max_roll_deg": max(s.max_roll_deg for s in (s0, s1) if s is not None),
    }

  raise ValueError(f"Unknown Test 3 mid-move task '{task}'.")


##
# TEST 3C: External OOD push recovery from all 8 compass directions
##

def run_test3_push(
  runner: BenchRunner,
  regime: str,
  angle_deg: int,
  method: str,
  seed: int,
  enable_dr: bool = True,
) -> dict[str, Any]:
  spec = PUSH_REGIMES[regime]
  runner.reset_trial(method, spec["scenario"], seed=seed, enable_dr=enable_dr)
  pulse = PushPulse(
    start_s=spec["onset_s"],
    duration_s=spec["duration_s"],
    force_n=spec["force_n"],
    angle_deg=float(angle_deg),
  )
  st = runner.run_segment(
    spec["total_s"],
    spec["cmd"],
    allow_kneel_tilt=spec["allow_kneel"],
    push=pulse,
  )
  if spec["allow_kneel"]:
    ok = bool(st.survived and st.final_height_m > 0.78 and st.final_tilt_deg > 82.0 and st.final_braked)
  else:
    ok = bool(
      st.survived
      and 0.35 < st.final_height_m < 0.53
      and st.final_tilt_deg < 14.0
      and st.final_roll_deg < 10.0
    )
  return {
    "task": regime,
    "angle_deg": int(angle_deg),
    "force_n": float(spec["force_n"]),
    "method": method,
    "seed": seed,
    "success": ok,
    "max_roll_deg": st.max_roll_deg,
    "final_height_m": st.final_height_m,
  }
