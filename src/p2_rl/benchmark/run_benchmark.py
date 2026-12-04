"""Parallel runner, Slide 13 scoreboard generator, and figure exporter for A0 vs A1 vs B.

Usage:
  python -m p2_rl.benchmark.run_benchmark --trials 20 --push-seeds 3 --workers 12
  python -m p2_rl.benchmark.run_benchmark --trials 4 --push-seeds 1 --workers 6 --out results/smoke
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .harness import BenchRunner
from .suites import (
  IN_RANGE_JOLT_TASKS,
  METHODS,
  PUSH_DIRECTIONS_DEG,
  PUSH_REGIMES,
  TEST1_TASKS,
  TEST2_TASKS,
  TEST3_MIDMOVE_TASKS,
  run_test1_task,
  run_test2_task,
  run_test3_full_routine,
  run_test3_midmove,
  run_test3_push,
)


DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"
METHOD_LABELS = {"a0": "A0 (Cmd-Only)", "a1": "A1 (Guarded)", "b": "B (Student MLP)"}
METHOD_COLORS = {"a0": "#c0392b", "a1": "#2471a3", "b": "#1e8449"}


##
# Persistent CPU worker for fast paired-seed parallel evaluation
##

_WORKER_RUNNER: BenchRunner | None = None


def _init_bench_worker(student_ckpt_str: str | None) -> None:
  global _WORKER_RUNNER
  os.environ.setdefault("OMP_NUM_THREADS", "1")
  torch.set_num_threads(1)
  _WORKER_RUNNER = BenchRunner(student_ckpt=student_ckpt_str, device="cpu")


def _run_job_shard(jobs: list[tuple]) -> list[dict[str, Any]]:
  assert _WORKER_RUNNER is not None
  runner = _WORKER_RUNNER
  out: list[dict[str, Any]] = []
  for job in jobs:
    kind = job[0]
    if kind == "t1":
      _, task, method, seed, dr = job
      rec = run_test1_task(runner, task, method, seed, enable_dr=dr)
    elif kind == "t2":
      _, task, method, seed, dr = job
      rec = run_test2_task(runner, task, method, seed, enable_dr=dr)
    elif kind == "t3_full":
      _, method, seed, dr = job
      rec = run_test3_full_routine(runner, method, seed, enable_dr=dr)
    elif kind == "t3_mid":
      _, task, method, seed, dr = job
      rec = run_test3_midmove(runner, task, method, seed, enable_dr=dr)
    elif kind == "t3_push":
      _, regime, angle, method, seed, dr = job
      rec = run_test3_push(runner, regime, angle, method, seed, enable_dr=dr)
    else:
      raise ValueError(f"Unknown job kind '{kind}'.")
    rec["group"] = kind
    out.append(rec)
  return out


##
# Aggregation and Slide 13 Scoreboard Markdown generation
##

def _pct(recs: list[dict[str, Any]]) -> float:
  if not recs:
    return 0.0
  return 100.0 * sum(1 for r in recs if r["success"]) / len(recs)


def _mean(vals: list[float]) -> float:
  return float(np.mean(vals)) if vals else 0.0


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
  """Compute aggregate statistics for every Slide 13 scoreboard row and subtask."""
  by_gm: dict[tuple[str, str], list[dict[str, Any]]] = {}
  by_tm: dict[tuple[str, str], list[dict[str, Any]]] = {}
  for r in records:
    by_gm.setdefault((r["group"], r["method"]), []).append(r)
    by_tm.setdefault((r["task"], r["method"]), []).append(r)

  summary: dict[str, Any] = {
    "scoreboard": {},
    "test1": {},
    "test2": {},
    "test2_jolt_in_range": {},
    "test2_jolt_all_success": {},
    "test3_full": {},
    "test3_mid": {},
    "test3_push": {},
    "test3_push_by_angle": {},
  }

  # 1. Per-subtask success rates and auxiliary telemetry
  for task in TEST1_TASKS:
    summary["test1"][task] = {}
    for m in METHODS:
      rs = by_tm.get((task, m), [])
      entry: dict[str, Any] = {
        "success_pct": _pct(rs),
        "n_ok": sum(int(r["success"]) for r in rs),
        "n": len(rs),
        "mean_max_roll_deg": _mean([r["max_roll_deg"] for r in rs]),
      }
      if rs and "height_mae_cm" in rs[0]:
        entry["height_mae_cm"] = _mean([r["height_mae_cm"] for r in rs if r["success"]])
      if rs and "speed_mae_ms" in rs[0]:
        entry["speed_mae_ms"] = _mean([r["speed_mae_ms"] for r in rs if r["success"]])
      if rs and "completion_time_s" in rs[0]:
        times = [r["completion_time_s"] for r in rs if r["completion_time_s"] is not None]
        entry["mean_time_s"] = _mean(times) if times else None
      if rs and "brake_switches" in rs[0]:
        entry["mean_brake_switches"] = _mean([r["brake_switches"] for r in rs if r["success"]])
      summary["test1"][task][m] = entry

  for task in TEST2_TASKS:
    summary["test2"][task] = {}
    for m in METHODS:
      rs = by_tm.get((task, m), [])
      ok_rs = [r for r in rs if r["success"]]
      summary["test2"][task][m] = {
        "success_pct": _pct(rs),
        "n_ok": len(ok_rs),
        "n": len(rs),
        "peak_leg_step_deg": _mean([r["jolt"]["peak_leg_step_deg"] for r in ok_rs]),
        "peak_torque_step_nm": _mean([r["jolt"]["peak_torque_step_nm"] for r in ok_rs]),
        "peak_ang_acc_rads2": _mean([r["jolt"]["peak_ang_acc_rads2"] for r in ok_rs]),
        "height_dip_cm": _mean([r["jolt"]["height_dip_cm"] for r in ok_rs]),
      }

  # Clean apples-to-apples switch jolt over in-range handoffs (T2_stand_to_drive + T2_return_to_drive)
  # AND over all succeeding handoffs.
  for m in METHODS:
    in_r = [
      r for t in IN_RANGE_JOLT_TASKS for r in by_tm.get((t, m), []) if r["success"]
    ]
    all_ok = [r for r in by_gm.get(("t2", m), []) if r["success"]]
    for key, subset in (("test2_jolt_in_range", in_r), ("test2_jolt_all_success", all_ok)):
      summary[key][m] = {
        "n": len(subset),
        "peak_leg_step_deg": _mean([r["jolt"]["peak_leg_step_deg"] for r in subset]),
        "peak_torque_step_nm": _mean([r["jolt"]["peak_torque_step_nm"] for r in subset]),
        "peak_ang_acc_rads2": _mean([r["jolt"]["peak_ang_acc_rads2"] for r in subset]),
        "height_dip_cm": _mean([r["jolt"]["height_dip_cm"] for r in subset]),
      }

  for m in METHODS:
    rs = by_gm.get(("t3_full", m), [])
    summary["test3_full"][m] = {
      "success_pct": _pct(rs),
      "n_ok": sum(int(r["success"]) for r in rs),
      "n": len(rs),
      "mean_stages": _mean([r["stages_passed"] for r in rs]),
      "mean_max_roll_deg": _mean([r["max_roll_deg"] for r in rs if r["success"]]),
      "mean_brake_switches": _mean([r["brake_switches"] for r in rs if r["success"]]),
    }

  for task in TEST3_MIDMOVE_TASKS:
    summary["test3_mid"][task] = {}
    for m in METHODS:
      rs = by_tm.get((task, m), [])
      summary["test3_mid"][task][m] = {
        "success_pct": _pct(rs),
        "n_ok": sum(int(r["success"]) for r in rs),
        "n": len(rs),
        "mean_max_roll_deg": _mean([r["max_roll_deg"] for r in rs if r["success"]]),
      }

  for regime in PUSH_REGIMES:
    summary["test3_push"][regime] = {}
    summary["test3_push_by_angle"][regime] = {}
    for m in METHODS:
      rs = by_tm.get((regime, m), [])
      summary["test3_push"][regime][m] = {
        "success_pct": _pct(rs),
        "n_ok": sum(int(r["success"]) for r in rs),
        "n": len(rs),
        "force_n": PUSH_REGIMES[regime]["force_n"],
      }
      ang_map: dict[str, float] = {}
      for ang in PUSH_DIRECTIONS_DEG:
        a_rs = [r for r in rs if r["angle_deg"] == ang]
        ang_map[str(ang)] = _pct(a_rs)
      summary["test3_push_by_angle"][regime][m] = ang_map

  # Top-level Slide 13 scoreboard rollups
  for m in METHODS:
    summary["scoreboard"][m] = {
      "test1_single_pct": _pct(by_gm.get(("t1", m), [])),
      "test2_handoff_pct": _pct(by_gm.get(("t2", m), [])),
      "test2_jolt_leg_deg": summary["test2_jolt_in_range"][m]["peak_leg_step_deg"],
      "test2_jolt_tau_nm": summary["test2_jolt_in_range"][m]["peak_torque_step_nm"],
      "test2_jolt_dip_cm": summary["test2_jolt_in_range"][m]["height_dip_cm"],
      "test3_full_pct": _pct(by_gm.get(("t3_full", m), [])),
      "test3_midmove_pct": _pct(by_gm.get(("t3_mid", m), [])),
      "test3_push_pct": _pct(by_gm.get(("t3_push", m), [])),
    }

  return summary


def format_scoreboard_md(summary: dict[str, Any], meta: dict[str, Any]) -> str:
  sb = summary["scoreboard"]
  lines: list[str] = [
    "# ELEC 442 Benchmark Scoreboard — A0 vs A1 vs B (Single Student MLP)",
    "",
    f"- **Student checkpoint**: `{meta['student_ckpt']}`",
    f"- **Paired trials per task**: `{meta['trials']}` (DR={meta['enable_dr']}) | **Push trials**: `{meta['push_seeds']}` seeds × 8 dirs × 3 regimes = `{meta['push_seeds'] * 24}` per method",
    f"- **Shared protocol**: identical 500 Hz explicit PD plant, identical per-episode DR (`p2/noise_cfg.py`), identical per-tick sensor noise fed to A0, A1, and B; external pushes are strictly OOD.",
    "",
    "## Slide 13 Scoreboard",
    "",
    "| What we compare | From | Guess | A0 (Cmd-Only) | A1 (Guarded) | B (Single Student) |",
    "| :--- | :---: | :---: | :---: | :---: | :---: |",
    f"| **Each skill alone** | Test 1 | A | {sb['a0']['test1_single_pct']:.1f}% | {sb['a1']['test1_single_pct']:.1f}% | {sb['b']['test1_single_pct']:.1f}% |",
    f"| **Handoffs that succeed** | Test 2 | Open | {sb['a0']['test2_handoff_pct']:.1f}% | {sb['a1']['test2_handoff_pct']:.1f}% | {sb['b']['test2_handoff_pct']:.1f}% |",
    f"| **Jolt at the switch** (in-range Δq* / Δτ) | Test 2 | B | {sb['a0']['test2_jolt_leg_deg']:.2f}° / {sb['a0']['test2_jolt_tau_nm']:.1f} N·m | {sb['a1']['test2_jolt_leg_deg']:.2f}° / {sb['a1']['test2_jolt_tau_nm']:.1f} N·m | {sb['b']['test2_jolt_leg_deg']:.2f}° / {sb['b']['test2_jolt_tau_nm']:.1f} N·m |",
    f"| **Full routine completed** (9 stages) | Test 3 | Open | {sb['a0']['test3_full_pct']:.1f}% | {sb['a1']['test3_full_pct']:.1f}% | {sb['b']['test3_full_pct']:.1f}% |",
    f"| **Command changed mid-move** | Test 3 | Open | {sb['a0']['test3_midmove_pct']:.1f}% | {sb['a1']['test3_midmove_pct']:.1f}% | {sb['b']['test3_midmove_pct']:.1f}% |",
    f"| **Recovers from a push** (8 dirs, OOD) | Test 3 | Open | {sb['a0']['test3_push_pct']:.1f}% | {sb['a1']['test3_push_pct']:.1f}% | {sb['b']['test3_push_pct']:.1f}% |",
    "| Hand-written rules needed | Design | B | none | guards | none |",
    "| Adding a skill later | Design | A | add rules | add rules | retrain |",
    "",
    "## Test 1 Breakdown — Each Skill Alone",
    "",
    "| Task | A0 | A1 | B |",
    "| :--- | :---: | :---: | :---: |",
  ]
  for task in TEST1_TASKS:
    row = summary["test1"][task]
    lines.append(
      f"| `{task}` | {row['a0']['n_ok']}/{row['a0']['n']} ({row['a0']['success_pct']:.0f}%) "
      f"| {row['a1']['n_ok']}/{row['a1']['n']} ({row['a1']['success_pct']:.0f}%) "
      f"| {row['b']['n_ok']}/{row['b']['n']} ({row['b']['success_pct']:.0f}%) |"
    )

  lines += [
    "",
    "## Test 2 Breakdown — Handoffs & Switch Jolt",
    "",
    "| Handoff | A0 (OK / Δq* / Δτ / dip) | A1 (OK / Δq* / Δτ / dip) | B (OK / Δq* / Δτ / dip) |",
    "| :--- | :---: | :---: | :---: |",
  ]
  for task in TEST2_TASKS:
    row = summary["test2"][task]
    cells = []
    for m in METHODS:
      r = row[m]
      if r["n_ok"] > 0:
        cells.append(
          f"{r['n_ok']}/{r['n']} ({r['peak_leg_step_deg']:.2f}° / {r['peak_torque_step_nm']:.1f} N·m / {r['height_dip_cm']:.1f} cm)"
        )
      else:
        cells.append(f"0/{r['n']} (—)")
    lines.append(f"| `{task}` | {cells[0]} | {cells[1]} | {cells[2]} |")

  lines += [
    "",
    "## Test 3 Breakdown — Full Routine, Mid-Move Surprises, & 8-Dir OOD Pushes",
    "",
    "### 3A. Full 9-Stage Continuous Routine",
    "",
    "| Method | Completed | Mean Stages (0–9) | Mean Max Roll (OK) | Mean Brake Switches (OK) |",
    "| :--- | :---: | :---: | :---: | :---: |",
  ]
  for m in METHODS:
    r = summary["test3_full"][m]
    lines.append(
      f"| **{METHOD_LABELS[m]}** | {r['n_ok']}/{r['n']} ({r['success_pct']:.1f}%) "
      f"| {r['mean_stages']:.2f} / 9 | {r['mean_max_roll_deg']:.2f}° | {r['mean_brake_switches']:.1f} |"
    )

  lines += [
    "",
    "### 3B. Command Changed Mid-Move",
    "",
    "| Surprise Task | A0 | A1 | B |",
    "| :--- | :---: | :---: | :---: |",
  ]
  for task in TEST3_MIDMOVE_TASKS:
    row = summary["test3_mid"][task]
    lines.append(
      f"| `{task}` | {row['a0']['n_ok']}/{row['a0']['n']} ({row['a0']['success_pct']:.0f}%) "
      f"| {row['a1']['n_ok']}/{row['a1']['n']} ({row['a1']['success_pct']:.0f}%) "
      f"| {row['b']['n_ok']}/{row['b']['n']} ({row['b']['success_pct']:.0f}%) |"
    )

  lines += [
    "",
    "### 3C. External OOD Pushes (8 Directions × 0.15 s)",
    "",
    "| Regime (Force) | A0 | A1 | B |",
    "| :--- | :---: | :---: | :---: |",
  ]
  for regime in PUSH_REGIMES:
    row = summary["test3_push"][regime]
    f_n = int(PUSH_REGIMES[regime]["force_n"])
    lines.append(
      f"| `{regime}` ({f_n} N) | {row['a0']['n_ok']}/{row['a0']['n']} ({row['a0']['success_pct']:.1f}%) "
      f"| {row['a1']['n_ok']}/{row['a1']['n']} ({row['a1']['success_pct']:.1f}%) "
      f"| {row['b']['n_ok']}/{row['b']['n']} ({row['b']['success_pct']:.1f}%) |"
    )

  return "\n".join(lines) + "\n"


##
# Publication-grade figures for ELEC 442 presentation & report
##

def generate_plots(
  summary: dict[str, Any],
  jolt_traces: dict[str, list[dict[str, float]]],
  routine_traces: dict[str, list[dict[str, float]]],
  plots_dir: Path,
) -> None:
  plots_dir.mkdir(parents=True, exist_ok=True)
  plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
  })

  # Figure 1: Slide 13 Scoreboard Overview (5 success-rate categories)
  fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=220)
  cats = [
    ("Test 1:\nSingle Skills", "test1_single_pct"),
    ("Test 2:\nHandoffs", "test2_handoff_pct"),
    ("Test 3A:\nFull Routine", "test3_full_pct"),
    ("Test 3B:\nMid-Move Cmd", "test3_midmove_pct"),
    ("Test 3C:\n8-Dir Pushes", "test3_push_pct"),
  ]
  x = np.arange(len(cats))
  w = 0.26
  for idx, m in enumerate(METHODS):
    vals = [summary["scoreboard"][m][k] for _, k in cats]
    bars = ax.bar(x + (idx - 1) * w, vals, width=w, label=METHOD_LABELS[m], color=METHOD_COLORS[m], alpha=0.92)
    for bar, v in zip(bars, vals, strict=True):
      ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
  ax.set_xticks(x)
  ax.set_xticklabels([c[0] for c in cats])
  ax.set_ylabel("Success / Completion Rate (%)")
  ax.set_ylim(0, 120)
  ax.set_title("ELEC 442 Benchmark Scoreboard: A0 vs A1 vs B (Paired DR Seeds)")
  ax.legend(frameon=False, loc="upper right", ncol=3)
  fig.tight_layout()
  fig.savefig(plots_dir / "fig1_scoreboard_overview.png")
  plt.close(fig)

  # Figure 2: Switch Jolt comparison at clean in-range E1 -> E2 (h=0.35 m) handoff
  fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8), dpi=220)
  t_sw = 2.50
  for m in METHODS:
    tr = jolt_traces.get(m, [])
    if not tr:
      continue
    ts = np.array([d["t"] - t_sw for d in tr])
    mask = (ts >= -0.35) & (ts <= 0.75)
    axes[0].plot(ts[mask], np.array([d["leg_step_deg"] for d in tr])[mask], label=METHOD_LABELS[m], color=METHOD_COLORS[m], lw=1.8)
    axes[1].plot(ts[mask], np.array([d["tau_step_nm"] for d in tr])[mask], label=METHOD_LABELS[m], color=METHOD_COLORS[m], lw=1.8)
    axes[2].plot(ts[mask], np.array([d["z"] * 100.0 for d in tr])[mask], label=METHOD_LABELS[m], color=METHOD_COLORS[m], lw=1.8)
  titles = [
    "Leg Target Step |Δq*| (deg/tick)",
    "Leg PD Torque Step |Δτ| (N·m/tick)",
    "Base Height z (cm)",
  ]
  for ax, title in zip(axes, titles, strict=True):
    ax.axvline(0.0, color="#555555", ls="--", lw=1.1, label="W pressed" if ax is axes[0] else None)
    ax.set_xlabel("Time relative to E1 → E2 command (s)")
    ax.set_title(title)
  axes[0].legend(frameon=False, fontsize=8.5)
  fig.suptitle("Test 2 Switch Smoothness: Clean E1 → E2 Handoff at h = 0.35 m", y=1.02)
  fig.tight_layout()
  fig.savefig(plots_dir / "fig2_switch_jolt.png", bbox_inches="tight")
  plt.close(fig)

  # Figure 3: 8-Direction OOD Push Polar Recovery Chart (Stand, Drive, Kneel)
  fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.3), subplot_kw={"projection": "polar"}, dpi=220)
  angles_rad = np.deg2rad(list(PUSH_DIRECTIONS_DEG) + [PUSH_DIRECTIONS_DEG[0]])
  regime_titles = {
    "T3_push_stand": "Stand 0.45 m (240 N, 0.15 s)",
    "T3_push_drive": "Drive 0.70 m/s (240 N, 0.15 s)",
    "T3_push_kneel": "Upright Kneel (70 N, 0.15 s)",
  }
  for ax, regime in zip(axes, PUSH_REGIMES, strict=True):
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    for m, ls, alpha_f in (("a0", "--", 0.04), ("a1", "-", 0.12), ("b", "-", 0.12)):
      amap = summary["test3_push_by_angle"][regime][m]
      vals = [amap[str(a)] for a in PUSH_DIRECTIONS_DEG]
      vals.append(vals[0])
      ax.plot(angles_rad, vals, marker="o", ls=ls, lw=1.8, ms=4.0, label=METHOD_LABELS[m], color=METHOD_COLORS[m])
      ax.fill(angles_rad, vals, alpha=alpha_f, color=METHOD_COLORS[m])
    ax.set_ylim(0, 108)
    ax.set_yticks([25, 50, 75, 100])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7.5)
    ax.set_xticks(np.deg2rad(PUSH_DIRECTIONS_DEG))
    ax.set_xticklabels(["0°\nFwd", "45°", "90°\nLeft", "135°", "180°\nBack", "225°", "270°\nRight", "315°"], fontsize=8)
    ax.set_title(regime_titles[regime], pad=14, fontsize=9.5)
  handles, labels = axes[0].get_legend_handles_labels()
  fig.legend(handles, labels, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=9.5)
  fig.suptitle("Test 3C: Out-of-Distribution 8-Direction Push Recovery (A0 vs A1 vs B)", y=1.02)
  fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.96))
  fig.savefig(plots_dir / "fig3_push_8dir_polar.png", bbox_inches="tight")
  plt.close(fig)

  # Figure 4: Full 9-Stage Continuous Routine Trace (Height, Tilt, Roll)
  fig, axes = plt.subplots(3, 1, figsize=(10.5, 6.2), sharex=True, dpi=220)
  for m in METHODS:
    tr = routine_traces.get(m, [])
    if not tr:
      continue
    ts = np.array([d["t"] for d in tr])
    axes[0].plot(ts, [d["z"] for d in tr], label=METHOD_LABELS[m], color=METHOD_COLORS[m], lw=1.6)
    axes[1].plot(ts, [d["tilt"] for d in tr], label=METHOD_LABELS[m], color=METHOD_COLORS[m], lw=1.6)
    axes[2].plot(ts, [d["roll"] for d in tr], label=METHOD_LABELS[m], color=METHOD_COLORS[m], lw=1.6)
  axes[0].set_ylabel("Base Height z (m)")
  axes[1].set_ylabel("Body Tilt (deg)")
  axes[2].set_ylabel("Body Roll (deg)")
  axes[2].set_xlabel("Simulation Time (s)")
  axes[0].legend(frameon=False, loc="upper right", ncol=3)
  axes[0].set_title("Test 3A: Full 9-Stage Continuous Routine (Seed 0, Nominal)")
  fig.tight_layout()
  fig.savefig(plots_dir / "fig4_full_routine_trace.png")
  plt.close(fig)


##
# Main entry point
##

def run_benchmark(
  trials: int = 20,
  push_seeds: int = 3,
  enable_dr: bool = True,
  workers: int | None = None,
  student_ckpt: Path | None = None,
  out_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
  t0 = time.perf_counter()
  if workers is None:
    workers = max(1, min(14, (os.cpu_count() or 4) // 2))

  jobs: list[tuple] = []
  for seed in range(trials):
    for m in METHODS:
      for task in TEST1_TASKS:
        jobs.append(("t1", task, m, seed, enable_dr))
      for task in TEST2_TASKS:
        jobs.append(("t2", task, m, seed, enable_dr))
      jobs.append(("t3_full", m, seed, enable_dr))
      for task in TEST3_MIDMOVE_TASKS:
        jobs.append(("t3_mid", task, m, seed, enable_dr))

  for seed in range(push_seeds):
    for regime in PUSH_REGIMES:
      for ang in PUSH_DIRECTIONS_DEG:
        for m in METHODS:
          jobs.append(("t3_push", regime, ang, m, 1000 + seed, enable_dr))

  print(
    f"[BENCHMARK] Dispatching {len(jobs):,} paired trials across {workers} CPU workers "
    f"(trials={trials}, push_seeds={push_seeds}, DR={enable_dr})...",
    flush=True,
  )

  ckpt_str = str(student_ckpt) if student_ckpt is not None else None
  shards = [jobs[i::workers] for i in range(workers)]
  shards = [s for s in shards if s]

  records: list[dict[str, Any]] = []
  if len(shards) == 1:
    _init_bench_worker(ckpt_str)
    records.extend(_run_job_shard(shards[0]))
  else:
    with ProcessPoolExecutor(
      max_workers=len(shards),
      mp_context=mp.get_context("spawn"),
      initializer=_init_bench_worker,
      initargs=(ckpt_str,),
    ) as pool:
      for done_idx, part in enumerate(pool.map(_run_job_shard, shards), start=1):
        records.extend(part)
        print(
          f"  worker shard {done_idx:2d}/{len(shards)} finished "
          f"({len(records):,}/{len(jobs):,} trials, {time.perf_counter()-t0:.1f}s)",
          flush=True,
        )

  # Capture clean nominal time-series traces for publication plots (seed 0).
  trace_runner = BenchRunner(student_ckpt=student_ckpt, device="cpu")
  jolt_traces: dict[str, list[dict[str, float]]] = {}
  routine_traces: dict[str, list[dict[str, float]]] = {}
  for m in METHODS:
    jt: list[dict[str, float]] = []
    run_test2_task(trace_runner, "T2_stand_to_drive", m, seed=0, enable_dr=False, trace_out=jt)
    jolt_traces[m] = jt
    rt: list[dict[str, float]] = []
    run_test3_full_routine(trace_runner, m, seed=0, enable_dr=False, trace_out=rt)
    routine_traces[m] = rt

  summary = summarize_results(records)
  meta = {
    "student_ckpt": str(trace_runner.student_ckpt),
    "trials": trials,
    "push_seeds": push_seeds,
    "enable_dr": enable_dr,
    "total_trials": len(records),
    "elapsed_s": round(time.perf_counter() - t0, 2),
  }

  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / "benchmark_results.json").write_text(
    json.dumps({"meta": meta, "summary": summary, "records": records}, indent=2),
    encoding="utf-8",
  )
  md_text = format_scoreboard_md(summary, meta)
  (out_dir / "scoreboard.md").write_text(md_text, encoding="utf-8")
  generate_plots(summary, jolt_traces, routine_traces, out_dir / "plots")

  print(f"\n[DONE] Benchmark completed in {meta['elapsed_s']:.1f}s -> {out_dir}", flush=True)
  print("\n" + md_text, flush=True)
  return summary


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="ELEC 442 paired benchmark: A0 vs A1 vs B.")
  parser.add_argument("--trials", type=int, default=20, help="Paired DR trials per task.")
  parser.add_argument("--push-seeds", type=int, default=3, help="Paired DR seeds per push dir/regime.")
  parser.add_argument("--no-dr", action="store_true", help="Disable DR & sensor noise (nominal only).")
  parser.add_argument("--workers", type=int, default=None, help="Parallel CPU workers.")
  parser.add_argument("--student", type=Path, default=None, help="Override Student B checkpoint path.")
  parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS_DIR, help="Output directory.")
  args = parser.parse_args()
  run_benchmark(
    trials=args.trials,
    push_seeds=args.push_seeds,
    enable_dr=not args.no_dr,
    workers=args.workers,
    student_ckpt=args.student,
    out_dir=args.out,
  )
