# ELEC 442 Paired Benchmark Suite (A0 vs A1 vs B)

Unified headless evaluation comparing **A0** (command-only FSM), **A1** (guarded FSM), and
**B** (single distilled Student MLP from Stage 1 BC + Stage 2 DAgger) under identical physics,
domain randomization (`p2/noise_cfg.py`), per-tick sensor noise, starting poses, command
sequences, and out-of-distribution external pushes.

## Test Structure

- **Test 1 — Each Skill Alone**: `T1_E1_stand`, `T1_E2_drive`, `T1_E3_kneel`, `T1_E4_return`.
- **Test 2 — Switching Skills & Switch Jolt**: 6 skill handoffs (`stand->drive`, `drive->prone`,
  `prone->drive`, `drive->kneel`, `prone->kneel`, `return->drive`), measuring both handoff
  success and single-tick jolt (`|dq*|`, `|dtau|`, angular acceleration spike, height dip).
- **Test 3 — Full Routine & Surprises**:
  - **3A**: 9-stage continuous end-to-end routine (`prone -> stand -> drive -> curve -> stop -> kneel -> upright roll -> return -> drive`).
  - **3B**: 5 mid-move command changes (`drive+turn -> V`, instant velocity reversal, `upright roll -> H`, blocked keys mid-kneel, stray `H` on four feet).
  - **3C**: Out-of-distribution 0.15 s horizontal push impulses from all 8 compass directions
    (`0..315 deg`) during Stand (`240 N`), Drive (`240 N`), and Upright Kneel (`70 N`).

## Usage

```bash
python -m p2_rl.benchmark.run_benchmark --trials 20 --push-seeds 3 --workers 12
```

Outputs are written to `src/p2_rl/benchmark/results/`:
- `scoreboard.md` — Slide 13 scoreboard and full per-subtask breakdown
- `benchmark_results.json` — raw per-trial records and summary statistics
- `plots/` — publication figures (`fig1_scoreboard_overview.png`, `fig2_switch_jolt.png`,
  `fig3_push_8dir_polar.png`, `fig4_full_routine_trace.png`)
