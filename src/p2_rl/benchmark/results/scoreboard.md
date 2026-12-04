# ELEC 442 Benchmark Scoreboard — A0 vs A1 vs B (Single Student MLP)

- **Student checkpoint**: `D:\Robot\rl-research-elec442\src\p2_rl\distillation\mlp\checkpoint\student_dagger_best.pt`
- **Paired trials per task**: `20` (DR=True) | **Push trials**: `4` seeds × 8 dirs × 3 regimes = `96` per method
- **Shared protocol**: identical 500 Hz explicit PD plant, identical per-episode DR (`p2/noise_cfg.py`), identical per-tick sensor noise fed to A0, A1, and B; external pushes are strictly OOD.

## Slide 13 Scoreboard

| What we compare | From | Guess | A0 (Cmd-Only) | A1 (Guarded) | B (Single Student) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Each skill alone** | Test 1 | A | 98.8% | 98.8% | 92.5% |
| **Handoffs that succeed** | Test 2 | Open | 80.8% | 90.8% | 95.0% |
| **Jolt at the switch** (in-range Δq* / Δτ) | Test 2 | B | 2.63° / 21.3 N·m | 2.62° / 21.2 N·m | 1.86° / 18.3 N·m |
| **Full routine completed** (9 stages) | Test 3 | Open | 0.0% | 50.0% | 75.0% |
| **Command changed mid-move** | Test 3 | Open | 38.0% | 94.0% | 95.0% |
| **Recovers from a push** (8 dirs, OOD) | Test 3 | Open | 86.5% | 75.0% | 83.3% |
| Hand-written rules needed | Design | B | none | guards | none |
| Adding a skill later | Design | A | add rules | add rules | retrain |

## Test 1 Breakdown — Each Skill Alone

| Task | A0 | A1 | B |
| :--- | :---: | :---: | :---: |
| `T1_E1_stand` | 20/20 (100%) | 20/20 (100%) | 20/20 (100%) |
| `T1_E2_drive` | 20/20 (100%) | 20/20 (100%) | 18/20 (90%) |
| `T1_E3_kneel` | 20/20 (100%) | 20/20 (100%) | 18/20 (90%) |
| `T1_E4_return` | 19/20 (95%) | 19/20 (95%) | 18/20 (90%) |

## Test 2 Breakdown — Handoffs & Switch Jolt

| Handoff | A0 (OK / Δq* / Δτ / dip) | A1 (OK / Δq* / Δτ / dip) | B (OK / Δq* / Δτ / dip) |
| :--- | :---: | :---: | :---: |
| `T2_stand_to_drive` | 20/20 (2.11° / 18.1 N·m / 0.9 cm) | 20/20 (2.14° / 17.4 N·m / 0.9 cm) | 20/20 (1.92° / 18.3 N·m / 1.8 cm) |
| `T2_drive_to_prone` | 20/20 (10.27° / 82.4 N·m / 10.4 cm) | 15/20 (3.56° / 25.4 N·m / 1.0 cm) | 20/20 (7.76° / 54.3 N·m / 20.6 cm) |
| `T2_prone_to_drive` | 20/20 (7.47° / 52.5 N·m / 0.0 cm) | 20/20 (3.27° / 21.2 N·m / 0.0 cm) | 20/20 (4.02° / 31.7 N·m / 0.0 cm) |
| `T2_drive_to_kneel` | 18/20 (32.91° / 151.2 N·m / 0.0 cm) | 15/20 (3.51° / 25.9 N·m / 0.0 cm) | 18/20 (5.14° / 47.9 N·m / 6.2 cm) |
| `T2_prone_to_kneel` | 0/20 (—) | 20/20 (2.48° / 16.9 N·m / 0.0 cm) | 18/20 (8.43° / 74.3 N·m / 0.2 cm) |
| `T2_return_to_drive` | 19/20 (3.17° / 24.7 N·m / 0.3 cm) | 19/20 (3.13° / 25.2 N·m / 0.3 cm) | 18/20 (1.80° / 18.3 N·m / 0.1 cm) |

## Test 3 Breakdown — Full Routine, Mid-Move Surprises, & 8-Dir OOD Pushes

### 3A. Full 9-Stage Continuous Routine

| Method | Completed | Mean Stages (0–9) | Mean Max Roll (OK) | Mean Brake Switches (OK) |
| :--- | :---: | :---: | :---: | :---: |
| **A0 (Cmd-Only)** | 0/20 (0.0%) | 5.00 / 9 | 0.00° | 0.0 |
| **A1 (Guarded)** | 10/20 (50.0%) | 7.25 / 9 | 1.26° | 4.0 |
| **B (Student MLP)** | 15/20 (75.0%) | 8.15 / 9 | 1.08° | 20.4 |

### 3B. Command Changed Mid-Move

| Surprise Task | A0 | A1 | B |
| :--- | :---: | :---: | :---: |
| `T3_mid_drive_V` | 18/20 (90%) | 15/20 (75%) | 19/20 (95%) |
| `T3_mid_reverse` | 20/20 (100%) | 20/20 (100%) | 18/20 (90%) |
| `T3_mid_roll_H` | 0/20 (0%) | 19/20 (95%) | 19/20 (95%) |
| `T3_mid_kneel_spam` | 0/20 (0%) | 20/20 (100%) | 19/20 (95%) |
| `T3_mid_stray_H` | 0/20 (0%) | 20/20 (100%) | 20/20 (100%) |

### 3C. External OOD Pushes (8 Directions × 0.15 s)

| Regime (Force) | A0 | A1 | B |
| :--- | :---: | :---: | :---: |
| `T3_push_stand` (240 N) | 24/32 (75.0%) | 24/32 (75.0%) | 28/32 (87.5%) |
| `T3_push_drive` (240 N) | 27/32 (84.4%) | 27/32 (84.4%) | 28/32 (87.5%) |
| `T3_push_kneel` (70 N) | 32/32 (100.0%) | 21/32 (65.6%) | 24/32 (75.0%) |
