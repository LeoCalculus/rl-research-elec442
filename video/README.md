# ELEC 442 Simulation Video Clips

PowerPoint-ready H.264 (`yuv420p`, 50 fps) simulation recordings generated directly from
`scripts/record_ppt_videos.py` using the exact paired physics, DR seeds, and push pulses of
`src/p2_rl/benchmark/`.

## Clip-to-Slide Index

| Clip | Slide / Section | Description |
| :--- | :--- | :--- |
| `01_skill1_stand_up.mp4` | Slide 3 (Skill 1) | Lying flat (`0.185 m`) -> stand (`0.45 m`) -> mid (`0.30 m`) -> prone |
| `02_skill2_drive.mp4` | Slide 3 (Skill 2) | Forward (`+0.80 m/s`) -> rotate in place -> curve at `0.33 m` -> sudden stop |
| `03_skill3_kneel_up.mp4` | Slide 3 `[sim clip: kneeling]` | Four wheels -> upright kneeling stand (`0.84 m`), locked by RH-17 brakes |
| `04_skill4_back_to_four.mp4` | Slide 3 `[sim clip: getting up]` | Upright kneeling stand -> back onto four wheels |
| `05_handoff_lying_to_kneel_a0_a1_b.mp4` | Slide 17 (Test 2 Handoffs) | 3-way `A0 \| A1 \| B`: `V` pressed directly from lying flat (`A0` fails, `A1` rises first, `B` kneels directly) |
| `06_handoff_drive_to_kneel_a0_a1_b.mp4` | Slide 17 (Test 2 Handoffs) | 3-way `A0 \| A1 \| B`: `V` pressed mid-drive at `+0.75 m/s` (`A0` `32.9°` jolt vs `A1` `3.5°` vs `B` `5.1°`) |
| `07_full_routine_2x_a0_a1_b.mp4` | Slide 18 (Test 3A Full Routine) | 3-way `A0 \| A1 \| B` (2x speed): complete 9-stage continuous chain (`A0` crashes at stage 6; `A1` & `B` finish) |
| `08_midmove_kneel_spam_a0_a1_b.mp4` | Slide 18 (Test 3B Changed Cmd) | 3-way `A0 \| A1 \| B`: blocked `A/D + Down` injected mid-kneel (`A0` crashes; `A1` & `B` recover) |
| `09_push_stand_240N_a1_vs_b.mp4` | Slide 19 (Test 3C Push) | 2-way `A1 \| B` (`240 N`, `180° Back`, DR `seed=1002`): `A1` tips (`35.6°`) while `B` holds (`16.2°`) |
| `10_push_kneel_70N_a0_a1_b.mp4` | Slide 19 (Test 3C Push) | 3-way `A0 \| A1 \| B` (`70 N`, `45°`, DR `seed=1000`): `A1` rigid wheel-lock tips while `A0` & `B` catch the shove |
| `11_failure_a1_guard_stall_vs_b.mp4` | Slide 21 (Analysis / Failures) | 2-way `A1 \| B` (2x speed, DR `seed=6`): `A1` stalls behind its own guard threshold while `B` glides through |
| `12_failure_b_dr_edge_case.mp4` | Slide 21 (Analysis / Failures) | Honest DR edge-case failure of `B` during kneel ascent (`seed=1`) |

## Reproduce

```bash
python scripts/record_ppt_videos.py
```
