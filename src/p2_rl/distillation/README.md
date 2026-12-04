# Distillation

The A1 state machine (four experts + kneel reference + phase clock + guards) is distilled into
one Student MLP (Method B). The Student sees 5 frames of 50D proprioception plus the 5D user
command `[target_height, forward_vel, yaw_rate, target_posture, stop_flag]` and outputs 20
joint targets and a brake output. It has no expert, no phase clock and no state machine, and it
cannot observe the arm joints or the brake state.

## Stage 1: behaviour cloning

The A1 state machine runs headless with randomised user commands and the command / output
pairs are recorded. An MLP with the same structure as the PPO config (512-256-128 ELU) is
trained on them.

```
python -m p2_rl.distillation.collect_data
python -m p2_rl.distillation.mlp.train_bc
```

Result: `mlp/checkpoint/student_bc_{best,last}.pt`. On its own this Student stands, drives and
rolls upright, but cannot kneel up or return (3 of 9 closed-loop tasks).

## Stage 2: DAgger

The Student drives the robot and a labelling Teacher says what A1 would have done in every
state the Student reaches. Run in two passes:

```
python -m p2_rl.distillation.mlp.train_dagger --rounds 30 --episodes-per-round 64 --workers 24 \
  --beta-rounds 6 --updates-per-round 400 --batch-size 2048 --lr 3e-4 \
  --init-ckpt src/p2_rl/distillation/mlp/checkpoint/student_bc_last.pt

python -m p2_rl.distillation.mlp.train_dagger --rounds 20 --episodes-per-round 64 --workers 24 \
  --beta-rounds 0 --updates-per-round 400 --batch-size 2048 --lr 1e-4 \
  --init-ckpt <student_dagger_last.pt of the first pass> --output-dir <new dir>
```

Result: `mlp/checkpoint/student_dagger_{best,last}.pt`. 9 of 9 closed-loop tasks without
randomisation, about 94% of randomised trials (BC: 32%).

### The labelling Teacher (`teacher_align.py`)

A1 cannot label for DAgger as it is: its phase clock and guards assume the robot did what A1
said, so once the Student drives, the same observation gets contradictory labels and training
collapses. `AlignedA1Teacher` is A1 with these differences (A1 itself is unchanged):

* **Phase follows the robot.** The kneel / return phase is matched to the robot's pose on the
  kneel reference. It advances at the trained speed (1.0x up, 0.6x down) while the robot
  follows, and waits a bounded lead ahead of a robot that lags.
* **The lead is at least 8 deg of joint motion** (capped at 1 s). On slow stretches of the
  path a fixed time lead is a smaller step than the Student's own error and the Student stops
  there. Do not raise this much: at 12 deg / 2 s the Student tips over at the start of the
  return.
* **Guards do not deadlock.** The Teacher's own brake decision counts for "transform
  finished", not the brake state the Student produced.
* **A kneel request joins the kneel path at the nearest phase** once the robot is at rest,
  from any four-feet stance. A1 rises to 0.45 m first and lowers again; the Student cannot tell
  those two modes apart. The Student therefore kneels directly from prone or a low stance.

Under brake, the fold label is a fixed hold target (`codec.hold_fold_target`), not the
current fold angle.

## Running the Student

`StudentController` has the same `reset()` / `step(user_cmd)` interface as the state machines
and loads the newest checkpoint it finds (PPO, then DAgger, then BC). Its brake output goes
through a hysteresis (closes above 0.7, opens below 0.3), which cuts brake chatter during a
return from about 60 switches to about 8 with the same pass rate.

## Known limits

* Return to four feet is the weakest task (about 25-29 of 32 randomised trials).
* The best-checkpoint choice in `train_dagger` uses one un-randomised trial per task, so
  `best` and `last` are within noise of each other.


