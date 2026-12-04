"""Record all ELEC 442 presentation & analysis MP4 clips into <repo_root>/video/.

Uses the exact same BenchRunner physics, DR seeds, noisy proprioception, and OOD
push pulses as the 1,248-trial benchmark, rendered offscreen with MuJoCo's full
visual robot meshes, smooth tracking camera, 3D push force arrows, and PowerPoint-
compatible H.264 (yuv420p) encoding.

Usage:
  python scripts/record_ppt_videos.py                  # record all 12 clips
  python scripts/record_ppt_videos.py --only 01 09     # record selected clips
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import time

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from p2_rl.benchmark.harness import BenchRunner, PushPulse
from p2_rl.p2.p2_constants import PRONE_HEIGHT, STAND_HEIGHT
from p2_rl.statemachine.a0_fsm import UserCommand
from p2_rl.statemachine.p2_plant import POLICY_DT


REPO_ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = REPO_ROOT / "video"
FPS = 50 # exact 1x match to 50 Hz policy rate

# Palette matching the ELEC 442 slide deck (dark header bar + method accent pills)
HEADER_H = 62
BG_HEADER = (15, 18, 26)
TEXT_LIGHT = (242, 245, 250)
TEXT_MUTED = (165, 175, 192)
METHOD_META = {
  "a0": ("A0 · Command-Only FSM", (204, 58, 48)),
  "a1": ("A1 · Guarded FSM", (38, 122, 186)),
  "b":  ("B · Single Student MLP", (34, 146, 86)),
}


##
# Font loader + crisp PIL HUD overlay helpers
##

def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
  candidates = (
    [
      "C:/Windows/Fonts/segoeuib.ttf",
      "C:/Windows/Fonts/arialbd.ttf",
      "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    if bold
    else [
      "C:/Windows/Fonts/segoeui.ttf",
      "C:/Windows/Fonts/arial.ttf",
      "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
  )
  for path in candidates:
    if Path(path).exists():
      try:
        return ImageFont.truetype(path, size=size)
      except OSError:
        pass
  return ImageFont.load_default()


FONT_TITLE = _load_font(22, bold=True)
FONT_SUB = _load_font(16, bold=False)
FONT_BANNER = _load_font(20, bold=True)
FONT_BADGE = _load_font(18, bold=True)


def _add_panel_hud(
  rgb: np.ndarray,
  title: str,
  accent: tuple[int, int, int],
  telemetry: str,
  banner: tuple[str, tuple[int, int, int]] | None = None,
) -> np.ndarray:
  """Attach a sleek dark header bar and optional event banner to one rendered frame."""
  h, w, _ = rgb.shape
  canvas = Image.new("RGB", (w, h + HEADER_H), BG_HEADER)
  canvas.paste(Image.fromarray(rgb), (0, HEADER_H))
  draw = ImageDraw.Draw(canvas)

  # Top color accent stripe + method title + right-aligned telemetry
  draw.rectangle([0, 0, w, 5], fill=accent)
  draw.rounded_rectangle([12, 13, 22, 49], radius=3, fill=accent)
  draw.text((32, 12), title, fill=TEXT_LIGHT, font=FONT_TITLE)
  draw.text((32, 39), telemetry, fill=TEXT_MUTED, font=FONT_SUB)

  # Optional floating event pill (e.g. "V PRESSED (KNEEL)", "PUSH 240 N (90 deg)", "FAILED")
  if banner is not None:
    b_text, b_color = banner
    bbox = draw.textbbox((0, 0), b_text, font=FONT_BANNER)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 14, 7
    x0 = w - tw - pad_x * 2 - 14
    y0 = HEADER_H + 14
    draw.rounded_rectangle(
      [x0, y0, x0 + tw + pad_x * 2, y0 + th + pad_y * 2],
      radius=8,
      fill=b_color,
    )
    draw.text((x0 + pad_x, y0 + pad_y - 2), b_text, fill=(255, 255, 255), font=FONT_BANNER)

  return np.asarray(canvas, dtype=np.uint8)


def _stamp_clip_footer(frame: np.ndarray, text: str) -> np.ndarray:
  """Draw a subtle dark caption bar across the bottom of a multi-panel frame."""
  h, w, _ = frame.shape
  foot_h = 34
  canvas = Image.new("RGB", (w, h + foot_h), (12, 15, 22))
  canvas.paste(Image.fromarray(frame), (0, 0))
  draw = ImageDraw.Draw(canvas)
  bbox = draw.textbbox((0, 0), text, font=FONT_BADGE)
  tw = bbox[2] - bbox[0]
  draw.text(((w - tw) // 2, h + 6), text, fill=(225, 232, 242), font=FONT_BADGE)
  return np.asarray(canvas, dtype=np.uint8)


##
# Offscreen MuJoCo renderer with smooth tracking camera & 3D push arrow
##

def _add_3d_push_arrow(
  scene: mujoco.MjvScene,
  base_pos: np.ndarray,
  fx: float,
  fy: float,
) -> None:
  """Inject a bright red 3D force arrow into scene pointing at base_link."""
  if scene.ngeom >= scene.maxgeom:
    return
  mag = math.hypot(fx, fy)
  if mag < 1e-3:
    return
  ux, uy = fx / mag, fy / mag
  arrow_len = 0.55
  # Start behind the push direction and point directly into the robot torso.
  p_to = np.array([base_pos[0], base_pos[1], base_pos[2] + 0.08], dtype=np.float64)
  p_from = np.array(
    [p_to[0] - ux * arrow_len, p_to[1] - uy * arrow_len, p_to[2]], dtype=np.float64
  )
  g = scene.geoms[scene.ngeom]
  mujoco.mjv_initGeom(
    g,
    mujoco.mjtGeom.mjGEOM_ARROW,
    np.zeros(3),
    np.zeros(3),
    np.eye(3).ravel(),
    np.array([0.95, 0.16, 0.16, 0.95], dtype=np.float32),
  )
  mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.026, p_from, p_to)
  scene.ngeom += 1


@dataclass
class SegmentSpec:
  dur_s: float
  cmd: UserCommand
  label: str = ""
  allow_kneel: bool = False
  push: PushPulse | None = None


def _record_single_run(
  runner: BenchRunner,
  renderer: mujoco.Renderer,
  method: str,
  scenario: str,
  segments: list[SegmentSpec],
  seed: int = 0,
  enable_dr: bool = False,
  title_override: str | None = None,
  accent_override: tuple[int, int, int] | None = None,
  cam_azimuth: float = 132.0,
  cam_elevation: float = -18.0,
  cam_distance: float = 2.05,
  frame_stride: int = 1,
) -> list[np.ndarray]:
  """Simulate one episode and return a list of HUD-annotated RGB frames."""
  runner.reset_trial(method, scenario, seed=seed, enable_dr=enable_dr)
  ctrl_obj = runner._controller(method)
  plant = runner.plant

  title, accent = METHOD_META[method]
  if title_override is not None:
    title = title_override
  if accent_override is not None:
    accent = accent_override

  cam = mujoco.MjvCamera()
  mujoco.mjv_defaultCamera(cam)
  cam.azimuth = cam_azimuth
  cam.elevation = cam_elevation
  cam.distance = cam_distance
  look = np.array([plant.data.qpos[0], plant.data.qpos[1], max(0.32, plant.base_height)], dtype=np.float64)
  cam.lookat[:] = look

  frames: list[np.ndarray] = []
  sim_t = 0.0
  crashed = False
  nan_stop = False
  global_tick = 0

  for seg in segments:
    steps = int(round(seg.dur_s / POLICY_DT))
    push = seg.push
    p_start = int(round(push.start_s / POLICY_DT)) if push is not None else -1
    p_end = p_start + max(1, int(round(push.duration_s / POLICY_DT))) if push is not None else -1
    # Keep visual arrow & flash banner slightly longer (0.45 s) so viewers catch it clearly.
    p_vis_end = p_start + int(round(0.45 / POLICY_DT)) if push is not None else -1
    push_fx, push_fy = 0.0, 0.0

    for i in range(steps):
      step_cmd = (
        seg.cmd
        if i == 0
        else UserCommand(
          target_height=seg.cmd.target_height,
          forward_vel=seg.cmd.forward_vel,
          yaw_rate=seg.cmd.yaw_rate,
        )
      )

      if push is not None:
        if i == p_start:
          cos_h, sin_h = runner._heading_xy()
          ang = math.radians(push.angle_deg)
          ca, sa = math.cos(ang), math.sin(ang)
          dx = cos_h * ca - sin_h * sa
          dy = sin_h * ca + cos_h * sa
          push_fx, push_fy = push.force_n * dx, push.force_n * dy
          plant.set_push_force(push_fx, push_fy)
        elif i == p_end:
          plant.clear_push_force()

      if not nan_stop:
        plant.refresh_tick_proprio(runner._obs_rng)
        ctrl = ctrl_obj.step(step_cmd, dt=POLICY_DT)
        plant.step_50hz_logged(ctrl)
        sim_t += POLICY_DT
        if np.isnan(plant.data.qpos).any() or np.isnan(plant.data.qvel).any():
          nan_stop = True
          crashed = True
          plant.clear_push_force()
        elif (
          abs(plant.roll_deg) > 30.0
          or plant.base_height < 0.10
          or (not seg.allow_kneel and plant.tilt_deg > 35.0)
          or (seg.allow_kneel and plant.tilt_deg > 135.0)
        ):
          crashed = True

      # Smoothly track robot XY and height so tall upright kneel stays centered in frame.
      pos = plant.data.qpos[0:3]
      target_look = np.array([pos[0], pos[1], max(0.32, min(0.62, float(pos[2]) * 0.72 + 0.08))])
      look = 0.88 * look + 0.12 * target_look
      cam.lookat[:] = look

      if global_tick % frame_stride == 0:
        renderer.update_scene(plant.data, camera=cam)
        show_arrow = push is not None and p_start <= i < p_vis_end and not nan_stop
        if show_arrow:
          _add_3d_push_arrow(renderer.scene, pos, push_fx, push_fy)
        rgb = renderer.render()

        telem = (
          f"t={sim_t:4.1f}s | z={plant.base_height:.2f}m | "
          f"roll={plant.roll_deg:+4.1f} deg | brk={'LOCK' if plant.braked else 'OPEN'}"
        )
        banner: tuple[str, tuple[int, int, int]] | None = None
        if crashed:
          banner = ("TIPPED / FAILED", (192, 42, 42))
        elif show_arrow and push is not None:
          banner = (f"PUSH {int(push.force_n)} N ({int(push.angle_deg)} deg)", (210, 42, 42))
        elif seg.label:
          banner = (seg.label, (48, 58, 78))

        frames.append(_add_panel_hud(rgb, title, accent, telem, banner=banner))

      global_tick += 1
    plant.clear_push_force()

  return frames


def _save_mp4(path: Path, frames: list[np.ndarray], fps: int = FPS) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  with imageio.get_writer(
    str(path),
    fps=fps,
    codec="libx264",
    quality=8,
    pixelformat="yuv420p",
    macro_block_size=2,
  ) as writer:
    for fr in frames:
      writer.append_data(fr)


def _hstack_panels(panel_lists: list[list[np.ndarray]], footer: str | None = None) -> list[np.ndarray]:
  """Horizontally concatenate 2 or 3 synchronized panel frame lists with thin dividers."""
  n = min(len(p) for p in panel_lists)
  h = panel_lists[0][0].shape[0]
  divider = np.full((h, 4, 3), 26, dtype=np.uint8)
  out: list[np.ndarray] = []
  for i in range(n):
    chunks = []
    for j, pl in enumerate(panel_lists):
      if j > 0:
        chunks.append(divider)
      chunks.append(pl[i])
    merged = np.concatenate(chunks, axis=1)
    if footer:
      merged = _stamp_clip_footer(merged, footer)
    out.append(merged)
  return out


##
# All 12 PPT video clip recipes
##

def record_all(only: set[str] | None = None) -> None:
  t_all = time.perf_counter()
  VIDEO_DIR.mkdir(parents=True, exist_ok=True)
  runner = BenchRunner(device="cpu", visuals=True)

  # Separate offscreen renderers sized cleanly for 1-panel (16:9), 2-panel, and 3-panel videos.
  rend_1p = mujoco.Renderer(runner.plant.model, height=658, width=1280) # +62 header = 1280x720
  rend_2p = mujoco.Renderer(runner.plant.model, height=624, width=720)  # 1444x720 w/ footer
  rend_3p = mujoco.Renderer(runner.plant.model, height=552, width=636)  # 1916x648 w/ footer

  def _want(cid: str) -> bool:
    return only is None or cid in only

  def _log(cid: str, fname: str, frames: list[np.ndarray], t0: float) -> None:
    mb = (VIDEO_DIR / fname).stat().st_size / (1024 * 1024)
    print(
      f"  [{cid}] {fname:<44s} | {len(frames):4d} frames ({len(frames)/FPS:4.1f}s) "
      f"| {mb:4.1f} MB | {time.perf_counter()-t0:.1f}s",
      flush=True,
    )

  try:
    # 01: Slide 3 / Skill 1 — Stand up
    if _want("01"):
      t0 = time.perf_counter()
      segs = [
        SegmentSpec(0.6, UserCommand(target_height=PRONE_HEIGHT), "Lying Flat (0.185 m)"),
        SegmentSpec(2.8, UserCommand(target_height=STAND_HEIGHT, height_input=True), "Stand Up (0.45 m)"),
        SegmentSpec(2.2, UserCommand(target_height=0.30, height_input=True), "Mid Height (0.30 m)"),
        SegmentSpec(2.4, UserCommand(target_height=PRONE_HEIGHT, height_input=True), "Back to Prone"),
      ]
      fr = _record_single_run(
        runner, rend_1p, "a1", "prone", segs,
        title_override="Skill 1 · Stand Up (Expert 1)",
        accent_override=(68, 178, 214),
        cam_azimuth=128.0, cam_elevation=-15.0, cam_distance=1.85,
      )
      _save_mp4(VIDEO_DIR / "01_skill1_stand_up.mp4", fr)
      _log("01", "01_skill1_stand_up.mp4", fr, t0)

    # 02: Slide 3 / Skill 2 — Drive
    if _want("02"):
      t0 = time.perf_counter()
      segs = [
        SegmentSpec(2.4, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.80), "Forward (+0.80 m/s)"),
        SegmentSpec(2.2, UserCommand(target_height=STAND_HEIGHT, yaw_rate=1.20), "Rotate in Place"),
        SegmentSpec(2.4, UserCommand(target_height=0.33, forward_vel=0.60, yaw_rate=-0.85), "Curve + Lower (0.33 m)"),
        SegmentSpec(1.6, UserCommand(target_height=0.33, stop_input=True), "Sudden Stop"),
      ]
      fr = _record_single_run(
        runner, rend_1p, "a1", "drive", segs,
        title_override="Skill 2 · Drive (Expert 2)",
        accent_override=(68, 178, 214),
        cam_azimuth=135.0, cam_elevation=-20.0, cam_distance=2.15,
      )
      _save_mp4(VIDEO_DIR / "02_skill2_drive.mp4", fr)
      _log("02", "02_skill2_drive.mp4", fr, t0)

    # 03: Slide 3 [sim clip: kneeling] / Skill 3 — Kneel upright
    if _want("03"):
      t0 = time.perf_counter()
      segs = [
        SegmentSpec(0.6, UserCommand(target_height=STAND_HEIGHT), "Four Wheels (0.45 m)"),
        SegmentSpec(16.8, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), "Kneel Upright (V)", allow_kneel=True),
      ]
      fr = _record_single_run(
        runner, rend_1p, "a1", "stand", segs,
        title_override="Skill 3 · Kneel Upright (Expert 3)",
        accent_override=(68, 178, 214),
        cam_azimuth=118.0, cam_elevation=-14.0, cam_distance=2.10,
      )
      _save_mp4(VIDEO_DIR / "03_skill3_kneel_up.mp4", fr)
      _log("03", "03_skill3_kneel_up.mp4", fr, t0)

    # 04: Slide 3 [sim clip: getting up] / Skill 4 — Back to four wheels
    if _want("04"):
      t0 = time.perf_counter()
      segs = [
        SegmentSpec(0.6, UserCommand(target_height=STAND_HEIGHT), "Upright Kneel (Braked)", allow_kneel=True),
        SegmentSpec(26.5, UserCommand(target_height=STAND_HEIGHT, request_four_feet=True), "Back to Four Wheels (H)", allow_kneel=True),
      ]
      fr = _record_single_run(
        runner, rend_1p, "a1", "kneel", segs,
        title_override="Skill 4 · Back to Four Wheels (Expert 4)",
        accent_override=(68, 178, 214),
        cam_azimuth=118.0, cam_elevation=-14.0, cam_distance=2.10,
      )
      _save_mp4(VIDEO_DIR / "04_skill4_back_to_four.mp4", fr)
      _log("04", "04_skill4_back_to_four.mp4", fr, t0)

    # 05: Slide 17 / Test 2 Handoff — Lying flat -> Kneel (A0 vs A1 vs B)
    if _want("05"):
      t0 = time.perf_counter()
      segs = [
        SegmentSpec(0.5, UserCommand(target_height=PRONE_HEIGHT), "Lying Flat"),
        SegmentSpec(19.5, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), "V Pressed from Lying!", allow_kneel=True),
      ]
      panels = [
        _record_single_run(runner, rend_3p, m, "prone", segs, seed=0, enable_dr=False, cam_azimuth=122.0, cam_elevation=-16.0, cam_distance=2.15)
        for m in ("a0", "a1", "b")
      ]
      merged = _hstack_panels(panels, "Test 2 Handoff · Lying -> Kneel (A0 fails | A1 rises first | B kneels directly)")
      _save_mp4(VIDEO_DIR / "05_handoff_lying_to_kneel_a0_a1_b.mp4", merged)
      _log("05", "05_handoff_lying_to_kneel_a0_a1_b.mp4", merged, t0)

    # 06: Slide 17 / Test 2 Handoff — Driving -> Kneel (A0 huge 33 deg jolt vs A1 vs B)
    if _want("06"):
      t0 = time.perf_counter()
      segs = [
        SegmentSpec(2.0, UserCommand(target_height=0.35, forward_vel=0.75), "Driving +0.75 m/s"),
        SegmentSpec(19.5, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), "V Pressed Mid-Drive!", allow_kneel=True),
      ]
      panels = [
        _record_single_run(runner, rend_3p, m, "drive", segs, seed=0, enable_dr=False, cam_azimuth=130.0, cam_elevation=-18.0, cam_distance=2.25)
        for m in ("a0", "a1", "b")
      ]
      merged = _hstack_panels(panels, "Test 2 Handoff · Drive -> Kneel (A0: 32.9 deg jolt | A1: 3.5 deg | B: 5.1 deg)")
      _save_mp4(VIDEO_DIR / "06_handoff_drive_to_kneel_a0_a1_b.mp4", merged)
      _log("06", "06_handoff_drive_to_kneel_a0_a1_b.mp4", merged, t0)

    # 07: Slide 18 / Test 3A — Full 9-stage continuous routine (2x speed, 3-way)
    if _want("07"):
      t0 = time.perf_counter()
      segs = [
        SegmentSpec(2.6, UserCommand(target_height=STAND_HEIGHT, height_input=True), "1. Stand Up"),
        SegmentSpec(2.2, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.75), "2. Drive Fwd"),
        SegmentSpec(2.0, UserCommand(target_height=0.35, forward_vel=0.50, yaw_rate=0.90), "3. Curve + Lower"),
        SegmentSpec(1.6, UserCommand(target_height=STAND_HEIGHT, stop_input=True), "4. Stop"),
        SegmentSpec(20.0, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), "5. Kneel Up (V)", allow_kneel=True),
        SegmentSpec(2.2, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.30), "6. Upright Roll Fwd", allow_kneel=True),
        SegmentSpec(2.6, UserCommand(target_height=STAND_HEIGHT, forward_vel=-0.30), "7. Upright Roll Back", allow_kneel=True),
        SegmentSpec(27.5, UserCommand(target_height=STAND_HEIGHT, request_four_feet=True), "8. Return (H)", allow_kneel=True),
        SegmentSpec(2.2, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.60), "9. Drive Finish"),
      ]
      panels = [
        _record_single_run(
          runner, rend_3p, m, "prone", segs, seed=0, enable_dr=False,
          cam_azimuth=130.0, cam_elevation=-18.0, cam_distance=2.25, frame_stride=2,
        )
        for m in ("a0", "a1", "b")
      ]
      merged = _hstack_panels(panels, "Test 3A · Full 9-Stage Continuous Routine (2x Speed) — A0 crashes on stage 6 | A1 & B finish")
      _save_mp4(VIDEO_DIR / "07_full_routine_2x_a0_a1_b.mp4", merged)
      _log("07", "07_full_routine_2x_a0_a1_b.mp4", merged, t0)

    # 08: Slide 18 / Test 3B — Mid-move blocked keys during kneel (A0 vs A1 vs B)
    if _want("08"):
      t0 = time.perf_counter()
      segs = [
        SegmentSpec(5.0, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), "Kneeling Up (V)", allow_kneel=True),
        SegmentSpec(1.5, UserCommand(target_height=0.25, yaw_rate=1.20, height_input=True), "SPAM: A/D + Down!", allow_kneel=True),
        SegmentSpec(11.5, UserCommand(target_height=STAND_HEIGHT), "Continue Kneeling", allow_kneel=True),
      ]
      panels = [
        _record_single_run(runner, rend_3p, m, "stand", segs, seed=0, enable_dr=False, cam_azimuth=124.0, cam_elevation=-16.0, cam_distance=2.15)
        for m in ("a0", "a1", "b")
      ]
      merged = _hstack_panels(panels, "Test 3B · Command Changed Mid-Move (Blocked A/D + Down mid-kneel: A0 crashes | A1 & B recover)")
      _save_mp4(VIDEO_DIR / "08_midmove_kneel_spam_a0_a1_b.mp4", merged)
      _log("08", "08_midmove_kneel_spam_a0_a1_b.mp4", merged, t0)

    # 09: Slide 19 / Test 3C — OOD 240 N Backward Push while Standing (A1 pitches 35.6 deg vs B 16.2 deg, seed=1002, 180 deg)
    if _want("09"):
      t0 = time.perf_counter()
      segs = [
        SegmentSpec(
          3.6,
          UserCommand(target_height=STAND_HEIGHT, height_input=True),
          "Standing 0.45 m",
          push=PushPulse(start_s=0.60, duration_s=0.15, force_n=240.0, angle_deg=180.0),
        ),
      ]
      panels = [
        _record_single_run(runner, rend_2p, m, "stand", segs, seed=1002, enable_dr=True, cam_azimuth=115.0, cam_elevation=-16.0, cam_distance=2.10)
        for m in ("a1", "b")
      ]
      merged = _hstack_panels(panels, "Test 3C · OOD Push 240 N (0.15 s, 180 deg Back, DR seed=1002) — A1 tips 35.6 deg | B holds 16.2 deg")
      _save_mp4(VIDEO_DIR / "09_push_stand_240N_a1_vs_b.mp4", merged)
      _log("09", "09_push_stand_240N_a1_vs_b.mp4", merged, t0)

    # 10: Slide 19 / Test 3C — OOD 70 N Push while Upright Kneeling (A0 vs A1 vs B, seed=1000, 45 deg)
    if _want("10"):
      t0 = time.perf_counter()
      segs = [
        SegmentSpec(
          3.6,
          UserCommand(target_height=STAND_HEIGHT),
          "Upright Kneel 0.84 m",
          allow_kneel=True,
          push=PushPulse(start_s=0.60, duration_s=0.15, force_n=70.0, angle_deg=45.0),
        ),
      ]
      panels = [
        _record_single_run(runner, rend_3p, m, "kneel", segs, seed=1000, enable_dr=True, cam_azimuth=128.0, cam_elevation=-15.0, cam_distance=2.20)
        for m in ("a0", "a1", "b")
      ]
      merged = _hstack_panels(panels, "Test 3C · OOD Push 70 N (0.15 s, 45 deg, DR seed=1000) — A1 wheel-lock tips | A0 & B catch it")
      _save_mp4(VIDEO_DIR / "10_push_kneel_70N_a0_a1_b.mp4", merged)
      _log("10", "10_push_kneel_70N_a0_a1_b.mp4", merged, t0)

    # 11: Slide 21 Analysis / Failure Clip — A1 brittle guard stall under DR (seed=6) vs B gliding through
    if _want("11"):
      t0 = time.perf_counter()
      segs = [
        SegmentSpec(2.6, UserCommand(target_height=STAND_HEIGHT, height_input=True), "Stand Up"),
        SegmentSpec(2.2, UserCommand(target_height=STAND_HEIGHT, forward_vel=0.75), "Drive Fwd"),
        SegmentSpec(2.0, UserCommand(target_height=0.35, forward_vel=0.50, yaw_rate=0.90), "Curve"),
        SegmentSpec(1.6, UserCommand(target_height=STAND_HEIGHT, stop_input=True), "Stop"),
        SegmentSpec(21.0, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), "V Pressed (DR seed=6)", allow_kneel=True),
      ]
      panels = [
        _record_single_run(
          runner, rend_2p, m, "prone", segs, seed=6, enable_dr=True,
          cam_azimuth=130.0, cam_elevation=-18.0, cam_distance=2.20, frame_stride=2,
        )
        for m in ("a1", "b")
      ]
      merged = _hstack_panels(panels, "Failure Analysis · Brittle A1 Guard under DR (seed=6, 2x) — A1 stalls at guard | B finishes kneel")
      _save_mp4(VIDEO_DIR / "11_failure_a1_guard_stall_vs_b.mp4", merged)
      _log("11", "11_failure_a1_guard_stall_vs_b.mp4", merged, t0)

    # 12: Slide 21 Analysis / Failure Clip — Honest DR failure of B on kneel (seed=1)
    if _want("12"):
      t0 = time.perf_counter()
      segs = [
        SegmentSpec(0.5, UserCommand(target_height=STAND_HEIGHT), "Four Wheels (DR seed=1)"),
        SegmentSpec(17.5, UserCommand(target_height=STAND_HEIGHT, request_kneel=True), "Kneel Up (DR Failure Case)", allow_kneel=True),
      ]
      fr = _record_single_run(
        runner, rend_1p, "b", "stand", segs, seed=1, enable_dr=True,
        title_override="Failure Analysis · Student B DR Edge Case (seed=1)",
        cam_azimuth=118.0, cam_elevation=-14.0, cam_distance=2.10,
      )
      _save_mp4(VIDEO_DIR / "12_failure_b_dr_edge_case.mp4", fr)
      _log("12", "12_failure_b_dr_edge_case.mp4", fr, t0)

  finally:
    rend_1p.close()
    rend_2p.close()
    rend_3p.close()

  print(f"\n[DONE] Video recording finished in {time.perf_counter()-t_all:.1f}s -> {VIDEO_DIR}", flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Record ELEC 442 PPT video clips into video/.")
  parser.add_argument("--only", nargs="+", default=None, help="Clip IDs to record, e.g. 01 09 10.")
  args = parser.parse_args()
  record_all(only=set(args.only) if args.only else None)
