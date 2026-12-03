"""Reference-trajectory command and fold-brake controller for Expert 3 (and Expert 4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import mujoco
import numpy as np
import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from p2_rl.p2.p2_constants import BODY_JOINTS, LEGS

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.sensor import ContactSensor

DEFAULT_REFERENCE = (
  Path(__file__).resolve().parents[1] / "p2" / "data" / "kneel_reference.npz"
)


@dataclass(kw_only=True)
class TransformCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  reference_path: Path = DEFAULT_REFERENCE
  direction: Literal["forward", "reverse"] = "forward"
  """forward: four-feet -> kneel stand (Expert 3); reverse: kneel -> four-feet (Expert 4)."""
  legs: tuple[str, ...] = LEGS
  fold_joint_names: tuple[str, ...] = BODY_JOINTS
  wheel_sensor_name: str = "wheel_ground_contact"
  playback_speed: float = 1.0
  """Phase playback multiplier (e.g. 1.0 for forward, 0.7 for reverse)."""
  ready_time: float = 0.3
  """Seconds spent braked at the start stance before releasing brakes."""
  settle_time: float = 0.5
  """Seconds spent at the end phase before engaging brakes."""
  brake_tolerance: float = 0.025
  """Fold angle tolerance (rad) required to engage brakes after settle_time."""
  brake_timeout: float = 2.0
  """Maximum extra seconds after settle_time before forcing brakes on."""
  contact_window: float = 0.2
  """Window (s) over which a wheel must stay grounded in reference to be required."""

  def build(self, env: ManagerBasedRlEnv) -> TransformCommand:
    return TransformCommand(self, env)


class TransformCommand(CommandTerm):
  """Play back a recorded kneel transformation reference and toggle RH-17 fold brakes.

  Outputs a 3D command vector [phase / duration, target_form, braked]:
    - target_form = 1.0 for Expert 3 (four-feet -> kneel stand)
    - target_form = 0.0 for Expert 4 (kneel stand -> four-feet)
  """

  cfg: TransformCommandCfg

  def __init__(self, cfg: TransformCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    if not Path(cfg.reference_path).exists():
      raise FileNotFoundError(
        f"Transform reference not found at {cfg.reference_path}. "
        "Run scripts/build_kneel_reference.py first."
      )

    self.robot: Entity = env.scene[cfg.entity_name]
    data = np.load(cfg.reference_path)
    joint_names = self.robot.joint_names
    self.row_time = float(data["step"])
    rows = len(data["root_height"])
    self.duration = (rows - 1) * self.row_time
    self.is_forward = cfg.direction == "forward"
    self.target_form_val = 1.0 if self.is_forward else 0.0

    def _joint_table(table: np.ndarray, table_names: np.ndarray) -> torch.Tensor:
      """Expand motor/state joint table to all robot joints with four-bar followers."""
      full = np.zeros((rows, len(joint_names)), dtype=np.float32)
      for col, name in enumerate(table_names):
        name_str = str(name)
        if name_str in joint_names:
          full[:, joint_names.index(name_str)] = table[:, col]
      for idx, name in enumerate(joint_names):
        if name.endswith("_auto_knee_linkage"):
          knee = name.replace("_auto_knee_linkage", "_knee_motor")
          full[:, idx] = full[:, joint_names.index(knee)]
        elif name.endswith("_auto_pushrod_linkage"):
          knee = name.replace("_auto_pushrod_linkage", "_knee_motor")
          full[:, idx] = -full[:, joint_names.index(knee)]
      return torch.tensor(full, device=self.device, dtype=torch.float32)

    def _table(key: str) -> torch.Tensor:
      return torch.tensor(data[key], device=self.device, dtype=torch.float32)

    # Smoothed PD motor targets (zero-action feedforward) and actual reference states.
    self.target_rows = _joint_table(data["joint_pos"], data["joint_names"])
    self.actual_rows = _joint_table(data["joint_pos_actual"], data["joint_names"])
    self.state_rows = _joint_table(data["state_joint_pos"], data["state_joint_names"])
    self.height_rows = _table("root_height")
    self.quat_rows = _table("root_quat")
    self.gravity_rows = _table("gravity")
    self.com_rows = _table("com_offset")

    # Require wheel contact only where the reference stays continuously grounded over window.
    contact = torch.tensor(data["contact"], device=self.device, dtype=torch.float32)
    reach = max(1, int(round(cfg.contact_window / self.row_time)))
    padded = torch.nn.functional.pad(contact.T[None], (reach, reach), mode="replicate")
    self.support_rows = (
      -torch.nn.functional.max_pool1d(-padded, 2 * reach + 1, stride=1)[0].T > 0.5
    )

    # Align contact sensor body order with reference wheel order (4 main + 4 aux).
    sensor: ContactSensor = env.scene[cfg.wheel_sensor_name]
    sensed = [name.split("/")[-1] for name in sensor.primary_names]
    wanted = [str(name).removesuffix("_collision") for name in data["wheel_names"]]
    self.sensor_order = torch.tensor(
      [sensed.index(name) for name in wanted], device=self.device, dtype=torch.long
    )
    self.wheel_sensor = sensor

    self.fold_ids, _ = self.robot.find_joints(cfg.fold_joint_names, preserve_order=True)
    self.wheel_sites, _ = self.robot.find_sites(
      [f"{leg}_foot" for leg in cfg.legs], preserve_order=True
    )

    # Per-env RH-17 mechanical brake equalities (expanded so each env locks at its own angle).
    model = env.sim.mj_model
    self.brake_ids = torch.tensor(
      [
        mujoco.mj_name2id(
          model, mujoco.mjtObj.mjOBJ_EQUALITY, f"{cfg.entity_name}/brake_{name}"
        )
        for name in cfg.fold_joint_names
      ],
      device=self.device,
      dtype=torch.long,
    )
    assert (self.brake_ids >= 0).all(), "Missing brake_<fold> equality in compiled model."
    env.sim.expand_model_fields(("eq_data",))

    # Per-env phase, brake state, dwell timer, and initial heading (for yaw-drift penalty).
    self.phase = torch.zeros(self.num_envs, device=self.device)
    self.target_form = torch.full((self.num_envs,), self.target_form_val, device=self.device)
    self.braked = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
    self.timer = torch.zeros(self.num_envs, device=self.device)
    self.init_heading = torch.tensor([1.0, 0.0], device=self.device).expand(
      self.num_envs, 2
    ).clone()
    self._just_reset = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    self.metrics["height_error"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["fold_error"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["roll_deg"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["progress"] = torch.zeros(self.num_envs, device=self.device)

  ##
  # Interpolation helpers and reference properties
  ##

  def _interp_rows(
    self, rows: torch.Tensor, phase: torch.Tensor | None = None
  ) -> torch.Tensor:
    p = (self.phase if phase is None else phase).clamp(0.0, self.duration) / self.row_time
    idx = p.floor().long().clamp(0, len(rows) - 2)
    alpha = p - idx
    if rows.dim() > 1:
      alpha = alpha[:, None]
    return rows[idx] + alpha * (rows[idx + 1] - rows[idx])

  @property
  def command(self) -> torch.Tensor:
    """3D policy command: [phase / duration, target_form, braked]."""
    return torch.stack(
      [self.phase / self.duration, self.target_form, self.braked.float()], dim=-1
    )

  @property
  def target_joint_pos(self) -> torch.Tensor:
    """Smoothed motor target joint angles at current phase (zero-action feedforward)."""
    return self._interp_rows(self.target_rows)

  @property
  def actual_joint_pos(self) -> torch.Tensor:
    """Actual reference joint angles at current phase (used by posture tracking rewards)."""
    return self._interp_rows(self.actual_rows)

  @property
  def height_reference(self) -> torch.Tensor:
    return self._interp_rows(self.height_rows)

  @property
  def gravity_reference(self) -> torch.Tensor:
    """Unit gravity vector in base_link frame along the reference (handles >90 deg pitch)."""
    g = self._interp_rows(self.gravity_rows)
    return g / g.norm(dim=-1, keepdim=True).clamp(min=1e-6)

  @property
  def com_offset_reference(self) -> torch.Tensor:
    return self._interp_rows(self.com_rows)

  @property
  def base_height(self) -> torch.Tensor:
    return self.robot.data.root_link_pos_w[:, 2] - self._env.scene.env_origins[:, 2]

  @property
  def heading(self) -> torch.Tensor:
    """Gimbal-lock-free horizontal heading (cos_h, sin_h) from base_link's Y-axis.

    The base Y-axis remains horizontal even when base_link pitches past 90 deg.
    """
    quat = self.robot.data.root_link_quat_w
    w, x, y, z = quat.unbind(dim=-1)
    y_axis = torch.stack(
      [2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z)], dim=-1
    )
    y_axis = y_axis / y_axis.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return torch.stack([y_axis[:, 1], -y_axis[:, 0]], dim=-1)

  def to_heading_frame(self, vec_xy: torch.Tensor) -> torch.Tensor:
    cos_h, sin_h = self.heading.unbind(dim=-1)
    return torch.stack(
      [cos_h * vec_xy[:, 0] + sin_h * vec_xy[:, 1], -sin_h * vec_xy[:, 0] + cos_h * vec_xy[:, 1]],
      dim=-1,
    )

  @property
  def com_offset(self) -> torch.Tensor:
    """Horizontal COM offset from the 4 main wheels in the gimbal-free heading frame."""
    com_xy = self.robot.data.data.subtree_com[:, self.robot.indexing.root_body_id, :2]
    wheel_center = self.robot.data.site_pos_w[:, self.wheel_sites, :2].mean(dim=1)
    return self.to_heading_frame(com_xy - wheel_center)

  @property
  def front_wheel_vel_xy(self) -> torch.Tensor:
    """Mean horizontal velocity of the two front main wheels in heading frame."""
    front = self.robot.data.site_lin_vel_w[:, self.wheel_sites[:2], :2].mean(dim=1)
    return self.to_heading_frame(front)

  @property
  def wheel_contact(self) -> torch.Tensor:
    """Boolean ground contact mask for all 8 wheels (4 main + 4 aux)."""
    found = self.wheel_sensor.data.found
    assert found is not None
    return found[:, self.sensor_order] > 0

  @property
  def support_wanted(self) -> torch.Tensor:
    row = (self.phase.clamp(0.0, self.duration) / self.row_time).round().long()
    return self.support_rows[row]

  @property
  def supported(self) -> torch.Tensor:
    """True while every wheel supporting the reference at this phase touches the ground."""
    return torch.all(self.wheel_contact | ~self.support_wanted, dim=-1)

  @property
  def at_goal_end(self) -> torch.Tensor:
    eps = 1e-4
    return (
      (self.phase >= self.duration - eps)
      if self.is_forward
      else (self.phase <= eps)
    )

  @property
  def at_start_end(self) -> torch.Tensor:
    eps = 1e-4
    return (
      (self.phase <= eps)
      if self.is_forward
      else (self.phase >= self.duration - eps)
    )

  ##
  # Mechanical brake control and reset synchronization
  ##

  def _set_brakes(self, env_ids: torch.Tensor, engaged: bool) -> None:
    if len(env_ids) == 0:
      return
    sim = self._env.sim
    rows = env_ids[:, None].long()
    if engaged:
      # Lock each fold joint at its current physical angle (equality holds q = eq_data[0]).
      angle = self.robot.data.joint_pos[env_ids][:, self.fold_ids]
      sim.model.eq_data[rows, self.brake_ids, 0] = angle
    sim.data.eq_active[rows, self.brake_ids] = engaged
    self.braked[env_ids] = engaged
    self.timer[env_ids] = 0.0

  def state_at(
    self, phase: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return reference (joint_pos, root_height, root_quat) at the nearest row."""
    row = (phase.clamp(0.0, self.duration) / self.row_time).round().long()
    return self.state_rows[row], self.height_rows[row], self.quat_rows[row]

  def start_at_phase(
    self,
    env_ids: torch.Tensor,
    phase: torch.Tensor,
    braked: torch.Tensor,
    init_yaw: torch.Tensor,
  ) -> None:
    """Sync phase, brake state, and episode reference heading right after pose reset."""
    self.phase[env_ids] = phase.clamp(0.0, self.duration)
    self.target_form[env_ids] = self.target_form_val
    self.init_heading[env_ids] = torch.stack(
      [torch.cos(init_yaw), torch.sin(init_yaw)], dim=-1
    )
    self.timer[env_ids] = 0.0
    self._just_reset[env_ids] = True
    self._set_brakes(env_ids[braked], True)
    self._set_brakes(env_ids[~braked], False)

  ##
  # CommandManager lifecycle hooks
  ##

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    # Single-direction expert: target_form is fixed (1.0 for E3, 0.0 for E4).
    self.target_form[env_ids] = self.target_form_val

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    if env_ids is not None:
      self._just_reset[env_ids] = False
      return

    dt = self._env.step_dt
    active = ~self._just_reset
    everyone = torch.arange(self.num_envs, device=self.device)

    # 1. At start stance (braked): dwell for ready_time, then release brakes to begin.
    waiting_start = active & self.braked & self.at_start_end
    self.timer[:] = torch.where(waiting_start, self.timer + dt, self.timer)
    release_mask = waiting_start & (self.timer >= self.cfg.ready_time)
    self._set_brakes(everyone[release_mask], False)

    # 2. Unbraked: advance phase monotonically toward the goal end.
    moving = active & ~self.braked
    sign = 1.0 if self.is_forward else -1.0
    next_phase = (self.phase + sign * self.cfg.playback_speed * dt).clamp(
      0.0, self.duration
    )
    self.phase[:] = torch.where(moving, next_phase, self.phase)

    # 3. Arrived at goal end while unbraked: settle, then engage brakes once folds align.
    arrived = moving & self.at_goal_end
    self.timer[:] = torch.where(
      arrived, self.timer + dt, torch.where(moving, torch.zeros_like(self.timer), self.timer)
    )
    fold_err = (self.robot.data.joint_pos - self.actual_joint_pos)[:, self.fold_ids].abs()
    in_shape = torch.all(fold_err < self.cfg.brake_tolerance, dim=1)
    settled = self.timer >= self.cfg.settle_time
    timed_out = self.timer >= self.cfg.settle_time + self.cfg.brake_timeout
    engage_mask = arrived & ((settled & in_shape) | timed_out)
    self._set_brakes(everyone[engage_mask], True)

    self._just_reset.zero_()

  def _update_metrics(self) -> None:
    denom = self._env.max_episode_length
    self.metrics["height_error"] += (self.base_height - self.height_reference).abs() / denom
    fold_err = (
      (self.robot.data.joint_pos - self.actual_joint_pos)[:, self.fold_ids]
      .abs()
      .mean(dim=1)
    )
    self.metrics["fold_error"] += fold_err / denom
    g_y = self.robot.data.projected_gravity_b[:, 1].clamp(-1.0, 1.0)
    self.metrics["roll_deg"] += torch.rad2deg(torch.arcsin(g_y.abs())) / denom
    prog = (self.phase / self.duration) if self.is_forward else (1.0 - self.phase / self.duration)
    self.metrics["progress"] += prog / denom
