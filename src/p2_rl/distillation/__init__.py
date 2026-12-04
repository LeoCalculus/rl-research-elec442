"""Method B: Single-policy distillation (Stage 1 BC -> Stage 2 DAgger -> Stage 3 PPO)."""

from .codec import (
  ACTION_DIM,
  CMD_DIM,
  CONT_ACTION_DIM,
  EXPERT_TO_INT,
  FRAME_DIM,
  INT_TO_EXPERT,
  build_student_obs,
  decode_control,
  encode_control,
  encode_user_cmd,
)
from .student_controller import StudentController, find_default_student_checkpoint
from .teacher_align import AlignedA1Teacher

__all__ = [
  "ACTION_DIM",
  "AlignedA1Teacher",
  "CMD_DIM",
  "CONT_ACTION_DIM",
  "EXPERT_TO_INT",
  "FRAME_DIM",
  "INT_TO_EXPERT",
  "StudentController",
  "build_student_obs",
  "decode_control",
  "encode_control",
  "encode_user_cmd",
  "find_default_student_checkpoint",
]
