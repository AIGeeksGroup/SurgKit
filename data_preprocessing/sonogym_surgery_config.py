"""GR00T-H modality configuration for SonoGym Task 3 (Ultrasound-Guided Surgery).

State embeds:
- joint_angles (7D): drill-arm joint angles
- task_state (7D): official SonoGym ultrasound-tracked probe-to-drill relative pose [pos(3), quat(4)]
  (essential because US_slicer does not render the drill inside the static US volume)
- eef_pose (7D): pass-through drill-tip base-frame pose for REL_XYZ_ROT6D Copy-EEF

Note: Set state dropout to 0.0 during Task 3 fine-tuning so task_state is not masked out.
"""
import os

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)

ACTION_HORIZON = int(os.environ.get("SONOGYM_ACTION_HORIZON", "16"))

sonogym_surgery_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["tpv_camera", "wrist_camera", "ultrasound"],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=["joint_angles", "task_state", "eef_pose"],
        mean_std_embedding_keys=["joint_angles", "task_state"],
        pass_through_keys=["eef_pose"],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(1, ACTION_HORIZON + 1)),
        modality_keys=["eef_pose"],
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.REL_XYZ_ROT6D,
                type=ActionType.EEF,
                format=ActionFormat.XYZ_ROT6D,
                state_key="eef_pose",
                normalization_type="temporal_meanstd",
                input_rotation_format="quat",
                input_quat_order="xyzw",
                reference_rotation_format="quat",
                reference_quat_order="xyzw",
            ),
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["task"],
    ),
}

register_modality_config(sonogym_surgery_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
