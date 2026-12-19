"""GR00T-H modality configuration for SonoGym Task 1 (Ultrasound Navigation).

State embeds 7D probe-arm joint_angles only (no privileged target/human state);
7D base-frame eef_pose is pass-through reference for REL_XYZ_ROT6D Copy-EEF.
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

sonogym_guidance_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["tpv_camera", "wrist_camera", "ultrasound"],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=["joint_angles", "eef_pose"],
        mean_std_embedding_keys=["joint_angles"],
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

register_modality_config(sonogym_guidance_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
