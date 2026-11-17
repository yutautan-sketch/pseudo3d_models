from __future__ import annotations

from typing import Any

# ----------------------------------------------------------------------------
# S5-19: one exception type with a fixed error code, so every stop listed by
# V-STOP-1 can be matched by code rather than by message text. Codes are added
# per step; a code is never reused for a different condition.
# ----------------------------------------------------------------------------

ERROR_CODES: frozenset[str] = frozenset(
    {
        # rng (Policy 7.2.3)
        "rng_invalid_seed",
        "rng_invalid_role",
        "rng_invalid_dimensions",
        # video input / sampler (Policy 3.5, I-5)
        "video_dataset_not_overlap",
        "video_window_settings_mismatch",
        "video_index_inconsistent",
        "video_all_empty",
        "video_window_padded",
        "video_window_metadata_mismatch",
        "sampler_invalid_state",
        "sampler_state_mismatch",
        "visit_group_invalid",
        # adapter / model (I-1, I-4, I-9)
        "window_empty",
        "window_internal_stage_empty",
        "window_too_few_fp_neighbors",
        "window_shape_invalid",
        "resume_stage_invalid",
        "position_invalid",
        "region_state_invalid",
        "non_finite_input",
        "construction_invalid",
        "preset_not_implemented",
        "video_forward_required",
        # presets / Config (Policy 7.2.1)
        "config_invalid",
        "config_invalid_seed",
        "config_unknown_preset",
        "config_override_refused",
        # initial artifact (Policy 3.6, 7.2.4)
        "init_artifact_missing",
        "init_artifact_hash_mismatch",
        "init_artifact_format_invalid",
        "init_artifact_keys_mismatch",
        "init_artifact_tensor_mismatch",
        "init_artifact_non_finite",
        # S5-19 checkpoint / resume (Policy 7.2.4, 7.2.5)
        "checkpoint_format_invalid",
        "checkpoint_schema_mismatch",
        "checkpoint_structure_mismatch",
        "checkpoint_keys_mismatch",
        "checkpoint_spec_invalid",
        "checkpoint_experimental_refused",
        "checkpoint_tensor_mismatch",
        "checkpoint_non_finite",
        "resume_structure_mismatch",
        "resume_contract_mismatch",
        "resume_change_refused",
        # loss / training epoch (Policy 3.4)
        "non_finite_logits",
        "non_finite_loss",
        "non_finite_gradient",
        "group_state_invalid",
        "epoch_zero_supervision",
        # evaluation / inference (Policy 6.2, 7.2.4)
        "aggregation_invalid",
        "inference_window_mismatch",
        "checkpoint_hash_mismatch",
        # run records / resume / resources (Policy 7.2.5, 7.4.3, 7.5.3)
        "record_exists",
        "record_invalid",
        "run_record_broken",
        "run_identity_mismatch",
        "resume_not_epoch_boundary",
        "resume_epoch_mismatch",
        "resume_state_invalid",
        "resource_ram_low",
        "resource_disk_low",
        # S5-19 input_check record at the training entry (report 157 R2, 159.3)
        "input_check_record_invalid",
        "input_check_pins_invalid",
        "input_check_expected_mismatch",
        "input_check_rules_mismatch",
        "input_check_contract_mismatch",
        "input_check_set_mismatch",
        "input_content_changed",
        "input_check_history_broken",
        # geometry memo of the M-1 recompute (Policy I-7a, memo plan v3)
        "geometry_memo_invalid",
    }
)


class S519Error(RuntimeError):
    """A stop with a fixed code. Never caught and repaired silently."""

    def __init__(self, code: str, message: str, **details: Any) -> None:
        if code not in ERROR_CODES:
            raise ValueError(f"unknown S5-19 error code {code!r}")
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.details = details
