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
        "non_finite_input",
        "construction_invalid",
        "preset_not_implemented",
        "video_forward_required",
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
