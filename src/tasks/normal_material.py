"""Task: Farm Normal stages by target material using Quick Sweep preset + '登记目标'."""

from __future__ import annotations

from typing import Optional

from ..navigator import Navigator
from .quick_sweep_target import (
    DISP_CONFIRM_BTN_XY,
    DISP_ELEPH_CHK_XY,
    DISP_EQUIP_CHK_XY,
    DISP_MAT_CHK_XY,
    DISP_RESET_BTN_XY,
    QS_CLEAR_SELECT_XY,
    QS_MAX_BTN_XY,
    QS_MINUS_BTN_XY,
    QS_MIN_BTN_XY,
    QS_PLUS_BTN_XY,
    QS_REGISTER_TARGET_XY,
    QS_START_BTN_ROI,
    QS_START_BTN_XY,
    REG_CONFIRM_BTN_XY,
    REG_FILTER_BTN_XY,
    REG_SORT_BTN_XY,
    run_quick_sweep_by_targets,
)

NORMAL_MIN_SWEEP_AP = 10

__all__ = [
    "DISP_CONFIRM_BTN_XY",
    "DISP_ELEPH_CHK_XY",
    "DISP_EQUIP_CHK_XY",
    "DISP_MAT_CHK_XY",
    "DISP_RESET_BTN_XY",
    "NORMAL_MIN_SWEEP_AP",
    "QS_CLEAR_SELECT_XY",
    "QS_MAX_BTN_XY",
    "QS_MINUS_BTN_XY",
    "QS_MIN_BTN_XY",
    "QS_PLUS_BTN_XY",
    "QS_REGISTER_TARGET_XY",
    "QS_START_BTN_ROI",
    "QS_START_BTN_XY",
    "REG_CONFIRM_BTN_XY",
    "REG_FILTER_BTN_XY",
    "REG_SORT_BTN_XY",
    "run_normal_material",
]


def run_normal_material(
    nav: Navigator,
    timeout: Optional[float] = None,
    max_steps: Optional[int] = None,
    drop_cache=None,  # Kept for signature compatibility with v0.3.0 callers
) -> None:
    """Farm normal stages by registering target materials inside a Quick Sweep preset tab."""
    del drop_cache
    cfg = nav.config.normal_material
    run_quick_sweep_by_targets(
        nav=nav,
        task_id="normal_material",
        label_prefix="材料刷普通关",
        difficulty="normal",
        default_category="equipment",
        targets=cfg.targets,
        preset_tab=cfg.preset_tab,
        pick_stage_index=cfg.pick_stage_index,
        match_threshold=cfg.match_threshold,
        batch_sweeps=cfg.batch_sweeps,
        stage_ap_cost=NORMAL_MIN_SWEEP_AP,
        timeout=timeout,
        max_steps=max_steps,
    )
