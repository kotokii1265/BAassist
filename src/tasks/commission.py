"""Task: Special Commissions (特殊委托) via FSM — supports in-place resume from type/stage list/modal."""

from __future__ import annotations

from ..navigator import Navigator
from ._sweep_common import run_campaign_sweep_task

COMMISSION_TYPE_COORDS = {
    "据点防御": (1400, 315),
    "信用回收": (1400, 495),
}

STAGE_ROW_YS = [360, 505, 650, 795, 940]


def run_commission(nav: Navigator) -> None:
    cfg = nav.config.commission
    stage = max(1, min(14, int(cfg.stage)))
    label = f"特殊委托({cfg.req_type}-{stage:02d})"
    type_xy = COMMISSION_TYPE_COORDS.get(cfg.req_type, COMMISSION_TYPE_COORDS["据点防御"])

    if stage >= 10:
        row_idx = stage - 10
    elif stage <= 5:
        row_idx = stage - 1
    else:
        row_idx = min(4, stage - 6)

    def scroll_fn(n: Navigator) -> None:
        if stage >= 10:
            for _ in range(2):
                n.swipe(1350, 850, 1350, 200, duration_ms=340, wait_after=0.5)
        elif stage <= 5:
            for _ in range(2):
                n.swipe(1350, 250, 1350, 880, duration_ms=340, wait_after=0.5)
        else:
            for _ in range(2):
                n.swipe(1350, 250, 1350, 880, duration_ms=340, wait_after=0.4)
            n.swipe(1350, 760, 1350, 240, duration_ms=420, wait_after=0.6)

    run_campaign_sweep_task(
        nav=nav,
        task_id="commission",
        screen_name="commission",
        campaign_btn_tmpl="btn_campaign_commission",
        campaign_btn_fallback=(1075, 738),
        campaign_btn_roi=(910, 670, 320, 130),
        category_xy=type_xy,
        scroll_fn=scroll_fn,
        row_y=STAGE_ROW_YS[row_idx],
        use_max=cfg.use_max,
        count=cfg.count,
        label=label,
        category_text=cfg.req_type,
        stage=stage,
        campaign_btn_texts=("特别委托", "特殊委托"),
    )
