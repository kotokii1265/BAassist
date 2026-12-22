"""Task: Bounty (悬赏通缉) via FSM — supports in-place resume from location/stage list/modal."""

from __future__ import annotations

from ..navigator import Navigator
from ._sweep_common import run_campaign_sweep_task

BOUNTY_LOCATION_COORDS = {
    "高架公路": (1400, 315),
    "沙漠铁路": (1400, 495),
    "讲堂": (1400, 675),
}

STAGE_ROW_YS = [360, 505, 650, 795, 940]


def run_bounty(nav: Navigator) -> None:
    cfg = nav.config.bounty
    stage = max(1, min(10, int(cfg.stage)))
    label = f"悬赏通缉({cfg.location}-{stage:02d})"
    loc_xy = BOUNTY_LOCATION_COORDS.get(cfg.location, BOUNTY_LOCATION_COORDS["讲堂"])
    row_idx = (stage - 6) if stage >= 6 else (stage - 1)

    def scroll_fn(n: Navigator) -> None:
        if stage >= 6:
            n.swipe(1350, 850, 1350, 220, duration_ms=350, wait_after=0.8)
        else:
            n.swipe(1350, 250, 1350, 880, duration_ms=350, wait_after=0.8)

    run_campaign_sweep_task(
        nav=nav,
        task_id="bounty",
        screen_name="bounty",
        campaign_btn_tmpl="btn_campaign_bounty",
        campaign_btn_fallback=(1095, 595),
        campaign_btn_roi=(930, 520, 320, 150),
        category_xy=loc_xy,
        scroll_fn=scroll_fn,
        row_y=STAGE_ROW_YS[row_idx],
        use_max=cfg.use_max,
        count=cfg.count,
        label=label,
        category_text=cfg.location,
        stage=stage,
        campaign_btn_texts=("悬赏通缉",),
    )
