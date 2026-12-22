"""Task: Scrimmage (学院交流会) via FSM — supports in-place resume from academy/stage list/modal."""

from __future__ import annotations

from ..navigator import Navigator
from ._sweep_common import run_campaign_sweep_task

SCRIMMAGE_ACADEMY_COORDS = {
    "崔尼蒂": (1400, 315),
    "歌赫娜": (1400, 495),
    "千禧年": (1400, 675),
}

SCRIMMAGE_ROW_YS = [295, 450, 605, 760]


def run_scrimmage(nav: Navigator) -> None:
    cfg = nav.config.scrimmage
    stage = max(1, min(4, int(cfg.stage)))
    label = f"学院交流会({cfg.academy}-{stage:02d})"
    aca_xy = SCRIMMAGE_ACADEMY_COORDS.get(cfg.academy, SCRIMMAGE_ACADEMY_COORDS["千禧年"])

    run_campaign_sweep_task(
        nav=nav,
        task_id="scrimmage",
        screen_name="scrimmage",
        campaign_btn_tmpl="btn_campaign_scrimmage",
        campaign_btn_fallback=(1055, 875),
        campaign_btn_roi=(890, 800, 320, 140),
        category_xy=aca_xy,
        scroll_fn=None,
        row_y=SCRIMMAGE_ROW_YS[stage - 1],
        use_max=cfg.use_max,
        count=cfg.count,
        label=label,
        category_text=cfg.academy,
        stage=stage,
        campaign_btn_texts=("学院交流会",),
    )
