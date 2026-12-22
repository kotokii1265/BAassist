"""Task: Club (小组) daily sign-in via FSM — supports resuming directly from Social/Club."""

from __future__ import annotations

import numpy as np

from ..navigator import Navigator
from ..state_machine import (
    FSMContext,
    StepOutcome,
    TaskStateMachine,
    step_continue,
    step_done,
    step_unexpected,
)
from ..vision import match_template


def run_club(nav: Navigator, timeout: float = 45.0, max_steps: int = 40) -> None:
    def step(ctx: FSMContext, screen: np.ndarray, cur_screen: str) -> StepOutcome:
        entered_club = bool(ctx.data.get("entered_club", False))

        if cur_screen == "club":
            if not entered_club:
                ctx.data["entered_club"] = True
                ctx.phase = "return_lobby"
                nav.log("INFO", "已确认进入小组界面（签到完成）")
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        if entered_club:
            ctx.phase = "return_lobby"
            if cur_screen == "lobby":
                return step_done("小组签到完成")
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        if cur_screen == "social":
            ctx.phase = "enter_club"
            nav.log("INFO", "当前已在社交界面，点击小组卡片")
            club_card = match_template(
                screen, "social_club_card", roi=(220, 420, 350, 180), threshold=0.75
            )
            if club_card.found:
                nav.tap(club_card.cx, club_card.cy, wait_after=1.6)
            else:
                nav.tap(465, 565, wait_after=1.6)
            return step_continue()

        if cur_screen == "lobby":
            ctx.phase = "open_social"
            nav.log("INFO", "进入社交 -> 小组签到")
            nav.tap(845, 995, wait_after=0.9)
            return step_continue()

        if cur_screen != "unknown":
            ctx.phase = "return_lobby_first"
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        return step_unexpected(f"小组签到未检测到预期界面: {cur_screen}")

    TaskStateMachine(
        task_id="club",
        nav=nav,
        step_fn=step,
        timeout=timeout,
        max_steps=max_steps,
    ).run()
