"""Task: Daily Free Pack (购买青辉石 -> 礼包 -> 每日免费礼包) via FSM."""

from __future__ import annotations

from typing import Set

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
from ..vision import find_modal_close_x, is_button_blue, match_template


def run_free_pack(nav: Navigator, timeout: float = 55.0, max_steps: int = 45) -> None:
    def passthrough(ctx: FSMContext) -> Set[str]:
        if ctx.data.get("pack_done"):
            return set()
        return {"free_pack_modal"}

    def step(ctx: FSMContext, screen: np.ndarray, cur_screen: str) -> StepOutcome:
        pack_done = bool(ctx.data.get("pack_done", False))

        if pack_done:
            ctx.phase = "return_lobby"
            if cur_screen == "lobby":
                return step_done("每日免费礼包任务完成")
            if cur_screen == "free_pack_modal":
                close_x = find_modal_close_x(screen, threshold=0.78)
                if close_x.found:
                    nav.tap(close_x.cx, close_x.cy, wait_after=0.6)
                else:
                    nav.tap(1515, 180, wait_after=0.6)
                return step_continue()
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        if cur_screen == "free_pack_modal":
            if not ctx.data.get("tab_clicked"):
                ctx.phase = "switch_pack_tab"
                nav.tap(1355, 275, wait_after=0.8)
                ctx.data["tab_clicked"] = True
                return step_continue()

            ctx.phase = "check_free_pack"
            tag_found = match_template(
                screen, "free_pack_tag", roi=(440, 330, 280, 95), threshold=0.75
            ).found
            btn_blue = is_button_blue(screen, (440, 700, 270, 90))

            if tag_found and btn_blue:
                if not ctx.data.get("claim_clicked"):
                    nav.log("INFO", "领取每日免费礼包")
                    ctx.data["claim_clicked"] = True
                    nav.tap(575, 735, wait_after=1.0)
                    return step_continue()

                retries = int(ctx.data.get("claim_retries", 0))
                if retries < 1:
                    ctx.data["claim_retries"] = retries + 1
                    nav.tap(575, 735, wait_after=1.0)
                    return step_continue()

                nav.log("INFO", "每日免费礼包按钮未变化，关闭窗口")
                ctx.data["pack_done"] = True
                nav.tap(1515, 180, wait_after=0.6)
                return step_continue()

            if ctx.data.get("claim_clicked"):
                nav.log("OK", "每日免费礼包已领取")
                ctx.data["pack_done"] = True
                nav.tap(1515, 180, wait_after=0.6)
                return step_continue()

            empty_checks = int(ctx.data.get("empty_checks", 0)) + 1
            ctx.data["empty_checks"] = empty_checks
            if empty_checks < 2:
                nav.tap(1355, 275, wait_after=0.6)
                return step_continue()

            nav.log("INFO", "每日免费礼包已领取过，跳过")
            ctx.data["pack_done"] = True
            close_x = find_modal_close_x(screen, threshold=0.78)
            if close_x.found:
                nav.tap(close_x.cx, close_x.cy, wait_after=0.6)
            else:
                nav.tap(1515, 180, wait_after=0.6)
            return step_continue()

        if cur_screen == "lobby":
            ctx.phase = "open_pyroxene"
            attempts = int(ctx.data.get("entry_attempts", 0))
            ctx.data["entry_attempts"] = attempts + 1
            if attempts % 2 == 0:
                nav.log("INFO", "打开购买青辉石 -> 礼包")
                nav.tap(230, 355, wait_after=0.9)
            else:
                nav.tap(1480, 65, wait_after=0.9)
            return step_continue()

        if cur_screen != "unknown":
            ctx.phase = "return_lobby_first"
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        return step_unexpected(f"每日免费礼包未检测到预期界面 (当前={cur_screen})")

    TaskStateMachine(
        task_id="free_pack",
        nav=nav,
        step_fn=step,
        passthrough_fn=passthrough,
        timeout=timeout,
        max_steps=max_steps,
    ).run()
