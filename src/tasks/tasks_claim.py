"""Task: Work Tasks one-click claim (工作任务一键领取) via FSM."""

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
from ..vision import is_button_yellow


def run_tasks_claim(nav: Navigator, timeout: float = 55.0, max_steps: int = 50) -> None:
    def step(ctx: FSMContext, screen: np.ndarray, cur_screen: str) -> StepOutcome:
        tasks_done = bool(ctx.data.get("tasks_done", False))

        if tasks_done:
            ctx.phase = "return_lobby"
            if cur_screen == "lobby":
                claimed_any = bool(ctx.data.get("claimed_any", False))
                return step_done("工作任务奖励已领取" if claimed_any else "暂无可领取工作任务奖励")
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        if cur_screen == "tasks":
            ctx.phase = "claim_tasks"
            if is_button_yellow(screen, (1570, 945, 310, 85)):
                ctx.data["claimed_any"] = True
                ctx.data["empty_checks"] = 0
                nav.log("INFO", "一键领取工作任务奖励")
                nav.tap(1720, 995, wait_after=1.1)
                return step_continue()

            if is_button_yellow(screen, (1375, 945, 155, 85)):
                ctx.data["claimed_any"] = True
                ctx.data["empty_checks"] = 0
                nav.log("INFO", "领取工作任务累计奖励")
                nav.tap(1455, 995, wait_after=1.1)
                return step_continue()

            empty_checks = int(ctx.data.get("empty_checks", 0)) + 1
            ctx.data["empty_checks"] = empty_checks
            if empty_checks < 2:
                nav.sleep(0.35)
                return step_continue()

            ctx.data["tasks_done"] = True
            ctx.phase = "return_lobby"
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        if cur_screen == "lobby":
            ctx.phase = "enter_tasks"
            nav.log("INFO", "进入工作任务")
            nav.tap(100, 355, wait_after=1.2)
            return step_continue()

        if cur_screen != "unknown":
            ctx.phase = "return_lobby_first"
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        return step_unexpected(f"工作任务未检测到预期界面 (当前={cur_screen})")

    TaskStateMachine(
        task_id="tasks_claim",
        nav=nav,
        step_fn=step,
        timeout=timeout,
        max_steps=max_steps,
    ).run()
