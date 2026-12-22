"""Task: Mailbox one-click claim (邮箱一键领取) via FSM."""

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


def run_mail(nav: Navigator, timeout: float = 45.0, max_steps: int = 40) -> None:
    def step(ctx: FSMContext, screen: np.ndarray, cur_screen: str) -> StepOutcome:
        mail_done = bool(ctx.data.get("mail_done", False))

        if mail_done:
            ctx.phase = "return_lobby"
            if cur_screen == "lobby":
                claimed_any = bool(ctx.data.get("claimed_any", False))
                return step_done("邮箱奖励已全部领取" if claimed_any else "邮箱暂无可领取邮件")
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        if cur_screen == "mail":
            ctx.phase = "claim_mail"
            if is_button_yellow(screen, (1540, 945, 320, 85)):
                ctx.data["claimed_any"] = True
                ctx.data["empty_checks"] = 0
                nav.log("INFO", "点击邮箱一键领取")
                nav.tap(1700, 995, wait_after=1.1)
                return step_continue()

            empty_checks = int(ctx.data.get("empty_checks", 0)) + 1
            ctx.data["empty_checks"] = empty_checks
            if empty_checks < 2:
                nav.sleep(0.35)
                return step_continue()

            ctx.data["mail_done"] = True
            ctx.phase = "return_lobby"
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        if cur_screen == "lobby":
            ctx.phase = "enter_mail"
            nav.log("INFO", "进入邮箱")
            nav.tap(1710, 65, wait_after=1.2)
            return step_continue()

        if cur_screen != "unknown":
            ctx.phase = "return_lobby_first"
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        return step_unexpected(f"邮箱领取未检测到预期界面 (当前={cur_screen})")

    TaskStateMachine(
        task_id="mail",
        nav=nav,
        step_fn=step,
        timeout=timeout,
        max_steps=max_steps,
    ).run()
