"""Task: Launch Blue Archive CN Official and enter the Lobby via FSM."""

from __future__ import annotations

import numpy as np

from ..navigator import Navigator
from ..state_machine import (
    FSMContext,
    StepOutcome,
    TaskStateMachine,
    step_continue,
    step_done,
)
from ..vision import detect_current_screen


def run_startup(nav: Navigator, timeout: float = 95.0, max_steps: int = 120) -> None:
    cur = detect_current_screen(nav.screencap())
    if cur != "unknown":
        nav.log("INFO", f"当前已在游戏界面 ({cur})，无需启动流程")
        return

    pkg = nav.config.adb.package_name.strip() or "com.RoamingStar.BlueArchive"
    if not nav.adb.is_app_running(pkg):
        nav.log("INFO", f"正在启动游戏: {pkg}")
        nav.adb.start_app(pkg)
        nav.sleep(4.0)
    else:
        nav.log("INFO", "检测到游戏已在运行，等待进入大厅...")

    def step(ctx: FSMContext, screen: np.ndarray, cur_screen: str) -> StepOutcome:
        if cur_screen == "lobby":
            return step_done("已成功进入游戏大厅")

        if cur_screen != "unknown":
            ctx.phase = "return_lobby"
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        # Title / login / loading screen: alternate neutral tap and announcement close area
        ctx.phase = "wait_lobby"
        taps = int(ctx.data.get("title_taps", 0))
        ctx.data["title_taps"] = taps + 1
        if taps % 3 == 2:
            nav.tap(1690, 155, wait_after=0.9)
        else:
            nav.tap(960, 540, wait_after=1.4)
        return step_continue()

    TaskStateMachine(
        task_id="startup",
        nav=nav,
        step_fn=step,
        timeout=timeout,
        max_steps=max_steps,
        unknown_snapshot_threshold=15,
        max_unknown_before_fail=None,
    ).run()
