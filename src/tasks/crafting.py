"""Task: Crafting Chamber (制造工坊) via FSM — supports in-place resume from chamber or quick-craft modal."""

from __future__ import annotations

from typing import Set

import numpy as np

from ..navigator import Navigator
from ..ocr import find_text, has_any_text, ocr_recognize
from ..state_machine import (
    FSMContext,
    StepOutcome,
    TaskStateMachine,
    _HIGH_RISK_SPEND_KEYWORDS,
    step_continue,
    step_done,
    step_unexpected,
    step_wait,
)
from ..vision import find_confirm_button, find_modal_close_x, is_button_yellow

CRAFT_TAB_XS = {
    1: 235,
    2: 520,
    3: 805,
}


def run_crafting(nav: Navigator, timeout: float = 75.0, max_steps: int = 60) -> None:
    cfg = nav.config.crafting

    def passthrough(ctx: FSMContext) -> Set[str]:
        if ctx.data.get("craft_done"):
            return set()
        allowed = {"quick_craft_modal"}
        if ctx.data.get("awaiting_craft_confirm"):
            allowed.add("notice")
        return allowed

    def step(ctx: FSMContext, screen: np.ndarray, cur_screen: str) -> StepOutcome:
        craft_done = bool(ctx.data.get("craft_done", False))

        if craft_done:
            ctx.phase = "return_lobby"
            if cur_screen == "lobby":
                return step_done("制造工坊任务完成")
            if cur_screen == "quick_craft_modal":
                close_x = find_modal_close_x(screen, threshold=0.78)
                if close_x.found:
                    nav.tap(close_x.cx, close_x.cy, wait_after=0.6)
                else:
                    nav.tap(1812, 158, wait_after=0.6)
                return step_continue()
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        if ctx.data.get("awaiting_craft_confirm") and cur_screen == "notice":
            boxes = ocr_recognize(screen, min_score=0.50)
            if has_any_text(boxes, _HIGH_RISK_SPEND_KEYWORDS, roi=(420, 180, 1080, 680), min_score=0.50):
                cancel_box = find_text(boxes, ("取消", "关闭"), roi=(0, 120, 1920, 960), exact=True, max_len=4)
                tx, ty = (cancel_box.cx, cancel_box.cy) if cancel_box is not None else (770, 770)
                nav.log("WARN", f"快速制造（预设 {cfg.preset_tab}）: 拦截到高危消费弹窗，点击取消并跳过")
                nav.tap(tx, ty, wait_after=0.7)
                ctx.data["craft_done"] = True
                ctx.data["awaiting_craft_confirm"] = False
                ctx.phase = "return_lobby"
                return step_continue()
            if has_any_text(boxes, ("不足", "无法", "没有", "已满"), roi=(420, 180, 1080, 680), min_score=0.50):
                btn_box = find_text(boxes, ("确认", "确定", "取消", "关闭"), roi=(0, 120, 1920, 960), exact=True, max_len=4)
                if btn_box is not None:
                    nav.tap(btn_box.cx, btn_box.cy, wait_after=0.7)
                else:
                    conf = find_confirm_button(screen, threshold=0.80)
                    nav.tap(*(conf.cx, conf.cy) if conf.found else (960, 770), wait_after=0.7)
                nav.log("INFO", "快速制造材料不足或制造槽已满，安全跳过")
                ctx.data["craft_done"] = True
                ctx.data["awaiting_craft_confirm"] = False
                ctx.phase = "return_lobby"
                return step_continue()
            conf = find_confirm_button(screen, threshold=0.80)
            tx, ty = (conf.cx, conf.cy) if conf.found else (1150, 770)
            nav.tap(tx, ty, wait_after=1.0)
            nav.log("OK", f"快速制造已开始（预设 {cfg.preset_tab}）")
            ctx.data["craft_done"] = True
            ctx.data["awaiting_craft_confirm"] = False
            ctx.phase = "return_lobby"
            return step_continue()

        if cur_screen == "quick_craft_modal":
            if ctx.data.get("awaiting_craft_confirm"):
                ticks = int(ctx.data.get("confirm_wait_ticks", 0)) + 1
                ctx.data["confirm_wait_ticks"] = ticks
                if ticks <= 2:
                    nav.sleep(0.5)
                    return step_wait()
                nav.log("OK", f"快速制造已提交（预设 {cfg.preset_tab}）")
                ctx.data["craft_done"] = True
                ctx.data["awaiting_craft_confirm"] = False
                return step_continue()

            ctx.phase = "configure_quick_craft"
            if not ctx.data.get("craft_configured"):
                tab_x = CRAFT_TAB_XS.get(int(cfg.preset_tab), CRAFT_TAB_XS[1])
                nav.tap(tab_x, 250, wait_after=0.5)
                if cfg.use_max:
                    nav.tap(1785, 775, wait_after=0.4)
                else:
                    taps = max(0, int(cfg.count) - 1)
                    for _ in range(taps):
                        nav.tap(1672, 775, wait_after=0.22)
                ctx.data["craft_configured"] = True
                return step_continue()

            if is_button_yellow(screen, (1495, 845, 350, 95)):
                ctx.data["awaiting_craft_confirm"] = True
                ctx.data["confirm_wait_ticks"] = 0
                nav.tap(1670, 895, wait_after=0.9)
                return step_continue()

            nav.log("INFO", "开始制造按钮不可用（队列已满或材料不足），关闭窗口结束")
            ctx.data["craft_done"] = True
            close_x = find_modal_close_x(screen, threshold=0.78)
            if close_x.found:
                nav.tap(close_x.cx, close_x.cy, wait_after=0.5)
            else:
                nav.tap(1812, 158, wait_after=0.5)
            return step_continue()

        if cur_screen == "crafting":
            if ctx.data.get("awaiting_craft_confirm"):
                nav.log("OK", f"快速制造已开始（预设 {cfg.preset_tab}）")
                ctx.data["craft_done"] = True
                ctx.data["awaiting_craft_confirm"] = False
                ctx.phase = "return_lobby"
                return nav.return_lobby_step(screen, cur_screen, ctx.data)

            ctx.phase = "in_crafting"
            if is_button_yellow(screen, (1530, 895, 310, 90)):
                nav.log("INFO", "一键领取已完成制造")
                nav.tap(1680, 940, wait_after=1.2)
                return step_continue()

            attempts = int(ctx.data.get("open_modal_attempts", 0))
            if attempts >= 3:
                nav.log("INFO", "未打开快速制造弹窗（当前队列已满），结束制造")
                ctx.data["craft_done"] = True
                return step_continue()

            ctx.data["open_modal_attempts"] = attempts + 1
            nav.tap(1345, 940, wait_after=0.9)
            return step_continue()

        if cur_screen == "lobby":
            ctx.phase = "enter_crafting"
            nav.log("INFO", "进入制造工坊")
            nav.tap(1015, 995, wait_after=1.2)
            return step_continue()

        if cur_screen != "unknown":
            ctx.phase = "return_lobby_first"
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        return step_unexpected(f"制造工坊未检测到预期界面 (当前={cur_screen})")

    TaskStateMachine(
        task_id="crafting",
        nav=nav,
        step_fn=step,
        passthrough_fn=passthrough,
        timeout=timeout,
        max_steps=max_steps,
    ).run()
