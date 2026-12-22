"""Shared FSM helper for stage sweep tasks (Bounty, Scrimmage, Commission)."""

from __future__ import annotations

import re
from typing import Callable, Optional, Set, Tuple

import numpy as np

from ..navigator import Navigator
from ..ocr import find_text, has_any_text, ocr_recognize
from ..state_machine import (
    FSMContext,
    StepOutcome,
    TaskStateMachine,
    _HIGH_RISK_SPEND_KEYWORDS,
    find_sweep_done_confirm_xy,
    step_continue,
    step_done,
    step_unexpected,
    step_wait,
)
from ..vision import (
    ROI,
    find_confirm_button,
    find_modal_close_x,
    is_button_blue,
    is_stage_info_open,
    is_stage_list_open,
    match_template,
)


def _close_stage_modal(nav: Navigator, screen: np.ndarray) -> None:
    cx = find_modal_close_x(screen, threshold=0.78)
    if cx.found:
        nav.tap(cx.cx, cx.cy, wait_after=0.6)
    else:
        nav.tap(1690, 210, wait_after=0.6)


_STAGE_NUM_RE = re.compile(r"^\d{1,2}$")
_ZERO_TICKET_HUD_RE = re.compile(r"(?:^|[^0-9])0\s*/\s*\d+")


def _read_sweep_count(screen: np.ndarray) -> Optional[int]:
    """Read the numeric sweep count inside '任务信息' modal using full-frame cached OCR."""
    boxes = ocr_recognize(screen, min_score=0.45)
    for b in boxes:
        if 1320 <= b.cx <= 1485 and 410 <= b.cy <= 485 and _STAGE_NUM_RE.match(b.text):
            return int(b.text)
    return None


def _has_zero_sweep_indicator(screen: np.ndarray) -> bool:
    """Detect 0 sweep count or '0→-' reward preview inside '任务信息' modal."""
    cnt = _read_sweep_count(screen)
    if cnt is not None and cnt <= 0:
        return True
    boxes = ocr_recognize(screen, min_score=0.45)
    return has_any_text(boxes, ("0→-", "0->-", "0→–", "0ー"), roi=(1490, 500, 200, 90), min_score=0.45)


def _has_zero_ticket_hud(screen: np.ndarray) -> bool:
    """Detect '持有券 0/6' or '挑战券 0/6' on Bounty/Scrimmage screens."""
    boxes = ocr_recognize(screen, min_score=0.50)
    for b in boxes:
        if 120 <= b.cx <= 480 and 120 <= b.cy <= 330 and _ZERO_TICKET_HUD_RE.search(b.text):
            return True
    return False


def _adjust_and_start_sweep(
    nav: Navigator,
    screen: np.ndarray,
    ctx: FSMContext,
    use_max: bool,
    count: int,
    label: str,
) -> StepOutcome:
    if not is_button_blue(screen, (1150, 560, 510, 110), min_ratio=0.14):
        nav.log("INFO", f"{label}: 快速战斗按钮不可用（票券或体力不足），关闭弹窗结束")
        ctx.data["sweep_finished"] = True
        ctx.data["awaiting_sweep_result"] = False
        ctx.phase = "return_lobby"
        _close_stage_modal(nav, screen)
        return step_continue()

    if _has_zero_sweep_indicator(screen):
        nav.log("INFO", f"{label}: 检测到当前可扫荡次数为 0（票券或体力不足），关闭弹窗结束")
        ctx.data["sweep_finished"] = True
        ctx.data["awaiting_sweep_result"] = False
        ctx.phase = "return_lobby"
        _close_stage_modal(nav, screen)
        return step_continue()

    if not ctx.data.get("count_adjusted"):
        if use_max:
            nav.tap(1625, 455, wait_after=0.45)
        else:
            taps = max(0, int(count) - 1)
            for _ in range(taps):
                nav.tap(1522, 455, wait_after=0.22)
        ctx.data["count_adjusted"] = True
        return step_continue()

    nav.log("INFO", f"{label}: 点击开始快速战斗")
    ctx.data["awaiting_sweep_result"] = True
    ctx.phase = "sweep_wait_result"
    nav.tap(1405, 618, wait_after=0.8)
    return step_continue()


def execute_stage_sweep(nav: Navigator, use_max: bool, count: int, label: str) -> bool:
    """State-machine handler for an already-selected or opening '任务信息' stage sweep modal."""

    def passthrough(ctx: FSMContext) -> Set[str]:
        if ctx.data.get("sweep_finished"):
            return set()
        allowed = {"stage_info", "sweep_done"}
        if ctx.data.get("awaiting_sweep_result"):
            allowed.add("notice")
        return allowed

    def step(ctx: FSMContext, screen: np.ndarray, cur_screen: str) -> StepOutcome:
        if ctx.data.get("sweep_finished"):
            if not is_stage_info_open(screen) and cur_screen != "sweep_done":
                return step_done(f"{label}: 扫荡流程完成")
            if is_stage_info_open(screen):
                _close_stage_modal(nav, screen)
                return step_continue()

        if cur_screen == "sweep_done" or match_template(
            screen, "modal_sweep_done", roi=(760, 90, 400, 120), threshold=0.78
        ).found:
            tx, ty = find_sweep_done_confirm_xy(screen)
            nav.tap(tx, ty, wait_after=0.8)
            ctx.data["sweep_finished"] = True
            ctx.data["awaiting_sweep_result"] = False
            return step_done(f"{label}: 快速战斗完成")

        if ctx.data.get("awaiting_sweep_result") and cur_screen == "notice":
            boxes = ocr_recognize(screen, min_score=0.50)
            if has_any_text(boxes, _HIGH_RISK_SPEND_KEYWORDS, roi=(420, 180, 1080, 680), min_score=0.50):
                cancel_box = find_text(boxes, ("取消", "关闭"), roi=(0, 120, 1920, 960), exact=True, max_len=4)
                tx, ty = (cancel_box.cx, cancel_box.cy) if cancel_box is not None else (770, 770)
                nav.log("WARN", f"{label}: 拦截到高危消费确认弹窗，点击取消并结束任务")
                nav.tap(tx, ty, wait_after=0.7)
                ctx.data["sweep_finished"] = True
                ctx.data["awaiting_sweep_result"] = False
                ctx.phase = "return_lobby"
                return step_continue()
            conf = find_confirm_button(screen, threshold=0.80)
            tx, ty = (conf.cx, conf.cy) if conf.found else (1150, 770)
            nav.tap(tx, ty, wait_after=0.9)
            return step_continue()

        if is_stage_info_open(screen):
            if ctx.data.get("awaiting_sweep_result"):
                # Still in animation / transition after starting sweep
                wait_ticks = int(ctx.data.get("modal_wait_ticks", 0)) + 1
                ctx.data["modal_wait_ticks"] = wait_ticks
                if wait_ticks <= 4:
                    nav.sleep(0.5)
                    return step_wait()
                ctx.data["awaiting_sweep_result"] = False
                ctx.data["modal_wait_ticks"] = 0
                return step_unexpected(f"{label}: 点击快速战斗后未弹出确认/完成窗口")
            return _adjust_and_start_sweep(nav, screen, ctx, use_max=use_max, count=count, label=label)

        if ctx.data.get("awaiting_sweep_result"):
            # Waiting for sweep animation or sweep_done modal
            nav.sleep(0.5)
            return step_wait()

        return step_unexpected(f"{label}: 未检测到『任务信息』弹窗 (当前={cur_screen})")

    TaskStateMachine(
        task_id=label,
        nav=nav,
        step_fn=step,
        passthrough_fn=passthrough,
        timeout=35.0,
        max_steps=40,
    ).run()
    return True


def run_campaign_sweep_task(
    nav: Navigator,
    task_id: str,
    screen_name: str,
    campaign_btn_tmpl: str,
    campaign_btn_fallback: Tuple[int, int],
    campaign_btn_roi: ROI,
    category_xy: Tuple[int, int],
    scroll_fn: Optional[Callable[[Navigator], None]],
    row_y: int,
    use_max: bool,
    count: int,
    label: str,
    category_text: Optional[str] = None,
    stage: Optional[int] = None,
    campaign_btn_texts: Tuple[str, ...] = (),
    timeout: float = 90.0,
    max_steps: int = 80,
) -> None:
    """Generic FSM runner for Bounty, Scrimmage, and Commission tasks."""

    def passthrough(ctx: FSMContext) -> Set[str]:
        if ctx.data.get("sweep_finished"):
            return set()
        allowed = {"stage_info", "sweep_done"}
        if ctx.data.get("awaiting_sweep_result"):
            allowed.add("notice")
        return allowed

    def step(ctx: FSMContext, screen: np.ndarray, cur_screen: str) -> StepOutcome:
        if ctx.data.get("sweep_finished"):
            ctx.phase = "return_lobby"
            if cur_screen == "lobby":
                return step_done(f"{label}: 任务完成")
            if is_stage_info_open(screen):
                _close_stage_modal(nav, screen)
                return step_continue()
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        if cur_screen == "sweep_done" or match_template(
            screen, "modal_sweep_done", roi=(760, 90, 400, 120), threshold=0.78
        ).found:
            tx, ty = find_sweep_done_confirm_xy(screen)
            nav.log("OK", f"{label}: 检测到『快速战斗完成』，点击确认 ({tx}, {ty})")
            nav.tap(tx, ty, wait_after=0.8)
            ctx.data["sweep_finished"] = True
            ctx.data["awaiting_sweep_result"] = False
            ctx.phase = "return_lobby"
            return step_continue()

        if ctx.data.get("awaiting_sweep_result") and cur_screen == "notice":
            boxes = ocr_recognize(screen, min_score=0.50)
            if has_any_text(boxes, _HIGH_RISK_SPEND_KEYWORDS, roi=(420, 180, 1080, 680), min_score=0.50):
                cancel_box = find_text(boxes, ("取消", "关闭"), roi=(0, 120, 1920, 960), exact=True, max_len=4)
                tx, ty = (cancel_box.cx, cancel_box.cy) if cancel_box is not None else (770, 770)
                nav.log("WARN", f"{label}: 拦截到高危消费确认弹窗，点击取消并结束任务")
                nav.tap(tx, ty, wait_after=0.7)
                ctx.data["sweep_finished"] = True
                ctx.data["awaiting_sweep_result"] = False
                ctx.phase = "return_lobby"
                return step_continue()
            conf = find_confirm_button(screen, threshold=0.80)
            tx, ty = (conf.cx, conf.cy) if conf.found else (1150, 770)
            nav.tap(tx, ty, wait_after=0.9)
            return step_continue()

        if is_stage_info_open(screen):
            if ctx.data.get("awaiting_sweep_result"):
                wait_ticks = int(ctx.data.get("modal_wait_ticks", 0)) + 1
                ctx.data["modal_wait_ticks"] = wait_ticks
                if wait_ticks <= 4:
                    nav.sleep(0.5)
                    return step_wait()
                ctx.data["awaiting_sweep_result"] = False
                ctx.data["modal_wait_ticks"] = 0
                return step_unexpected(f"{label}: 点击快速战斗后未进入扫荡结算")
            ctx.phase = "stage_modal"
            return _adjust_and_start_sweep(nav, screen, ctx, use_max=use_max, count=count, label=label)

        if ctx.data.get("awaiting_sweep_result"):
            # During sweep animation (SKIP handled by global interceptor)
            nav.sleep(0.5)
            return step_wait()

        if cur_screen == screen_name:
            if screen_name in ("bounty", "scrimmage") and _has_zero_ticket_hud(screen):
                nav.log("INFO", f"{label}: 检测到持有挑战券 0 张，跳过并返回大厅")
                ctx.data["sweep_finished"] = True
                ctx.phase = "return_lobby"
                return nav.return_lobby_step(screen, cur_screen, ctx.data)

            if is_stage_list_open(screen):
                ctx.phase = "select_stage"
                if stage is not None:
                    stage_boxes = ocr_recognize(screen, roi=(1020, 200, 150, 820), min_score=0.45)
                    visible: list[tuple[int, int]] = []
                    for b in stage_boxes:
                        if _STAGE_NUM_RE.match(b.text):
                            num = int(b.text)
                            if 1 <= num <= 20:
                                visible.append((num, b.cy))
                    match_cy = next((cy for num, cy in visible if num == stage), None)
                    if match_cy is not None:
                        tap_y = max(250, min(970, match_cy + 15))
                        nav.log("INFO", f"{label}: OCR定位目标关卡 {stage:02d} (y={tap_y})")
                        nav.tap(1670, tap_y, wait_after=0.8)
                        return step_continue()
                    ocr_scrolls = int(ctx.data.get("ocr_scrolls", 0))
                    if visible and ocr_scrolls < 4:
                        nums = [num for num, _ in visible]
                        ctx.data["ocr_scrolls"] = ocr_scrolls + 1
                        if min(nums) > stage:
                            nav.swipe(1350, 250, 1350, 880, duration_ms=340, wait_after=0.7)
                            return step_continue()
                        if max(nums) < stage:
                            nav.swipe(1350, 850, 1350, 220, duration_ms=340, wait_after=0.7)
                            return step_continue()

                if not ctx.data.get("scrolled") and scroll_fn is not None:
                    scroll_fn(nav)
                    ctx.data["scrolled"] = True
                nav.log("INFO", f"{label}: 选择目标关卡行 (y={row_y})")
                nav.tap(1670, row_y, wait_after=0.8)
                return step_continue()

            ctx.phase = "select_category"
            ctx.data["scrolled"] = False
            ctx.data["ocr_scrolls"] = 0
            nav.log("INFO", f"{label}: 选择分类/地区 {category_text or category_xy}")
            if category_text:
                nav.tap_text(
                    (category_text,),
                    fallback_xy=category_xy,
                    roi=(900, 150, 950, 880),
                    wait_after=1.1,
                    screen=screen,
                )
            else:
                nav.tap(category_xy[0], category_xy[1], wait_after=1.1)
            return step_continue()

        if cur_screen == "campaign":
            ctx.phase = "enter_module"
            nav.log("INFO", f"业务区 -> 进入 {label}")
            m = match_template(screen, campaign_btn_tmpl, roi=campaign_btn_roi, threshold=0.78)
            if m.found:
                nav.tap(m.cx, m.cy, wait_after=1.2)
            elif campaign_btn_texts:
                nav.tap_text(
                    campaign_btn_texts,
                    fallback_xy=campaign_btn_fallback,
                    roi=campaign_btn_roi,
                    wait_after=1.2,
                    screen=screen,
                )
            else:
                nav.tap(campaign_btn_fallback[0], campaign_btn_fallback[1], wait_after=1.2)
            return step_continue()

        if cur_screen == "lobby":
            ctx.phase = "enter_campaign"
            nav.tap_template(
                "lobby_campaign",
                (1800, 905),
                roi=(1690, 860, 220, 100),
                threshold=0.78,
                wait_after=1.2,
            )
            return step_continue()

        if cur_screen != "unknown":
            ctx.phase = "return_lobby_first"
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        return step_unexpected(f"{label}: 阶段={ctx.phase} 遇到未知界面")

    TaskStateMachine(
        task_id=task_id,
        nav=nav,
        step_fn=step,
        passthrough_fn=passthrough,
        timeout=timeout,
        max_steps=max_steps,
    ).run()
