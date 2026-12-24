"""Task: Schedule (日程表) via FSM — prioritizes top regions by max owned affection students."""

from __future__ import annotations

import re
from typing import List, Set, Tuple

import numpy as np

from ..navigator import Navigator
from ..ocr import has_any_text, ocr_recognize
from ..state_machine import (
    FSMContext,
    StepOutcome,
    TaskStateMachine,
    step_continue,
    step_done,
    step_unexpected,
    step_wait,
)
from ..vision import (
    ScheduleCardInfo,
    analyze_schedule_grid,
    find_confirm_button,
    find_modal_close_x,
    is_button_blue,
)

_ZERO_TICKET_RE = re.compile(r"(?:^|[^0-9])0/\d+")


def _has_zero_schedule_tickets(screen: np.ndarray) -> bool:
    for roi in ((80, 115, 340, 85), (780, 195, 360, 75)):
        boxes = ocr_recognize(screen, roi=roi, min_score=0.55)
        if any(_ZERO_TICKET_RE.search(b.text) for b in boxes):
            return True
    return False


def run_schedule(nav: Navigator, timeout: float = 360.0, max_steps: int = 360) -> None:
    cfg = nav.config.schedule
    top_n = max(1, min(11, int(cfg.priority_top_regions)))

    def passthrough(ctx: FSMContext) -> Set[str]:
        if ctx.data.get("mode") == "done":
            return set()
        return {"schedule_all", "schedule_info", "schedule_report"}

    def _clear_tap_guard(ctx: FSMContext) -> None:
        ctx.data["last_tapped_card"] = None
        ctx.data["last_tap_retries"] = 0

    def _switch_step(ctx: FSMContext, screen: np.ndarray, cur_screen: str, target_region: int) -> StepOutcome:
        _clear_tap_guard(ctx)
        current_region = int(ctx.data.get("current_region", 0))
        if cur_screen == "schedule_all":
            close_x = find_modal_close_x(screen, threshold=0.78)
            if close_x.found:
                nav.tap(close_x.cx, close_x.cy, wait_after=0.6)
            else:
                nav.tap(1705, 155, wait_after=0.6)
            return step_continue()

        if cur_screen == "schedule_map":
            if current_region != target_region:
                step_dir = 1 if target_region > current_region else -1
                arrow_xy = (1872, 540) if step_dir > 0 else (48, 540)
                ctx.data["current_region"] = current_region + step_dir
                nav.tap(*arrow_xy, wait_after=0.75)
                return step_continue()
            nav.tap(1750, 1005, wait_after=0.8)
            return step_continue()

        return step_unexpected(f"日程切换地区时遇到非地图界面: {cur_screen}")

    def _advance_candidate_or_fallback(ctx: FSMContext) -> None:
        current_key = ctx.data.pop("active_candidate_key", None)
        candidates: List[Tuple[int, int, ScheduleCardInfo]] = ctx.data.get("candidates", [])
        if current_key is not None:
            candidates = [
                item
                for item in candidates
                if (item[0], item[2].row, item[2].col) != current_key
            ]
            ctx.data["candidates"] = candidates
        if not candidates:
            if cfg.fallback_other_regions and top_n < 11:
                ctx.data["mode"] = "fallback_regions"
                ctx.data["fallback_region"] = top_n
            else:
                ctx.data["mode"] = "done"

    def _tap_schedule_card(ctx: FSMContext, region_idx: int, card: ScheduleCardInfo) -> bool:
        unclickable: Set[Tuple[int, int, int]] = ctx.data.setdefault("unclickable_cards", set())
        key = (region_idx, card.row, card.col)
        if key in unclickable:
            return False
        if ctx.data.get("last_tapped_card") == key:
            retries = int(ctx.data.get("last_tap_retries", 0)) + 1
            ctx.data["last_tap_retries"] = retries
            if retries >= 4:
                unclickable.add(key)
                _clear_tap_guard(ctx)
                nav.log(
                    "INFO",
                    f"地区 #{region_idx + 1} 教室({card.row + 1},{card.col + 1}) 点击无响应，跳过该位置",
                )
                return False
        else:
            ctx.data["last_tapped_card"] = key
            ctx.data["last_tap_retries"] = 1
        nav.tap(card.cx, card.cy, wait_after=0.9)
        return True

    def step(ctx: FSMContext, screen: np.ndarray, cur_screen: str) -> StepOutcome:
        ctx.data.setdefault("unclickable_cards", set())
        mode = ctx.data.get("mode")
        if mode is None:
            if cur_screen in ("schedule_all", "schedule_map", "schedule_info", "schedule_report"):
                mode = "resume_map"
                ctx.data["current_region"] = 0
                ctx.data["resume_step"] = 0
                nav.log("INFO", f"检测到已在日程界面 ({cur_screen})，直接从当前地区接续")
            else:
                mode = "scan_top"
                ctx.data["scan_region"] = 0
                ctx.data["current_region"] = 0
                ctx.data["candidates"] = []
            ctx.data["mode"] = mode

        if mode == "done":
            ctx.phase = "return_lobby"
            if cur_screen == "lobby":
                executed = int(ctx.data.get("executed", 0))
                return step_done(f"日程表执行完毕（本次共完成 {executed} 次）")
            if cur_screen == "schedule_info":
                nav.tap(1445, 165, wait_after=0.6)
                return step_continue()
            if cur_screen == "schedule_all":
                close_x = find_modal_close_x(screen, threshold=0.78)
                if close_x.found:
                    nav.tap(close_x.cx, close_x.cy, wait_after=0.6)
                else:
                    nav.tap(1705, 155, wait_after=0.6)
                return step_continue()
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        if cur_screen == "schedule_report":
            ctx.phase = "confirm_report"
            _clear_tap_guard(ctx)
            conf = find_confirm_button(screen, threshold=0.78)
            tx, ty = (conf.cx, conf.cy) if conf.found else (960, 845)
            nav.tap(tx, ty, wait_after=0.8)
            ctx.data["executed"] = int(ctx.data.get("executed", 0)) + 1
            ctx.data["awaiting_report"] = False
            ctx.data["ticket_check_dirty"] = True
            if mode == "exec_candidates":
                _advance_candidate_or_fallback(ctx)
            return step_continue()

        if cur_screen == "schedule_info":
            _clear_tap_guard(ctx)
            ctx.data["ticket_check_dirty"] = True
            if ctx.data.get("awaiting_report"):
                ticks = int(ctx.data.get("report_wait_ticks", 0)) + 1
                ctx.data["report_wait_ticks"] = ticks
                if ticks <= 4:
                    nav.sleep(0.5)
                    return step_wait()
                ctx.data["awaiting_report"] = False
                ctx.data["report_wait_ticks"] = 0
                return step_unexpected("点击开始日程后未进入日程报告")

            ctx.phase = "schedule_info"
            no_ticket_bubble = has_any_text(
                ocr_recognize(screen, roi=(960, 700, 260, 100), min_score=0.45),
                ("0→-", "0->-", "0→ー", "0ー"),
            )
            if (
                not is_button_blue(screen, (720, 770, 480, 120), min_ratio=0.14)
                or _has_zero_schedule_tickets(screen)
                or no_ticket_bubble
            ):
                nav.log("INFO", "日程券已用完，结束日程")
                ctx.data["mode"] = "done"
                close_x = find_modal_close_x(screen, threshold=0.78)
                if close_x.found:
                    nav.tap(close_x.cx, close_x.cy, wait_after=0.6)
                else:
                    nav.tap(1445, 165, wait_after=0.6)
                return step_continue()

            ctx.data["awaiting_report"] = True
            ctx.data["report_wait_ticks"] = 0
            nav.tap(960, 825, wait_after=1.2)
            return step_continue()

        if ctx.data.get("awaiting_report"):
            if cur_screen == "schedule_all":
                ctx.data["executed"] = int(ctx.data.get("executed", 0)) + 1
                ctx.data["awaiting_report"] = False
                if mode == "exec_candidates":
                    _advance_candidate_or_fallback(ctx)
                return step_continue()
            if cur_screen == "unknown":
                ctx.phase = "wait_schedule_report"
                nav.tap(960, 540, wait_after=0.6)
                return step_wait()

        if cur_screen in ("schedule_map", "schedule_all"):
            if ctx.data.get("ticket_check_dirty", True):
                ctx.data["ticket_check_dirty"] = False
                if _has_zero_schedule_tickets(screen):
                    nav.log("INFO", "识别到持有日程券 0 张，结束日程")
                    ctx.data["mode"] = "done"
                    return step_continue()

            unclickable: Set[Tuple[int, int, int]] = ctx.data["unclickable_cards"]

            if mode == "scan_top":
                scan_idx = int(ctx.data.get("scan_region", 0))
                ctx.phase = f"scan_region_{scan_idx + 1}"
                if cur_screen == "schedule_map" or int(ctx.data.get("current_region", 0)) != scan_idx:
                    return _switch_step(ctx, screen, cur_screen, scan_idx)

                cards = analyze_schedule_grid(screen)
                open_cards = [
                    c for c in cards if c.available and (scan_idx, c.row, c.col) not in unclickable
                ]
                summary = ", ".join(f"({c.row + 1},{c.col + 1})={c.hearts}人" for c in open_cards)
                nav.log("INFO", f"优先地区 #{scan_idx + 1} 可用教室: [{summary}]")

                # Fast path: execute 3-heart (max affection) classrooms immediately in-place
                max_heart_cards = [c for c in open_cards if c.hearts >= 3]
                if max_heart_cards:
                    best = max_heart_cards[0]
                    nav.log(
                        "INFO",
                        f"即时执行高好感日程: 地区 #{scan_idx + 1} 教室({best.row + 1},{best.col + 1}) [好感学生 {best.hearts} 人]",
                    )
                    ctx.data["in_scan_immediate"] = True
                    if _tap_schedule_card(ctx, scan_idx, best):
                        return step_continue()
                    # If just marked unclickable, re-evaluate on next tick
                    return step_continue()

                ctx.data["in_scan_immediate"] = False
                scanned_regions: Set[int] = ctx.data.setdefault("scanned_regions", set())
                candidates: List[Tuple[int, int, ScheduleCardInfo]] = ctx.data.get("candidates", [])
                if scan_idx not in scanned_regions:
                    scanned_regions.add(scan_idx)
                    for c in open_cards:
                        candidates.append((scan_idx, c.hearts, c))
                    ctx.data["candidates"] = candidates

                if scan_idx + 1 < top_n:
                    ctx.data["scan_region"] = scan_idx + 1
                    return _switch_step(ctx, screen, cur_screen, scan_idx + 1)

                has_positive = any(h > 0 for _, h, _ in candidates)
                filtered = [item for item in candidates if (item[1] > 0 or not has_positive)]
                ctx.data["candidates"] = filtered
                ctx.data["active_candidate_key"] = None
                if filtered:
                    ctx.data["mode"] = "exec_candidates"
                elif cfg.fallback_other_regions and top_n < 11:
                    ctx.data["mode"] = "fallback_regions"
                    ctx.data["fallback_region"] = top_n
                else:
                    ctx.data["mode"] = "done"
                return step_continue()

            if mode == "exec_candidates":
                candidates = [
                    item
                    for item in ctx.data.get("candidates", [])
                    if (item[0], item[2].row, item[2].col) not in unclickable
                ]
                ctx.data["candidates"] = candidates
                if not candidates:
                    if cfg.fallback_other_regions and top_n < 11:
                        ctx.data["mode"] = "fallback_regions"
                        ctx.data["fallback_region"] = top_n
                    else:
                        ctx.data["mode"] = "done"
                    return step_continue()

                cur_r = int(ctx.data.get("current_region", 0))
                candidates.sort(
                    key=lambda item: (-item[1], abs(item[0] - cur_r), item[0], item[2].row, item[2].col)
                )
                target_r, hearts, card = candidates[0]
                ctx.data["active_candidate_key"] = (target_r, card.row, card.col)
                ctx.phase = f"exec_r{target_r + 1}_c{card.row + 1}_{card.col + 1}"
                if cur_screen == "schedule_map" or cur_r != target_r:
                    return _switch_step(ctx, screen, cur_screen, target_r)

                live_cards = analyze_schedule_grid(screen)
                match_card = next(
                    (lc for lc in live_cards if lc.row == card.row and lc.col == card.col), card
                )
                if not match_card.available or (target_r, match_card.row, match_card.col) in unclickable:
                    _advance_candidate_or_fallback(ctx)
                    return step_continue()

                nav.log(
                    "INFO",
                    f"执行日程: 优先地区 #{target_r + 1} 教室({card.row + 1},{card.col + 1}) [好感学生 {hearts} 人]",
                )
                if not _tap_schedule_card(ctx, target_r, match_card):
                    _advance_candidate_or_fallback(ctx)
                return step_continue()

            if mode in ("resume_map", "fallback_regions"):
                if mode == "resume_map":
                    target_r = int(ctx.data.get("resume_step", 0))
                    limit_r = 11
                else:
                    target_r = int(ctx.data.get("fallback_region", top_n))
                    limit_r = 11

                if target_r >= limit_r:
                    ctx.data["mode"] = "done"
                    return step_continue()

                ctx.phase = f"{mode}_r{target_r + 1}"
                if cur_screen == "schedule_map" or int(ctx.data.get("current_region", 0)) != target_r:
                    return _switch_step(ctx, screen, cur_screen, target_r)

                cards = analyze_schedule_grid(screen)
                open_cards = [
                    c for c in cards if c.available and (target_r, c.row, c.col) not in unclickable
                ]
                if not open_cards:
                    if not cfg.fallback_other_regions or target_r + 1 >= limit_r:
                        ctx.data["mode"] = "done"
                        return step_continue()
                    if mode == "resume_map":
                        ctx.data["resume_step"] = target_r + 1
                    else:
                        ctx.data["fallback_region"] = target_r + 1
                    return _switch_step(ctx, screen, cur_screen, target_r + 1)

                open_cards.sort(key=lambda c: (-c.hearts, c.row, c.col))
                best = open_cards[0]
                prefix = "顺延地区" if mode == "fallback_regions" else "当前地区"
                nav.log(
                    "INFO",
                    f"{prefix} #{target_r + 1} 执行教室({best.row + 1},{best.col + 1}) [好感学生 {best.hearts} 人]",
                )
                _tap_schedule_card(ctx, target_r, best)
                return step_continue()

        if cur_screen == "schedule":
            ctx.phase = "enter_top_region"
            _clear_tap_guard(ctx)
            if not ctx.data.get("scrolled_top"):
                for _ in range(2):
                    nav.swipe(1400, 320, 1400, 860, duration_ms=320, wait_after=0.4)
                ctx.data["scrolled_top"] = True
            nav.tap(1400, 315, wait_after=1.2)
            ctx.data["current_region"] = 0
            return step_continue()

        if cur_screen == "lobby":
            ctx.phase = "enter_schedule"
            _clear_tap_guard(ctx)
            nav.log("INFO", "进入日程表")
            nav.tap(315, 995, wait_after=1.2)
            return step_continue()

        if cur_screen != "unknown":
            ctx.phase = "return_lobby_first"
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        return step_unexpected(f"日程表未检测到预期界面 (当前={cur_screen}, 阶段={ctx.phase})")

    TaskStateMachine(
        task_id="schedule",
        nav=nav,
        step_fn=step,
        passthrough_fn=passthrough,
        timeout=timeout,
        max_steps=max_steps,
    ).run()
