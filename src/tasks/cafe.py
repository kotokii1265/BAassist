"""Task: Cafe 1 & 2 via FSM — pat ONLY students with yellow 3-ray head symbols."""

from __future__ import annotations

import re
from typing import Set

import numpy as np

from ..navigator import Navigator
from ..ocr import ocr_recognize
from ..state_machine import (
    FSMContext,
    StepOutcome,
    TaskStateMachine,
    step_continue,
    step_done,
    step_unexpected,
)
from ..vision import (
    detect_cafe_head_symbols,
    find_confirm_button,
    find_modal_close_x,
    is_button_yellow,
    match_template,
)

INVITE_ROW_YS = [342, 460, 578, 696, 814]
_CAFE_TIMER_RE = re.compile(r"\d{1,2}\s*:\s*\d{2}\s*:\s*\d{2}")


def _has_invite_cooldown(screen: np.ndarray) -> bool:
    boxes = ocr_recognize(screen, roi=(1235, 865, 195, 65), min_score=0.45)
    return any(_CAFE_TIMER_RE.search(b.text) for b in boxes)


def run_cafe(nav: Navigator, timeout: float = 150.0, max_steps: int = 120) -> None:
    cfg = nav.config.cafe
    max_pats_per_round = max(1, int(cfg.max_pat_passes)) * 10

    def _init_flags(ctx: FSMContext, cur_screen: str) -> None:
        if ctx.data.get("initialized"):
            return
        ctx.data["initialized"] = True
        ctx.data["cafe1_pat_done"] = False
        ctx.data["earnings_done"] = not cfg.claim_earnings
        ctx.data["cafe1_invite_done"] = not cfg.use_invite
        ctx.data["cafe1_post_done"] = not cfg.use_invite
        ctx.data["cafe2_pat_done"] = not cfg.visit_cafe2
        ctx.data["cafe2_invite_done"] = not (cfg.visit_cafe2 and cfg.use_invite)
        ctx.data["cafe2_post_done"] = not (cfg.visit_cafe2 and cfg.use_invite)
        ctx.data["pat_count"] = 0
        ctx.data["zero_sym_checks"] = 0
        ctx.data["last_cafe_num"] = 2 if cur_screen == "cafe_2" else 1
        if cur_screen == "cafe_2" and not cfg.claim_earnings:
            # Resumed directly in Cafe 2 without needing Cafe 1 earnings
            ctx.data["cafe1_pat_done"] = True
            ctx.data["cafe1_invite_done"] = True
            ctx.data["cafe1_post_done"] = True

    def _is_all_done(ctx: FSMContext) -> bool:
        return bool(
            ctx.data.get("cafe1_pat_done")
            and ctx.data.get("earnings_done")
            and ctx.data.get("cafe1_invite_done")
            and ctx.data.get("cafe1_post_done")
            and ctx.data.get("cafe2_pat_done")
            and ctx.data.get("cafe2_invite_done")
            and ctx.data.get("cafe2_post_done")
        )

    def passthrough(ctx: FSMContext) -> Set[str]:
        if ctx.data.get("initialized") and _is_all_done(ctx):
            return set()
        allowed = {"cafe_intro", "cafe_earnings", "cafe_invite"}
        if ctx.data.get("awaiting_invite_confirm"):
            allowed.add("notice")
        return allowed

    def _reset_pat_counters(ctx: FSMContext) -> None:
        ctx.data["pat_count"] = 0
        ctx.data["zero_sym_checks"] = 0
        ctx.data["blocked_syms"] = []
        ctx.data["last_sym_xy"] = None
        ctx.data["same_sym_attempts"] = 0

    _PAT_OFFSETS = ((0, 0), (18, 22), (-16, 20), (30, 8))

    def _pat_step(ctx: FSMContext, screen: np.ndarray, cafe_label: str, done_key: str) -> StepOutcome:
        pat_count = int(ctx.data.get("pat_count", 0))
        if pat_count < max_pats_per_round:
            blocked = ctx.data.setdefault("blocked_syms", [])
            symbols = [
                sym
                for sym in detect_cafe_head_symbols(screen)
                if not any(abs(sym.x - bx) < 35 and abs(sym.y - by) < 35 for bx, by in blocked)
            ]
            if symbols:
                target = symbols[0]
                ctx.data["zero_sym_checks"] = 0
                last_xy = ctx.data.get("last_sym_xy")
                if last_xy is not None and abs(target.x - last_xy[0]) < 35 and abs(target.y - last_xy[1]) < 35:
                    attempts = int(ctx.data.get("same_sym_attempts", 0)) + 1
                else:
                    attempts = 0
                ctx.data["last_sym_xy"] = (target.x, target.y)
                ctx.data["same_sym_attempts"] = attempts

                if attempts >= len(_PAT_OFFSETS):
                    blocked.append((target.x, target.y))
                    ctx.data["last_sym_xy"] = None
                    ctx.data["same_sym_attempts"] = 0
                    nav.log(
                        "INFO",
                        f"{cafe_label}: 该位置连续尝试 {len(_PAT_OFFSETS)} 次仍未消散（可能被遮挡），暂跳过该符号",
                    )
                    return step_continue()

                dx, dy = _PAT_OFFSETS[attempts]
                tx = max(180, min(1880, target.tap_x + dx))
                ty = max(170, min(915, target.tap_y + dy))
                ctx.data["pat_count"] = pat_count + 1
                nav.log(
                    "INFO",
                    f"{cafe_label}: 检测到头顶符号 ({target.x},{target.y}) [置信度 {target.score:.2f}]，点击摸头 ({tx},{ty})",
                )
                nav.tap(tx, ty, wait_after=0.8, jitter=1)
                return step_continue()

            zero_checks = int(ctx.data.get("zero_sym_checks", 0)) + 1
            ctx.data["zero_sym_checks"] = zero_checks
            if zero_checks < 2:
                nav.sleep(0.65)
                return step_continue()

        nav.log("INFO", f"{cafe_label}: 本轮共摸头 {pat_count} 次")
        ctx.data[done_key] = True
        _reset_pat_counters(ctx)
        return step_continue()

    def step(ctx: FSMContext, screen: np.ndarray, cur_screen: str) -> StepOutcome:
        _init_flags(ctx, cur_screen)

        if _is_all_done(ctx):
            ctx.phase = "return_lobby"
            if cur_screen == "lobby":
                return step_done("咖啡厅日常完成")
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        if cur_screen == "cafe_intro":
            ctx.phase = "dismiss_intro"
            nav.log("INFO", "关闭咖啡厅到访说明弹窗")
            conf = find_confirm_button(screen, threshold=0.78)
            if conf.found:
                nav.tap(conf.cx, conf.cy, wait_after=0.8)
            else:
                close_x = find_modal_close_x(screen, threshold=0.78)
                if close_x.found:
                    nav.tap(close_x.cx, close_x.cy, wait_after=0.8)
                else:
                    nav.tap(960, 690, wait_after=0.8)
            return step_continue()

        if cur_screen == "cafe_earnings":
            ctx.phase = "claim_earnings"
            if is_button_yellow(screen, (800, 745, 320, 100)):
                nav.tap(960, 795, wait_after=1.0)
                return step_continue()

            nav.log("OK", "咖啡厅收益检查/领取完成")
            ctx.data["earnings_done"] = True
            close_x = find_modal_close_x(screen, threshold=0.78)
            if close_x.found:
                nav.tap(close_x.cx, close_x.cy, wait_after=0.6)
            else:
                nav.tap(1475, 225, wait_after=0.6)
            return step_continue()

        if cur_screen == "cafe_invite":
            ctx.phase = "select_invite"
            cafe_num = int(ctx.data.get("last_cafe_num", 1))
            slot_val = cfg.cafe2_invite_slot if cafe_num == 2 else cfg.cafe1_invite_slot
            row_idx = max(0, min(len(INVITE_ROW_YS) - 1, int(slot_val) - 1))
            nav.log("INFO", f"{cafe_num}号店: 邀请列表第 {row_idx + 1} 位学生")
            ctx.data["awaiting_invite_confirm"] = True
            nav.tap(1155, INVITE_ROW_YS[row_idx], wait_after=0.8)
            return step_continue()

        if ctx.data.get("awaiting_invite_confirm") and cur_screen == "notice":
            ctx.phase = "confirm_invite"
            conf = find_confirm_button(screen, threshold=0.78)
            tx, ty = (conf.cx, conf.cy) if conf.found else (1150, 770)
            nav.tap(tx, ty, wait_after=2.5)
            cafe_num = int(ctx.data.get("last_cafe_num", 1))
            ctx.data[f"cafe{cafe_num}_invite_done"] = True
            ctx.data["awaiting_invite_confirm"] = False
            _reset_pat_counters(ctx)
            return step_continue()

        if cur_screen in ("cafe_1", "cafe"):
            ctx.data["last_cafe_num"] = 1
            if not ctx.data.get("cafe1_pat_done"):
                ctx.phase = "cafe1_pat"
                return _pat_step(ctx, screen, "1号店", "cafe1_pat_done")

            if not ctx.data.get("earnings_done"):
                ctx.phase = "cafe1_open_earnings"
                nav.log("INFO", "检查咖啡厅收益")
                nav.tap(1780, 965, wait_after=0.9)
                return step_continue()

            if not ctx.data.get("cafe1_invite_done"):
                ctx.phase = "cafe1_invite"
                if (
                    match_template(
                        screen, "cafe_invite_ready", roi=(1240, 855, 190, 85), threshold=0.75
                    ).found
                    and not _has_invite_cooldown(screen)
                ):
                    nav.tap(1335, 965, wait_after=0.9)
                    return step_continue()
                nav.log("INFO", "1号店: 邀请券冷却中，跳过邀请")
                ctx.data["cafe1_invite_done"] = True
                ctx.data["cafe1_post_done"] = True
                return step_continue()

            if not ctx.data.get("cafe1_post_done"):
                ctx.phase = "cafe1_post_pat"
                return _pat_step(ctx, screen, "1号店(邀请后)", "cafe1_post_done")

            if not (ctx.data.get("cafe2_pat_done") and ctx.data.get("cafe2_invite_done") and ctx.data.get("cafe2_post_done")):
                ctx.phase = "goto_cafe2"
                nav.log("INFO", "切换到咖啡厅 2号店")
                _reset_pat_counters(ctx)
                nav.tap(190, 158, wait_after=2.2)
                return step_continue()

            ctx.phase = "return_lobby"
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        if cur_screen == "cafe_2":
            ctx.data["last_cafe_num"] = 2
            if not ctx.data.get("cafe2_pat_done"):
                ctx.phase = "cafe2_pat"
                return _pat_step(ctx, screen, "2号店", "cafe2_pat_done")

            if not ctx.data.get("cafe2_invite_done"):
                ctx.phase = "cafe2_invite"
                if (
                    match_template(
                        screen, "cafe_invite_ready", roi=(1240, 855, 190, 85), threshold=0.75
                    ).found
                    and not _has_invite_cooldown(screen)
                ):
                    nav.tap(1335, 965, wait_after=0.9)
                    return step_continue()
                nav.log("INFO", "2号店: 邀请券冷却中，跳过邀请")
                ctx.data["cafe2_invite_done"] = True
                ctx.data["cafe2_post_done"] = True
                return step_continue()

            if not ctx.data.get("cafe2_post_done"):
                ctx.phase = "cafe2_post_pat"
                return _pat_step(ctx, screen, "2号店(邀请后)", "cafe2_post_done")

            if not (ctx.data.get("cafe1_pat_done") and ctx.data.get("earnings_done") and ctx.data.get("cafe1_invite_done") and ctx.data.get("cafe1_post_done")):
                ctx.phase = "goto_cafe1"
                nav.log("INFO", "切换到 1号店检查摸头与收益")
                _reset_pat_counters(ctx)
                nav.tap(190, 158, wait_after=2.2)
                return step_continue()

            ctx.phase = "return_lobby"
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        if cur_screen == "lobby":
            ctx.phase = "enter_cafe"
            nav.log("INFO", "进入咖啡厅 1号店")
            nav.tap(135, 995, wait_after=2.2)
            return step_continue()

        if cur_screen != "unknown":
            ctx.phase = "return_lobby_first"
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        return step_unexpected(f"咖啡厅未检测到预期界面 (当前={cur_screen}, 阶段={ctx.phase})")

    TaskStateMachine(
        task_id="cafe",
        nav=nav,
        step_fn=step,
        passthrough_fn=passthrough,
        timeout=timeout,
        max_steps=max_steps,
    ).run()
