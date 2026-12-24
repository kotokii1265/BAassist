"""Task: Tactical Challenge (战术对抗赛) via FSM — stops immediately on 0 tickets."""

from __future__ import annotations

import re
from typing import Optional, Set, Tuple

import numpy as np

from ..navigator import Navigator
from ..ocr import find_text, has_any_text, ocr_recognize
from ..state_machine import (
    FSMContext,
    StepOutcome,
    TaskStateMachine,
    step_continue,
    step_done,
    step_unexpected,
    step_wait,
)
from ..vision import find_confirm_button, find_modal_close_x, is_button_yellow, match_template

OPPONENT_SLOTS = {
    1: (1250, 345),
    2: (1250, 565),
    3: (1250, 785),
}

_TICKET_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_COOLDOWN_RE = re.compile(r"(\d{1,2})\s*:\s*(\d{2})")


def parse_pvp_tickets_and_cooldown(screen: np.ndarray) -> Tuple[Optional[Tuple[int, int]], int]:
    """Parse PvP remaining tickets (e.g. '4/5') and cooldown seconds from bottom-left HUD."""
    boxes = ocr_recognize(screen, roi=(80, 700, 340, 125), min_score=0.45)
    tickets: Optional[Tuple[int, int]] = None
    cooldown_sec = 0

    for b in boxes:
        if tickets is None and b.cy < 765:
            m = _TICKET_RE.search(b.text)
            if m:
                tickets = (int(m.group(1)), int(m.group(2)))
        if b.cy >= 760:
            m_cd = _COOLDOWN_RE.search(b.text)
            if m_cd:
                cooldown_sec = max(cooldown_sec, int(m_cd.group(1)) * 60 + int(m_cd.group(2)))

    return tickets, cooldown_sec


def run_pvp(
    nav: Navigator,
    timeout: Optional[float] = None,
    max_steps: Optional[int] = None,
    cooldown_wait: float = 62.0,
) -> None:
    pvp_cfg = nav.config.pvp
    target_battles = max(0, int(pvp_cfg.battles))
    slot_xy = OPPONENT_SLOTS.get(pvp_cfg.opponent_slot, OPPONENT_SLOTS[1])
    if timeout is None:
        per_battle = 95.0 if pvp_cfg.skip_battle else 190.0
        effective_timeout = max(240.0, 90.0 + target_battles * per_battle)
    else:
        effective_timeout = float(timeout)
    if max_steps is None:
        effective_max_steps = max(200, 80 + target_battles * (50 if pvp_cfg.skip_battle else 120))
    else:
        effective_max_steps = int(max_steps)

    def passthrough(ctx: FSMContext) -> Set[str]:
        battles_done = int(ctx.data.get("battles_done", 0))
        rewards_done = bool(ctx.data.get("rewards_done", not pvp_cfg.claim_rewards))
        if battles_done >= target_battles and rewards_done:
            return set()
        return {"pvp_opp", "pvp_formation", "pvp_result", "battle_result", "notice"}

    def step(ctx: FSMContext, screen: np.ndarray, cur_screen: str) -> StepOutcome:
        battles_done = int(ctx.data.get("battles_done", 0))
        rewards_done = bool(ctx.data.get("rewards_done", not pvp_cfg.claim_rewards))
        all_done = battles_done >= target_battles and rewards_done

        if cur_screen == "pvp_result":
            ctx.phase = "confirm_result"
            nav.log("INFO", "确认竞技场战斗结算")
            conf = find_confirm_button(screen, threshold=0.78)
            tx, ty = (conf.cx, conf.cy) if conf.found else (960, 815)
            nav.tap(tx, ty, wait_after=1.0)
            ctx.data["battles_done"] = battles_done + 1
            ctx.data["waiting_battle_end"] = False
            ctx.data["opp_taps"] = 0
            ctx.data["cooldown_waited"] = False
            ctx.data["ticket_checked_for_round"] = False
            return step_continue()

        if cur_screen == "battle_result":
            ctx.phase = "confirm_battle_result"
            nav.log("INFO", "识别到『完成战斗』结算界面，点击确认")
            box = (
                find_text(
                    screen,
                    ("确认", "确定"),
                    roi=(1400, 850, 520, 230),
                    exact=True,
                    min_score=0.55,
                )
                or find_text(
                    screen,
                    ("确认", "确定"),
                    roi=(600, 860, 720, 200),
                    exact=True,
                    min_score=0.55,
                )
                or find_text(
                    screen,
                    ("确认", "确定"),
                    roi=(0, 120, 1920, 960),
                    exact=True,
                    min_score=0.55,
                )
            )
            tx, ty = (box.cx, box.cy) if box is not None else (1755, 998)
            nav.tap(tx, ty, wait_after=1.1)
            ctx.data["battles_done"] = battles_done + 1
            ctx.data["waiting_battle_end"] = False
            ctx.data["opp_taps"] = 0
            ctx.data["cooldown_waited"] = False
            ctx.data["ticket_checked_for_round"] = False
            return step_continue()

        if cur_screen == "pvp_formation":
            if all_done or battles_done >= target_battles:
                ctx.phase = "return_lobby"
                return nav.return_lobby_step(screen, cur_screen, ctx.data)

            ctx.phase = f"formation_{battles_done + 1}"
            if pvp_cfg.skip_battle and not ctx.data.get("skip_toggled"):
                skip_un = match_template(
                    screen, "pvp_skip_unchecked", roi=(1620, 860, 290, 100), threshold=0.78
                )
                skip_ch = match_template(
                    screen, "pvp_skip_checked", roi=(1620, 860, 290, 100), threshold=0.78
                )
                if skip_un.found and (not skip_ch.found or skip_un.score > skip_ch.score + 0.02):
                    nav.tap(skip_un.cx, skip_un.cy, wait_after=0.5)
                    ctx.data["skip_toggled"] = True
                    nav.log("INFO", "已勾选『跳过对抗赛』")
                    return step_continue()

            ctx.data["waiting_battle_end"] = True
            ctx.data["opp_taps"] = 0
            ctx.data["skip_toggled"] = False
            nav.tap(1760, 1005, wait_after=1.2)
            return step_continue()

        if cur_screen == "pvp_opp":
            if battles_done >= target_battles:
                close_x = find_modal_close_x(screen, threshold=0.78)
                if close_x.found:
                    nav.tap(close_x.cx, close_x.cy, wait_after=0.6)
                else:
                    nav.tap(1445, 165, wait_after=0.6)
                return step_continue()

            ctx.phase = f"enter_formation_{battles_done + 1}"
            ctx.data["opp_taps"] = 0
            nav.tap(960, 835, wait_after=1.4)
            return step_continue()

        if cur_screen == "notice":
            full_boxes = ocr_recognize(screen, min_score=0.50)
            if has_any_text(full_boxes, ("战斗中", "技能蓄能", "撤退", "提示!")):
                conf_box = find_text(full_boxes, ("确认", "确定"), exact=True, max_len=4)
                tx, ty = (conf_box.cx, conf_box.cy) if conf_box is not None else (960, 984)
                nav.log("INFO", "确认战败提示界面")
                nav.tap(tx, ty, wait_after=1.0)
                return step_continue()
            notice_boxes = ocr_recognize(screen, roi=(420, 160, 1080, 760), min_score=0.50)
            is_purchase_risk = has_any_text(notice_boxes, ("青辉石", "购买"))
            is_no_ticket = is_purchase_risk or has_any_text(
                notice_boxes, ("不足", "用完", "没有挑战券")
            )
            if is_purchase_risk:
                cancel_box = find_text(notice_boxes, ("取消", "关闭"), exact=True, max_len=4)
                if cancel_box is not None:
                    nav.tap(cancel_box.cx, cancel_box.cy, wait_after=0.6)
                else:
                    close_x = find_modal_close_x(screen, threshold=0.78)
                    if close_x.found:
                        nav.tap(close_x.cx, close_x.cy, wait_after=0.6)
                    else:
                        nav.tap(770, 770, wait_after=0.6)
                nav.log("INFO", "检测到补充挑战券/消耗青辉石提示，已取消并结束挑战")
                ctx.data["battles_done"] = target_battles
                return step_continue()

            conf = find_confirm_button(screen, threshold=0.78)
            if conf.found:
                nav.tap(conf.cx, conf.cy, wait_after=0.6)
            else:
                conf_box = find_text(notice_boxes, ("确认", "确定"), exact=True, max_len=4)
                tx, ty = (conf_box.cx, conf_box.cy) if conf_box is not None else (960, 770)
                nav.tap(tx, ty, wait_after=0.6)

            if is_no_ticket:
                nav.log("INFO", "检测到挑战券不足/已用完提示，结束战斗轮次")
                ctx.data["battles_done"] = target_battles
                return step_continue()

            if not ctx.data.get("cooldown_waited"):
                ctx.data["cooldown_waited"] = True
                ctx.data["opp_taps"] = 0
                ctx.data["ticket_checked_for_round"] = False
                nav.log("INFO", f"检测到对抗赛冷却中，等待 {cooldown_wait:.0f} 秒后重试...")
                if cooldown_wait > 0:
                    nav.sleep(cooldown_wait)
            else:
                nav.log("WARN", "冷却等待后仍弹出提示（可能挑战券已用完），结束战斗轮次")
                ctx.data["battles_done"] = target_battles
            return step_continue()

        if cur_screen == "pvp":
            ctx.data["waiting_battle_end"] = False
            if battles_done < target_battles:
                if not ctx.data.get("ticket_checked_for_round"):
                    ctx.data["ticket_checked_for_round"] = True
                    tickets, cd_sec = parse_pvp_tickets_and_cooldown(screen)
                    if tickets is not None and tickets[0] <= 0:
                        nav.log(
                            "INFO",
                            f"检测到持有挑战券 {tickets[0]}/{tickets[1]}，挑战券已用完，不再继续挑战",
                        )
                        ctx.data["battles_done"] = target_battles
                        return step_continue()
                    if (tickets is None or tickets[0] > 0) and cd_sec > 0 and not ctx.data.get("cooldown_waited"):
                        wait_s = min(cooldown_wait, float(cd_sec) + 2.0) if cooldown_wait > 0 else 0.0
                        ctx.data["cooldown_waited"] = True
                        ctx.data["ticket_checked_for_round"] = False
                        nav.log("INFO", f"检测到对抗赛冷却剩余 {cd_sec} 秒，等待 {wait_s:.0f} 秒后继续...")
                        if wait_s > 0:
                            nav.sleep(wait_s)
                        return step_continue()

                opp_taps = int(ctx.data.get("opp_taps", 0))
                if opp_taps >= 2:
                    nav.log("WARN", "未弹出对战对手窗口（可能挑战券已用完），结束战斗轮次")
                    ctx.data["battles_done"] = target_battles
                    return step_continue()

                ctx.phase = f"select_opponent_{battles_done + 1}"
                nav.log("INFO", f"战术对抗赛第 {battles_done + 1}/{target_battles} 场")
                ctx.data["opp_taps"] = opp_taps + 1
                nav.tap(*slot_xy, wait_after=0.9)
                return step_continue()

            if not rewards_done:
                ctx.phase = "claim_rewards"
                time_taps = int(ctx.data.get("time_reward_taps", 0))
                daily_taps = int(ctx.data.get("daily_reward_taps", 0))
                if time_taps < 3 and is_button_yellow(screen, (430, 540, 195, 95)):
                    nav.log("INFO", "领取战术对抗赛时间奖励")
                    ctx.data["time_reward_taps"] = time_taps + 1
                    ctx.data["reward_empty_checks"] = 0
                    nav.tap(528, 588, wait_after=1.0)
                    return step_continue()
                if daily_taps < 3 and is_button_yellow(screen, (430, 655, 195, 95)):
                    nav.log("INFO", "领取战术对抗赛每日奖励")
                    ctx.data["daily_reward_taps"] = daily_taps + 1
                    ctx.data["reward_empty_checks"] = 0
                    nav.tap(528, 703, wait_after=1.0)
                    return step_continue()

                checks = int(ctx.data.get("reward_empty_checks", 0)) + 1
                ctx.data["reward_empty_checks"] = checks
                if checks < 2:
                    nav.sleep(0.35)
                    return step_continue()
                ctx.data["rewards_done"] = True

            ctx.phase = "return_lobby"
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        if all_done:
            ctx.phase = "return_lobby"
            if cur_screen == "lobby":
                return step_done("战术对抗赛完成")
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        if cur_screen == "campaign":
            ctx.phase = "enter_pvp"
            nav.log("INFO", "业务区 -> 进入战术对抗赛")
            m = match_template(screen, "btn_campaign_pvp", roi=(1160, 800, 450, 140), threshold=0.78)
            if m.found:
                nav.tap(m.cx, m.cy, wait_after=1.2)
            else:
                nav.tap_text(
                    ("战术对抗赛",),
                    fallback_xy=(1325, 875),
                    roi=(1160, 780, 360, 160),
                    wait_after=1.2,
                    screen=screen,
                )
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

        if cur_screen == "unknown" and ctx.data.get("waiting_battle_end"):
            ctx.phase = "battle_wait"
            nav.tap(960, 920, wait_after=1.8)
            return step_wait()

        if cur_screen != "unknown":
            ctx.phase = "return_lobby_first"
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        return step_unexpected(f"战术对抗赛未检测到预期界面 (当前={cur_screen}, 阶段={ctx.phase})")

    TaskStateMachine(
        task_id="pvp",
        nav=nav,
        step_fn=step,
        passthrough_fn=passthrough,
        timeout=effective_timeout,
        max_steps=effective_max_steps,
    ).run()
