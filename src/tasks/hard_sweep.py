"""Task: Hard Stage One-Click Quick Sweep (困难一键快速战斗) via FSM."""

from __future__ import annotations

from typing import List, Set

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
    detect_hard_sweep_unchecked_rows,
    find_confirm_button,
    find_modal_close_x,
    is_button_yellow,
    match_template,
)

HARD_SWEEP_TAB_XS = {
    1: 177,
    2: 415,
    3: 653,
    4: 891,
    5: 1129,
    6: 1367,
    7: 1605,
}
HARD_SWEEP_CHECKBOX_X = 1777


def run_quick_sweep(
    nav: Navigator,
    task_id: str,
    label_prefix: str,
    preset_tabs: List[int],
    default_tab: int,
    use_max: bool,
    count: int = 1,
    timeout: float = 120.0,
    max_steps: int = 120,
) -> None:
    """Shared one-click quick sweep FSM for Hard and Normal preset tabs."""
    tabs = [int(t) for t in (preset_tabs or [default_tab]) if int(t) in HARD_SWEEP_TAB_XS]
    if not tabs:
        tabs = [default_tab]
    target_count = max(1, min(99, int(count)))

    def passthrough(ctx: FSMContext) -> Set[str]:
        if ctx.data.get("all_tabs_done"):
            return set()
        allowed = {"hard_sweep_modal", "sweep_done"}
        if ctx.data.get("awaiting_sweep_result"):
            allowed.add("notice")
        return allowed

    def _reset_tab_flags(ctx: FSMContext) -> None:
        ctx.data["tab_switched"] = False
        ctx.data["rows_checked"] = False
        ctx.data["max_tapped"] = False

    def step(ctx: FSMContext, screen: np.ndarray, cur_screen: str) -> StepOutcome:
        tab_idx = int(ctx.data.get("tab_idx", 0))
        all_done = tab_idx >= len(tabs)
        ctx.data["all_tabs_done"] = all_done

        if all_done:
            ctx.phase = "return_lobby"
            if cur_screen == "lobby":
                return step_done(f"{label_prefix}一键快速战斗完成")
            if cur_screen == "hard_sweep_modal":
                close_x = find_modal_close_x(screen, threshold=0.78)
                if close_x.found:
                    nav.tap(close_x.cx, close_x.cy, wait_after=0.6)
                else:
                    nav.tap(1830, 155, wait_after=0.6)
                return step_continue()
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        current_tab = tabs[tab_idx]

        if cur_screen == "sweep_done" or match_template(
            screen, "modal_sweep_done", roi=(760, 90, 400, 120), threshold=0.78
        ).found:
            tx, ty = find_sweep_done_confirm_xy(screen)
            nav.tap(tx, ty, wait_after=0.7)
            nav.log("OK", f"{label_prefix}预设组 {current_tab} 扫荡完成")
            ctx.data["awaiting_sweep_result"] = False
            ctx.data["modal_wait_ticks"] = 0
            _reset_tab_flags(ctx)
            ctx.data["tab_idx"] = tab_idx + 1
            return step_continue()

        if ctx.data.get("awaiting_sweep_result") and cur_screen == "notice":
            boxes = ocr_recognize(screen, min_score=0.50)
            if has_any_text(boxes, _HIGH_RISK_SPEND_KEYWORDS, roi=(420, 180, 1080, 680), min_score=0.50):
                cancel_box = find_text(boxes, ("取消", "关闭"), roi=(0, 120, 1920, 960), exact=True, max_len=4)
                tx, ty = (cancel_box.cx, cancel_box.cy) if cancel_box is not None else (770, 770)
                nav.log("WARN", f"{label_prefix}预设组 {current_tab}: 拦截到高危消费弹窗，点击取消并跳过")
                nav.tap(tx, ty, wait_after=0.7)
                ctx.data["awaiting_sweep_result"] = False
                _reset_tab_flags(ctx)
                ctx.data["tab_idx"] = tab_idx + 1
                return step_continue()
            conf = find_confirm_button(screen, threshold=0.80)
            if conf.found:
                nav.tap(conf.cx, conf.cy, wait_after=0.9)
            else:
                nav.tap_text(
                    ("确认", "确定"),
                    fallback_xy=(1151, 875),
                    roi=(900, 700, 500, 300),
                    exact=True,
                    wait_after=0.9,
                    screen=screen,
                )
            return step_continue()

        if cur_screen == "hard_sweep_modal":
            if ctx.data.get("awaiting_sweep_result"):
                ticks = int(ctx.data.get("modal_wait_ticks", 0)) + 1
                ctx.data["modal_wait_ticks"] = ticks
                if ticks <= 4:
                    nav.sleep(0.5)
                    return step_wait()
                ctx.data["awaiting_sweep_result"] = False
                ctx.data["modal_wait_ticks"] = 0
                return step_unexpected(f"{label_prefix}预设组 {current_tab}: 点击扫荡后未弹出完成窗口")

            ctx.phase = f"tab_{current_tab}"
            if not ctx.data.get("tab_switched"):
                nav.log("INFO", f"{label_prefix}扫荡切换到预设组 {current_tab}")
                nav.tap(HARD_SWEEP_TAB_XS[current_tab], 247, wait_after=0.6)
                ctx.data["tab_switched"] = True
                ctx.data["rows_checked"] = False
                ctx.data["max_tapped"] = False
                return step_continue()

            if not ctx.data.get("rows_checked"):
                unchecked_ys = detect_hard_sweep_unchecked_rows(screen)
                ctx.data["rows_checked"] = True
                if unchecked_ys:
                    nav.log("INFO", f"预设组 {current_tab}: 勾选 {len(unchecked_ys)} 个可用关卡行 {unchecked_ys}")
                    for ry in unchecked_ys:
                        nav.tap(HARD_SWEEP_CHECKBOX_X, ry, wait_after=0.35)
                    return step_continue()

            if not ctx.data.get("max_tapped"):
                if use_max:
                    nav.tap_text(
                        ("最大值", "最大"),
                        fallback_xy=(1228, 890),
                        roi=(1120, 840, 200, 100),
                        wait_after=0.45,
                        screen=screen,
                    )
                    ctx.data["max_tapped"] = True
                    return step_continue()
                if target_count > 1:
                    for _ in range(min(98, target_count - 1)):
                        nav.tap(1118, 888, wait_after=0.22)
                    ctx.data["max_tapped"] = True
                    return step_continue()
                ctx.data["max_tapped"] = True

            if not is_button_yellow(screen, (1490, 855, 360, 90)):
                nav.log("INFO", f"预设组 {current_tab} 今日已扫荡或体力不足，跳过")
                _reset_tab_flags(ctx)
                ctx.data["tab_idx"] = tab_idx + 1
                return step_continue()

            ctx.data["awaiting_sweep_result"] = True
            ctx.data["modal_wait_ticks"] = 0
            nav.tap(1689, 888, wait_after=0.9)
            return step_continue()

        if ctx.data.get("awaiting_sweep_result"):
            nav.sleep(0.5)
            return step_wait()

        if cur_screen == "mission":
            ctx.phase = "open_quick_sweep"
            nav.log("INFO", "任务选择界面 -> 打开一键快速战斗")
            m = match_template(screen, "btn_quick_sweep_entry", roi=(660, 820, 290, 120), threshold=0.78)
            if m.found:
                nav.tap(m.cx, m.cy, wait_after=1.0)
            else:
                nav.tap_text(
                    ("一键快速战斗",),
                    fallback_xy=(803, 884),
                    roi=(500, 800, 600, 160),
                    wait_after=1.0,
                    screen=screen,
                )
            return step_continue()

        if cur_screen == "campaign":
            ctx.phase = "open_mission"
            nav.log("INFO", "业务区 -> 进入任务界面")
            nav.tap_template(
                "btn_campaign_mission",
                (1200, 340),
                roi=(1020, 190, 380, 280),
                wait_after=1.2,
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

        if cur_screen != "unknown":
            ctx.phase = "return_lobby_first"
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        return step_unexpected(f"{label_prefix}一键扫荡未检测到预期界面 (当前={cur_screen})")

    TaskStateMachine(
        task_id=task_id,
        nav=nav,
        step_fn=step,
        passthrough_fn=passthrough,
        timeout=timeout,
        max_steps=max_steps,
    ).run()


def run_hard_sweep(nav: Navigator, timeout: float = 120.0, max_steps: int = 120) -> None:
    cfg = nav.config.hard_sweep
    if cfg.use_target_mode and any(t.enabled for t in cfg.targets):
        from .quick_sweep_target import run_quick_sweep_by_targets

        run_quick_sweep_by_targets(
            nav=nav,
            task_id="hard_sweep",
            label_prefix="困难目标扫荡",
            difficulty="hard",
            default_category="eleph",
            targets=cfg.targets,
            preset_tab=cfg.target_preset_tab,
            pick_stage_index=cfg.pick_stage_index,
            match_threshold=cfg.match_threshold,
            batch_sweeps=cfg.batch_sweeps,
            stage_ap_cost=20,
            timeout=max(timeout, 120.0 + len(cfg.targets) * 180.0),
            max_steps=max(max_steps, 120 + len(cfg.targets) * 160),
        )
        return
    run_quick_sweep(
        nav=nav,
        task_id="hard_sweep",
        label_prefix="困难",
        preset_tabs=cfg.preset_tabs,
        default_tab=2,
        use_max=cfg.use_max,
        count=1,
        timeout=timeout,
        max_steps=max_steps,
    )
