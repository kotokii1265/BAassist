"""Shared Quick Sweep preset + '登记目标' target-farming FSM for Normal & Hard stages.

Supports:
- Category filtering in '显示设置' ('装备' / '神名文字' / '材料')
- Equipment T-tier filtering ('T1'..'T10') with automatic scroll to reveal T8..T10
- Cross-screen template matching for both Blueprint cards and hexagonal '神名文字' portraits
- Row difficulty filtering ('normal' / 'hard') & picking N-th or ALL available rows
- Closed-loop bottom sweep count adjustment ('最小值'/'-'/'+'/'最大值') with AP preview
  cross-checking and daily-attempt cap stall detection (e.g. Hard stage '3/3')
- Strict Pyroxene / AP-buy high-risk spend protection
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Set, Tuple

import numpy as np

from ..config import MaterialTargetConfig
from ..material_library import infer_category_from_text, infer_tier_from_text
from ..material_matcher import (
    count_material_in_sweep_done,
    find_selected_register_cells,
    match_material_in_register_grid,
    prepare_material_template,
)
from ..navigator import Navigator
from ..ocr import find_text, has_any_text, ocr_recognize
from ..paths import get_app_dir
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
    HARD_SWEEP_ROW_YS,
    detect_quick_sweep_available_rows,
    find_confirm_button,
    find_modal_close_x,
    find_skip_button,
    is_button_yellow,
    is_display_settings_open,
    is_register_target_open,
    load_image,
    match_template,
    read_current_ap,
    read_quick_sweep_ap_preview,
    read_quick_sweep_count,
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

# Calibrated 1080p coordinates for '一键快速战斗' (hard_sweep_modal)
QS_CLEAR_SELECT_XY = (1727, 345)
QS_REGISTER_TARGET_XY = (214, 887)
QS_MIN_BTN_XY = (796, 885)
QS_MINUS_BTN_XY = (901, 888)
QS_PLUS_BTN_XY = (1118, 888)
QS_MAX_BTN_XY = (1228, 885)
QS_START_BTN_XY = (1668, 882)
QS_START_BTN_ROI = (1490, 855, 360, 90)

# Calibrated 1080p coordinates for '目标选择' (register_target_modal)
REG_FILTER_BTN_XY = (1576, 262)
REG_SORT_BTN_XY = (1779, 264)
REG_CONFIRM_BTN_XY = (1660, 879)

# Calibrated 1080p coordinates for '显示设置' (display_settings_modal)
DISP_RESET_BTN_XY = (1662, 243)
DISP_ELEPH_CHK_XY = (540, 427)
DISP_EQUIP_CHK_XY = (866, 427)
DISP_MAT_CHK_XY = (1221, 427)
DISP_CONFIRM_BTN_XY = (1147, 890)

_CATEGORY_FILTER_META = {
    "eleph": ("神名文字", DISP_ELEPH_CHK_XY),
    "equipment": ("装备", DISP_EQUIP_CHK_XY),
    "material": ("材料", DISP_MAT_CHK_XY),
}

_MAX_REG_SCROLLS = 14
_MAX_DISP_TIER_SCROLLS = 2
_MAX_ROW_SCROLLS = 3
_MAX_COUNT_CORRECTIONS = 5
_TARGET_CHANGE_NOTICE_KWS = ("改变对象", "重置所选关卡", "确定要更改")


@dataclass
class _TargetState:
    cfg: MaterialTargetConfig
    template: np.ndarray
    effective_category: str
    effective_tier: int
    completed: bool = False
    done_sweeps: int = 0
    done_drops: int = 0
    registered: bool = False


def _resolve_material_path(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (get_app_dir() / p)


def _target_label(cfg: MaterialTargetConfig) -> str:
    return cfg.name.strip() or Path(cfg.image_path).stem or "未命名材料"


def _resolve_category_and_tier(
    cfg: MaterialTargetConfig,
    default_category: str,
) -> Tuple[str, int]:
    hint_text = f"{cfg.name} {Path(cfg.image_path).stem}"
    cat = (cfg.category or "auto").strip().lower()
    if cat not in _CATEGORY_FILTER_META:
        inferred = infer_category_from_text(hint_text)
        # Prefer default_category when hint text is generic (no explicit '神名文字' or '设计图'/'T1..T10')
        if inferred == "material" and default_category in _CATEGORY_FILTER_META:
            cat = default_category
        else:
            cat = inferred
    if cat == "equipment":
        tier = int(cfg.tier) if 1 <= int(cfg.tier) <= 10 else infer_tier_from_text(hint_text)
    else:
        tier = 0
    return cat, max(0, min(10, tier))


def _load_enabled_targets(
    raw_targets: List[MaterialTargetConfig],
    default_category: str,
    nav: Navigator,
    label_prefix: str,
) -> List[_TargetState]:
    loaded: List[_TargetState] = []
    for cfg in raw_targets:
        if not cfg.enabled:
            continue
        if not cfg.image_path.strip():
            nav.log("WARN", f"{label_prefix}: 目标『{_target_label(cfg)}』未配置截图路径，已跳过")
            continue
        path = _resolve_material_path(cfg.image_path.strip())
        if not path.is_file():
            nav.log("WARN", f"{label_prefix}: 目标『{_target_label(cfg)}』截图不存在: {path}，已跳过")
            continue
        try:
            img = prepare_material_template(load_image(path))
        except Exception as exc:
            nav.log("WARN", f"{label_prefix}: 目标『{_target_label(cfg)}』读取失败: {exc}，已跳过")
            continue
        eff_cat, eff_tier = _resolve_category_and_tier(cfg, default_category=default_category)
        loaded.append(
            _TargetState(
                cfg=cfg,
                template=img,
                effective_category=eff_cat,
                effective_tier=eff_tier,
            )
        )
    return loaded


def _is_target_satisfied(ts: _TargetState) -> bool:
    if ts.completed:
        return True
    goal = max(1, int(ts.cfg.target_count))
    if ts.cfg.stop_mode == "sweeps":
        return ts.done_sweeps >= goal
    if ts.cfg.stop_mode == "drops":
        return ts.done_drops >= goal
    return False


def _choose_desired_sweeps(ts: _TargetState, batch_sweeps: int) -> int:
    goal = max(1, int(ts.cfg.target_count))
    if ts.cfg.stop_mode == "sweeps":
        return max(1, min(99, goal - ts.done_sweeps))
    if ts.cfg.stop_mode == "drops":
        return max(1, min(20, int(batch_sweeps)))
    return 1


def _frame_changed(prev: Optional[np.ndarray], curr: np.ndarray, roi: Tuple[int, int, int, int]) -> bool:
    if prev is None or prev.shape != curr.shape:
        return True
    x1, y1, x2, y2 = roi
    a = prev[y1:y2, x1:x2]
    b = curr[y1:y2, x1:x2]
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32)))) > 2.5


def _reset_target_step_flags(ctx: FSMContext) -> None:
    ctx.data["reg_filter_applied"] = False
    ctx.data["reg_sort_toggled"] = False
    ctx.data["reg_old_cleared"] = False
    ctx.data["reg_item_clicked"] = False
    ctx.data["reg_scrolls"] = 0
    ctx.data["reg_scrolled_to_top"] = False
    ctx.data["reg_prev_frame"] = None
    ctx.data["disp_reset_done"] = False
    ctx.data["disp_cat_done"] = False
    ctx.data["disp_tier_done"] = False
    ctx.data["disp_tier_scrolls"] = 0
    ctx.data["selection_cleared"] = False
    ctx.data["row_picked"] = False
    ctx.data["row_scrolls"] = 0
    ctx.data["row_prev_frame"] = None
    ctx.data["checked_row_count"] = 1
    ctx.data["count_adjusted"] = False
    ctx.data["count_fix_rounds"] = 0
    ctx.data["last_count_action"] = ""
    ctx.data["last_count_val"] = None
    ctx.data["hit_stage_cap"] = False
    ctx.data["pending_sweeps"] = 0


def _read_effective_sweep_count(
    screen: np.ndarray,
    stage_ap_cost: int,
    checked_row_count: int,
) -> Optional[int]:
    """Read current bottom sweep count, cross-checking with the AP cost preview pill."""
    cnt = read_quick_sweep_count(screen)
    ap_prev = read_quick_sweep_ap_preview(screen)
    per_step_ap = max(1, int(stage_ap_cost)) * max(1, int(checked_row_count))
    if ap_prev is not None and ap_prev[0] > ap_prev[1]:
        delta = ap_prev[0] - ap_prev[1]
        if delta % per_step_ap == 0:
            derived = delta // per_step_ap
            if 1 <= derived <= 99:
                # Prefer AP-derived count when raw OCR missed or disagreed (guards '2'->'21')
                if cnt is None or cnt != derived:
                    return derived
    return cnt


def run_quick_sweep_by_targets(
    nav: Navigator,
    task_id: str,
    label_prefix: str,
    difficulty: str,
    default_category: str,
    targets: List[MaterialTargetConfig],
    preset_tab: int,
    pick_stage_index: int = 1,
    match_threshold: float = 0.78,
    batch_sweeps: int = 3,
    stage_ap_cost: int = 10,
    timeout: Optional[float] = None,
    max_steps: Optional[int] = None,
) -> None:
    """Execute target-based Quick Sweep FSM for Normal or Hard stages."""
    loaded_targets = _load_enabled_targets(
        targets,
        default_category=default_category,
        nav=nav,
        label_prefix=label_prefix,
    )
    if not loaded_targets:
        nav.log("WARN", f"{label_prefix}: 没有已启用且截图有效的目标材料，跳过执行")
        return

    tab_id = int(preset_tab) if int(preset_tab) in HARD_SWEEP_TAB_XS else (3 if difficulty == "hard" else 1)
    pick_idx = max(0, min(3, int(pick_stage_index)))
    threshold = max(0.55, min(0.99, float(match_threshold)))
    batch_val = max(1, min(20, int(batch_sweeps)))
    ap_cost = max(1, int(stage_ap_cost))

    run_timeout = max(180.0, 120.0 + len(loaded_targets) * 180.0) if timeout is None else float(timeout)
    run_steps = max(180, 120 + len(loaded_targets) * 160) if max_steps is None else int(max_steps)

    def passthrough(ctx: FSMContext) -> Set[str]:
        if ctx.data.get("all_done"):
            return set()
        allowed = {"hard_sweep_modal", "register_target_modal", "display_settings_modal", "sweep_done", "close_x"}
        if ctx.data.get("awaiting_sweep_result") or ctx.data.get("awaiting_target_confirm"):
            allowed.update({"notice", "confirm", "skip"})
        return allowed

    def _current_target(ctx: FSMContext) -> Optional[_TargetState]:
        idx = int(ctx.data.get("target_idx", 0))
        while idx < len(loaded_targets) and _is_target_satisfied(loaded_targets[idx]):
            idx += 1
        ctx.data["target_idx"] = idx
        return loaded_targets[idx] if idx < len(loaded_targets) else None

    def _advance_target(ctx: FSMContext, ts: _TargetState, reason: str) -> None:
        ts.completed = True
        nav.log("OK", f"[{_target_label(ts.cfg)}] 结束: {reason}")
        ctx.data["target_idx"] = int(ctx.data.get("target_idx", 0)) + 1
        _reset_target_step_flags(ctx)
        ctx.data["awaiting_target_confirm"] = False
        ctx.data["awaiting_sweep_result"] = False

    def _mark_done_and_exit(ctx: FSMContext, screen: np.ndarray, cur_screen: str, msg: str) -> StepOutcome:
        ctx.data["all_done"] = True
        ctx.data["awaiting_sweep_result"] = False
        ctx.data["awaiting_target_confirm"] = False
        ctx.phase = "return_lobby"
        if cur_screen == "lobby":
            return step_done(msg)
        if cur_screen in ("register_target_modal", "display_settings_modal", "hard_sweep_modal"):
            close_x = find_modal_close_x(screen, threshold=0.78)
            if close_x.found:
                nav.tap(close_x.cx, close_x.cy, wait_after=0.6)
            else:
                nav.tap(1830, 140, wait_after=0.6)
            return step_continue()
        return nav.return_lobby_step(screen, cur_screen, ctx.data)

    def step(ctx: FSMContext, screen: np.ndarray, cur_screen: str) -> StepOutcome:
        if ctx.data.get("all_done") or ctx.data.get("ap_exhausted"):
            return _mark_done_and_exit(
                ctx, screen, cur_screen, str(ctx.data.get("finish_msg") or f"{label_prefix}任务完成")
            )

        # 1. Settlement modal ('快速战斗完成')
        if cur_screen == "sweep_done" or match_template(
            screen, "modal_sweep_done", roi=(760, 90, 400, 120), threshold=0.78
        ).found:
            skip_m = find_skip_button(screen, threshold=0.80)
            if skip_m.found:
                nav.tap(skip_m.cx, skip_m.cy, wait_after=0.9)
                return step_continue()
            skip_box = find_text(
                ocr_recognize(screen, roi=(600, 650, 720, 300), min_score=0.55),
                ("跳过", "SKIP"),
                exact=True,
                min_score=0.55,
            )
            if skip_box is not None:
                nav.tap(skip_box.cx, skip_box.cy, wait_after=0.9)
                return step_continue()

            conf_m = find_confirm_button(screen, threshold=0.80)
            conf_box = (
                None
                if conf_m.found
                else find_text(
                    ocr_recognize(screen, roi=(650, 700, 620, 320), min_score=0.55),
                    ("确认", "确定"),
                    exact=True,
                    min_score=0.55,
                )
            )
            if not conf_m.found and conf_box is None:
                ticks = int(ctx.data.get("sweep_done_wait_ticks", 0)) + 1
                ctx.data["sweep_done_wait_ticks"] = ticks
                if ticks <= 4:
                    nav.sleep(0.5)
                    return step_wait()
            ctx.data["sweep_done_wait_ticks"] = 0

            ts = _current_target(ctx)
            pending = max(1, int(ctx.data.get("pending_sweeps", 1)))
            hit_cap = bool(ctx.data.get("hit_stage_cap", False))
            if ts is not None and ctx.data.get("awaiting_sweep_result"):
                if ts.cfg.stop_mode == "drops":
                    got = count_material_in_sweep_done(screen, ts.template, threshold=max(0.68, threshold - 0.05))
                    ts.done_drops += got
                    ts.done_sweeps += pending
                    nav.log(
                        "OK",
                        f"[{_target_label(ts.cfg)}] 本批扫荡 {pending} 次获得 {got} 个，累计 {ts.done_drops}/{ts.cfg.target_count}",
                    )
                elif ts.cfg.stop_mode == "sweeps":
                    ts.done_sweeps += pending
                    nav.log(
                        "OK",
                        f"[{_target_label(ts.cfg)}] 本批扫荡 {pending} 次，累计 {ts.done_sweeps}/{ts.cfg.target_count} 次",
                    )
                else:
                    ts.done_sweeps += pending
                    ts.completed = True
                    nav.log("OK", f"[{_target_label(ts.cfg)}] 最大值扫荡完成（约 {pending} 次）")
                if hit_cap and not ts.completed:
                    ts.completed = True
                    nav.log("INFO", f"[{_target_label(ts.cfg)}] 已达到该关卡今日剩余次数/体力上限，切换下一目标")

            ctx.data["awaiting_sweep_result"] = False
            ctx.data["modal_wait_ticks"] = 0
            ctx.data["count_adjusted"] = False
            ctx.data["count_fix_rounds"] = 0
            ctx.data["last_count_action"] = ""
            ctx.data["last_count_val"] = None
            ctx.data["hit_stage_cap"] = False
            ctx.data["pending_sweeps"] = 0

            tx, ty = (
                (conf_m.cx, conf_m.cy)
                if conf_m.found
                else ((conf_box.cx, conf_box.cy) if conf_box is not None else find_sweep_done_confirm_xy(screen))
            )
            nav.tap(tx, ty, wait_after=1.0)

            if ts is not None and _is_target_satisfied(ts):
                _advance_target(
                    ctx,
                    ts,
                    f"达成目标 (扫荡 {ts.done_sweeps} 次 / 掉落 {ts.done_drops} 个)",
                )
            if _current_target(ctx) is None:
                ctx.data["finish_msg"] = f"{label_prefix}: 全部目标处理完成"
                ctx.data["all_done"] = True
            return step_continue()

        # 2. Notices (strict high-risk spend protection)
        if cur_screen == "notice" and (
            ctx.data.get("awaiting_sweep_result") or ctx.data.get("awaiting_target_confirm")
        ):
            boxes = ocr_recognize(screen, min_score=0.50)
            if has_any_text(boxes, _HIGH_RISK_SPEND_KEYWORDS, roi=(420, 180, 1080, 680), min_score=0.50):
                cancel_box = find_text(boxes, ("取消", "关闭"), roi=(0, 120, 1920, 960), exact=True, max_len=4)
                tx, ty = (cancel_box.cx, cancel_box.cy) if cancel_box is not None else (770, 770)
                nav.log("WARN", f"{label_prefix}: 拦截到高危消费/买体力弹窗，取消并安全退出")
                nav.tap(tx, ty, wait_after=0.7)
                ctx.data["ap_exhausted"] = True
                ctx.data["finish_msg"] = "检测到体力不足/高危消费弹窗，已安全停止"
                ctx.data["awaiting_sweep_result"] = False
                ctx.data["awaiting_target_confirm"] = False
                return step_continue()

            if ctx.data.get("awaiting_target_confirm") and has_any_text(
                boxes, _TARGET_CHANGE_NOTICE_KWS, roi=(420, 220, 1080, 520), min_score=0.45
            ):
                conf_box = find_text(boxes, ("确认", "确定"), roi=(900, 600, 500, 300), exact=True)
                tx, ty = (conf_box.cx, conf_box.cy) if conf_box is not None else (1148, 754)
                nav.log("INFO", "确认更改登记目标并重置关卡列表")
                ctx.data["awaiting_target_confirm"] = False
                nav.tap(tx, ty, wait_after=1.0)
                return step_continue()

            conf = find_confirm_button(screen, threshold=0.80)
            if conf.found:
                nav.tap(conf.cx, conf.cy, wait_after=1.0)
            else:
                nav.tap_text(
                    ("确认", "确定"),
                    fallback_xy=(1150, 885),
                    roi=(900, 650, 500, 320),
                    exact=True,
                    wait_after=1.0,
                    screen=screen,
                )
            return step_continue()

        ts = _current_target(ctx)
        if ts is None:
            return _mark_done_and_exit(ctx, screen, cur_screen, f"{label_prefix}: 全部目标处理完毕")

        # 3. Inside '显示设置' (category + optional T1..T10 equipment tier filter)
        if cur_screen == "display_settings_modal" or is_display_settings_open(screen):
            ctx.phase = "filter_target"
            cat_label, cat_fallback_xy = _CATEGORY_FILTER_META.get(
                ts.effective_category, _CATEGORY_FILTER_META["equipment"]
            )
            if not ctx.data.get("disp_reset_done"):
                nav.tap(DISP_RESET_BTN_XY[0], DISP_RESET_BTN_XY[1], wait_after=0.45)
                ctx.data["disp_reset_done"] = True
                return step_continue()

            if not ctx.data.get("disp_cat_done"):
                boxes = ocr_recognize(screen, roi=(360, 360, 1440, 120), min_score=0.45)
                cbox = find_text(boxes, (cat_label,), exact=True)
                tx, ty = (cbox.cx, cbox.cy) if cbox is not None else cat_fallback_xy
                nav.log("INFO", f"[{_target_label(ts.cfg)}] 显示设置: 筛选『{cat_label}』")
                nav.tap(tx, ty, wait_after=0.45)
                ctx.data["disp_cat_done"] = True
                ctx.data["disp_tier_done"] = not (ts.effective_category == "equipment" and 1 <= ts.effective_tier <= 10)
                return step_continue()

            if not ctx.data.get("disp_tier_done"):
                tier_token = f"T{ts.effective_tier}"
                boxes = ocr_recognize(screen, roi=(360, 460, 1440, 340), min_score=0.45)
                tbox = None
                for b in boxes:
                    if b.raw_text.strip().upper().replace(" ", "") == tier_token:
                        tbox = b
                        break
                if tbox is not None:
                    nav.log("INFO", f"[{_target_label(ts.cfg)}] 显示设置: 勾选装备阶数『{tier_token}』 ({tbox.cx}, {tbox.cy})")
                    nav.tap(tbox.cx, tbox.cy, wait_after=0.45)
                    ctx.data["disp_tier_done"] = True
                    return step_continue()

                t_scrolls = int(ctx.data.get("disp_tier_scrolls", 0))
                if t_scrolls < _MAX_DISP_TIER_SCROLLS:
                    nav.log("INFO", f"[{_target_label(ts.cfg)}] 显示设置: 向下滚动查找『{tier_token}』")
                    ctx.data["disp_tier_scrolls"] = t_scrolls + 1
                    nav.swipe(1050, 740, 1050, 380, duration_ms=420, wait_after=0.75)
                    return step_continue()

                nav.log("WARN", f"[{_target_label(ts.cfg)}] 显示设置: 未找到『{tier_token}』，回退为仅筛选『{cat_label}』")
                ctx.data["disp_tier_done"] = True

            ctx.data["disp_reset_done"] = False
            ctx.data["disp_cat_done"] = False
            ctx.data["disp_tier_done"] = False
            ctx.data["disp_tier_scrolls"] = 0
            ctx.data["reg_filter_applied"] = True
            # When exact T-tier filter is active, items already fit on 1 page without toggling sort
            if ts.effective_category == "equipment" and ts.effective_tier > 0:
                ctx.data["reg_sort_toggled"] = True
            nav.tap(DISP_CONFIRM_BTN_XY[0], DISP_CONFIRM_BTN_XY[1], wait_after=0.9)
            return step_continue()

        # 4. Inside '目标选择' (Register Target) modal
        if cur_screen == "register_target_modal" or is_register_target_open(screen):
            ctx.phase = "register_target"
            if not ctx.data.get("reg_filter_applied"):
                cat_label = _CATEGORY_FILTER_META.get(ts.effective_category, ("装备", (0, 0)))[0]
                tier_info = f" T{ts.effective_tier}" if ts.effective_tier > 0 else ""
                nav.log("INFO", f"[{_target_label(ts.cfg)}] 打开筛选设置: 『{cat_label}{tier_info}』")
                ctx.data["disp_reset_done"] = False
                ctx.data["disp_cat_done"] = False
                ctx.data["disp_tier_done"] = False
                ctx.data["disp_tier_scrolls"] = 0
                nav.tap(REG_FILTER_BTN_XY[0], REG_FILTER_BTN_XY[1], wait_after=0.8)
                return step_continue()

            if not ctx.data.get("reg_sort_toggled"):
                ctx.data["reg_sort_toggled"] = True
                if ts.effective_category == "equipment" and ts.effective_tier == 0:
                    nav.tap(REG_SORT_BTN_XY[0], REG_SORT_BTN_XY[1], wait_after=0.7)
                    return step_continue()

            # Clear any previously registered (green-checked) target(s)
            if not ctx.data.get("reg_old_cleared"):
                selected = find_selected_register_cells(screen)
                if selected:
                    cell = selected[0]
                    cx, cy = cell.x + cell.w // 2, cell.y + cell.h // 2
                    nav.log("INFO", f"[{_target_label(ts.cfg)}] 取消旧目标勾选 ({cx}, {cy})")
                    nav.tap(cx, cy, wait_after=0.5)
                    return step_continue()
                ctx.data["reg_old_cleared"] = True

            # Confirm target after tapping match
            if ctx.data.get("reg_item_clicked"):
                ts.registered = True
                ctx.data["awaiting_target_confirm"] = True
                ctx.data["selection_cleared"] = False
                ctx.data["row_picked"] = False
                ctx.data["row_scrolls"] = 0
                ctx.data["count_adjusted"] = False
                ctx.data["count_fix_rounds"] = 0
                ctx.data["last_count_action"] = ""
                ctx.data["last_count_val"] = None
                nav.log("INFO", f"[{_target_label(ts.cfg)}] 点击『确认』登记目标")
                nav.tap(REG_CONFIRM_BTN_XY[0], REG_CONFIRM_BTN_XY[1], wait_after=0.9)
                return step_continue()

            # Match target material in current 6x3 grid
            m = match_material_in_register_grid(screen, ts.template, threshold=threshold)
            if m.found:
                tx, ty = m.x + m.w // 2, m.y + m.h // 2
                nav.log(
                    "OK",
                    f"[{_target_label(ts.cfg)}] 在『目标选择』命中 (槽位 {m.slot_index}, 分数={m.score:.3f}, "
                    f"bgr={m.bgr_score:.3f}, hsv={m.hsv_score:.3f}) -> 点击 ({tx}, {ty})",
                )
                ctx.data["reg_item_clicked"] = True
                nav.tap(tx, ty, wait_after=0.6)
                return step_continue()

            scrolls = int(ctx.data.get("reg_scrolls", 0))
            prev_frame = ctx.data.get("reg_prev_frame")
            if scrolls > 0 and not _frame_changed(prev_frame, screen, (870, 325, 1810, 760)):
                if not ctx.data.get("reg_scrolled_to_top"):
                    ctx.data["reg_scrolled_to_top"] = True
                    ctx.data["reg_scrolls"] = 0
                    ctx.data["reg_prev_frame"] = None
                    nav.log("INFO", f"[{_target_label(ts.cfg)}] 未找到，切换排序方向并重新扫描")
                    nav.tap(REG_SORT_BTN_XY[0], REG_SORT_BTN_XY[1], wait_after=0.8)
                    return step_continue()
                _advance_target(ctx, ts, "在『目标选择』中未找到匹配目标")
                return step_continue()

            if scrolls >= _MAX_REG_SCROLLS:
                _advance_target(ctx, ts, f"已滚动 {_MAX_REG_SCROLLS} 屏仍未找到匹配目标")
                return step_continue()

            ctx.data["reg_prev_frame"] = screen.copy()
            ctx.data["reg_scrolls"] = scrolls + 1
            nav.swipe(1360, 710, 1360, 340, duration_ms=360, wait_after=0.8)
            return step_continue()

        # 5. Inside '一键快速战斗' modal
        if cur_screen == "hard_sweep_modal":
            if ctx.data.get("awaiting_sweep_result"):
                ticks = int(ctx.data.get("modal_wait_ticks", 0)) + 1
                ctx.data["modal_wait_ticks"] = ticks
                if ticks <= 6:
                    nav.sleep(0.5)
                    return step_wait()
                ctx.data["awaiting_sweep_result"] = False
                ctx.data["modal_wait_ticks"] = 0
                return step_unexpected(f"[{_target_label(ts.cfg)}] 点击一键快速战斗后未弹出确认/完成窗口")

            ctx.data["awaiting_target_confirm"] = False
            ctx.phase = f"preset_{tab_id}"

            if not ctx.data.get("tab_switched"):
                nav.log("INFO", f"{label_prefix}切换到预设组 {tab_id}")
                nav.tap(HARD_SWEEP_TAB_XS[tab_id], 247, wait_after=0.7)
                ctx.data["tab_switched"] = True
                return step_continue()

            if not ts.registered:
                nav.log("INFO", f"[{_target_label(ts.cfg)}] 打开『登记目标』选择目标")
                _reset_target_step_flags(ctx)
                nav.tap(QS_REGISTER_TARGET_XY[0], QS_REGISTER_TARGET_XY[1], wait_after=0.9)
                return step_continue()

            # Check AP before picking/sweeping
            cur_ap = read_current_ap(screen)
            if cur_ap is not None and cur_ap[0] < ap_cost:
                nav.log("INFO", f"{label_prefix}: 当前体力 {cur_ap[0]}/{cur_ap[1]} 不足 {ap_cost}，安全结束")
                ctx.data["ap_exhausted"] = True
                ctx.data["finish_msg"] = f"当前体力不足 ({cur_ap[0]} AP)，已安全停止"
                return step_continue()

            # Clear previous stage checkboxes
            if not ctx.data.get("selection_cleared"):
                nav.log("INFO", f"[{_target_label(ts.cfg)}] 点击『全部取消选择』")
                nav.tap(QS_CLEAR_SELECT_XY[0], QS_CLEAR_SELECT_XY[1], wait_after=0.6)
                ctx.data["selection_cleared"] = True
                ctx.data["row_picked"] = False
                ctx.data["row_scrolls"] = 0
                ctx.data["row_prev_frame"] = None
                return step_continue()

            if not ctx.data.get("row_picked"):
                avail_rows = detect_quick_sweep_available_rows(screen, difficulty=difficulty)
                if not avail_rows:
                    r_scrolls = int(ctx.data.get("row_scrolls", 0))
                    prev_r = ctx.data.get("row_prev_frame")
                    if r_scrolls < _MAX_ROW_SCROLLS and (
                        r_scrolls == 0 or _frame_changed(prev_r, screen, (80, 390, 1820, 770))
                    ):
                        ctx.data["row_prev_frame"] = screen.copy()
                        ctx.data["row_scrolls"] = r_scrolls + 1
                        nav.log("INFO", f"[{_target_label(ts.cfg)}] 当前页无可用 {difficulty} 关卡，向下滚动列表")
                        nav.swipe(900, 700, 900, 420, duration_ms=380, wait_after=0.8)
                        return step_continue()
                    _advance_target(ctx, ts, f"预设列表中无可用的 {difficulty} 三星关卡（可能今日已刷完）")
                    return step_continue()

                if pick_idx == 0:
                    chosen_rows = avail_rows
                    nav.log(
                        "INFO",
                        f"[{_target_label(ts.cfg)}] 选中全部 {len(chosen_rows)} 个可用 {difficulty} 关卡行 {[r[0] for r in chosen_rows]}",
                    )
                else:
                    ci = min(len(avail_rows) - 1, pick_idx - 1)
                    chosen_rows = [avail_rows[ci]]
                    nav.log(
                        "INFO",
                        f"[{_target_label(ts.cfg)}] 可用 {difficulty} 关卡 {len(avail_rows)} 个，选择第 {ci + 1} 个 (y={chosen_rows[0][0]})",
                    )

                for row_y, already_checked in chosen_rows:
                    if not already_checked:
                        nav.tap(HARD_SWEEP_CHECKBOX_X, row_y, wait_after=0.45)
                ctx.data["checked_row_count"] = max(1, len(chosen_rows))
                ctx.data["row_picked"] = True
                ctx.data["count_adjusted"] = False
                ctx.data["count_fix_rounds"] = 0
                ctx.data["last_count_action"] = ""
                ctx.data["last_count_val"] = None
                ctx.data["hit_stage_cap"] = False
                return step_continue()

            checked_rows = max(1, int(ctx.data.get("checked_row_count", 1)))
            per_step_ap = ap_cost * checked_rows

            # Bottom count adjustment with AP preview cross-check & cap-stall detection
            if not ctx.data.get("count_adjusted"):
                if ts.cfg.stop_mode == "max":
                    nav.tap(QS_MAX_BTN_XY[0], QS_MAX_BTN_XY[1], wait_after=0.55)
                    ctx.data["pending_sweeps"] = max(
                        1, (cur_ap[0] // per_step_ap) if cur_ap else 1
                    )
                    ctx.data["count_adjusted"] = True
                    return step_continue()

                desired = _choose_desired_sweeps(ts, batch_sweeps=batch_val)
                if cur_ap is not None:
                    desired = max(1, min(desired, cur_ap[0] // per_step_ap))

                cur_cnt = _read_effective_sweep_count(screen, ap_cost, checked_rows)
                if cur_cnt is None:
                    cur_cnt = 1

                last_action = str(ctx.data.get("last_count_action", ""))
                last_val = ctx.data.get("last_count_val")
                # Cap stall: pressed '+' but game refused to increment (e.g. Hard stage '3/3' limit)
                if last_action == "plus" and last_val is not None and cur_cnt <= int(last_val):
                    nav.log(
                        "INFO",
                        f"[{_target_label(ts.cfg)}] 点击『+』后次数保持 {cur_cnt}（已达今日上限/体力上限），按 {cur_cnt} 次执行",
                    )
                    ctx.data["pending_sweeps"] = max(1, cur_cnt)
                    ctx.data["hit_stage_cap"] = True
                    ctx.data["count_adjusted"] = True
                else:
                    diff = desired - cur_cnt
                    fix_rounds = int(ctx.data.get("count_fix_rounds", 0))
                    if diff == 0:
                        ctx.data["pending_sweeps"] = desired
                        ctx.data["count_adjusted"] = True
                    elif fix_rounds >= _MAX_COUNT_CORRECTIONS:
                        nav.log(
                            "WARN",
                            f"[{_target_label(ts.cfg)}] 次数校对达上限 (当前={cur_cnt}, 目标={desired})，按当前值执行",
                        )
                        ctx.data["pending_sweeps"] = max(1, min(cur_cnt, desired))
                        ctx.data["count_adjusted"] = True
                    elif cur_cnt > desired and (cur_cnt - desired) > 5:
                        nav.log("INFO", f"[{_target_label(ts.cfg)}] 当前次数 {cur_cnt} > 目标 {desired}，点击『最小值』重设")
                        ctx.data["last_count_action"] = "min"
                        ctx.data["last_count_val"] = cur_cnt
                        ctx.data["count_fix_rounds"] = fix_rounds + 1
                        nav.tap(QS_MIN_BTN_XY[0], QS_MIN_BTN_XY[1], wait_after=0.45)
                        return step_continue()
                    elif diff > 0:
                        nav.log("INFO", f"[{_target_label(ts.cfg)}] 调整次数: {cur_cnt} -> {desired} (+{diff})")
                        ctx.data["last_count_action"] = "plus"
                        ctx.data["last_count_val"] = cur_cnt
                        ctx.data["count_fix_rounds"] = fix_rounds + 1
                        for _ in range(min(30, diff)):
                            nav.tap(QS_PLUS_BTN_XY[0], QS_PLUS_BTN_XY[1], wait_after=0.28)
                        return step_continue()
                    else:
                        nav.log("INFO", f"[{_target_label(ts.cfg)}] 回拨次数: {cur_cnt} -> {desired} ({diff})")
                        ctx.data["last_count_action"] = "minus"
                        ctx.data["last_count_val"] = cur_cnt
                        ctx.data["count_fix_rounds"] = fix_rounds + 1
                        for _ in range(min(30, -diff)):
                            nav.tap(QS_MINUS_BTN_XY[0], QS_MINUS_BTN_XY[1], wait_after=0.28)
                        return step_continue()

            # Verify start button enabled (yellow)
            if not is_button_yellow(screen, QS_START_BTN_ROI):
                nav.log("INFO", f"[{_target_label(ts.cfg)}] 一键快速战斗按钮不可用（今日已刷完或体力不足），跳过该目标")
                _advance_target(ctx, ts, "按钮不可用（可能今日已刷完或体力不足）")
                return step_continue()

            final_cnt = _read_effective_sweep_count(screen, ap_cost, checked_rows)
            if final_cnt is not None and final_cnt >= 1:
                ctx.data["pending_sweeps"] = final_cnt

            ctx.data["awaiting_sweep_result"] = True
            ctx.data["modal_wait_ticks"] = 0
            nav.log(
                "INFO",
                f"[{_target_label(ts.cfg)}] 在预设组 {tab_id} 启动 {ctx.data.get('pending_sweeps', 1)} 次一键快速战斗",
            )
            nav.tap(QS_START_BTN_XY[0], QS_START_BTN_XY[1], wait_after=0.9)
            return step_continue()

        if ctx.data.get("awaiting_sweep_result"):
            nav.sleep(0.5)
            return step_wait()

        # 6. Standard navigation: lobby -> campaign -> mission -> quick sweep modal
        if cur_screen == "mission":
            ctx.phase = "open_quick_sweep"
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

        return step_unexpected(f"{label_prefix}未检测到预期界面 (当前={cur_screen})")

    TaskStateMachine(
        task_id=task_id,
        nav=nav,
        step_fn=step,
        passthrough_fn=passthrough,
        timeout=run_timeout,
        max_steps=run_steps,
    ).run()
