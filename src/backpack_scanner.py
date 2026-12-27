"""Safe, read-only Backpack ('装备' & '道具 -> 神名文字') scanner to build MaterialLibrary.

Calibrated on 1920x1080 CN Official (com.RoamingStar.BlueArchive):
- Lobby 3x3 menu icon: (1838, 57) -> '装备' (839, 573) / '道具' (1182, 571)
- Right-side 5x4 grid (identical in both '装备' and '道具'):
  x_start=1033, step_x=163, slot_w=162
  y_start=236, step_y=152, slot_h=148
- Top-right controls: filter '基本' (1626, 166), sort direction toggle (1804, 169)
- Left-panel item name ROIs:
  '装备': (60, 825, 650, 120)   (e.g. '休闲运动鞋设计图', '初级强化珠')
  '道具': (60, 700, 650, 125)   (e.g. '爱露的神名文字')
- '道具 -> 显示设置': '神名文字' (540, 427), '确认' (1147, 891)
- Top-right Home icon: (1856, 36)

SAFETY GUARANTEE: NEVER taps '使用', '打开', '消耗', or '购买' buttons.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .adb_client import AdbClient
from .material_library import MaterialLibrary
from .material_matcher import is_blueprint_card, read_card_tier_badge
from .ocr import find_text, ocr_recognize
from .vision import detect_current_screen, is_display_settings_open

# Calibrated 1080p Backpack coordinates
LOBBY_MENU_ICON_XY = (1838, 57)
MENU_EQUIP_XY = (839, 573)
MENU_ITEMS_XY = (1182, 571)
BAG_HOME_XY = (1856, 36)
BAG_FILTER_BTN_XY = (1626, 166)
BAG_SORT_TOGGLE_XY = (1804, 169)
ITEMS_FILTER_ELEPH_XY = (540, 427)
ITEMS_FILTER_CONFIRM_XY = (1147, 891)

BAG_GRID_START_X = 1033
BAG_GRID_START_Y = 236
BAG_GRID_STEP_X = 163
BAG_GRID_STEP_Y = 152
BAG_GRID_SLOT_W = 162
BAG_GRID_SLOT_H = 148
BAG_GRID_COLS = 5
BAG_GRID_ROWS = 4

EQUIP_NAME_ROI = (60, 825, 650, 120)
ITEMS_NAME_ROI = (60, 700, 650, 125)

LogFn = Callable[[str, str], None]


def extract_backpack_grid_cells(screen: np.ndarray) -> List[Tuple[int, int, int, int, np.ndarray]]:
    """Extract all visible non-empty 5x4 card cells from '装备' or '道具'."""
    if screen is None or screen.size == 0:
        return []
    sh, sw = screen.shape[:2]
    cells: List[Tuple[int, int, int, int, np.ndarray]] = []
    for r in range(BAG_GRID_ROWS):
        y = BAG_GRID_START_Y + r * BAG_GRID_STEP_Y
        if y + BAG_GRID_SLOT_H > sh:
            break
        for c in range(BAG_GRID_COLS):
            x = BAG_GRID_START_X + c * BAG_GRID_STEP_X
            if x + BAG_GRID_SLOT_W > sw:
                break
            crop = screen[y : y + BAG_GRID_SLOT_H, x : x + BAG_GRID_SLOT_W]
            inner = crop[18:-18, 18:-18]
            if inner.size == 0 or float(np.std(inner)) < 16.0:
                continue
            # Reject uniform grid background gray (208, 206, 202)
            diff_bg = float(np.mean(np.max(np.abs(inner.astype(np.float32) - np.array([208, 206, 202])), axis=2)))
            if diff_bg < 14.0:
                continue
            cells.append((x, y, BAG_GRID_SLOT_W, BAG_GRID_SLOT_H, crop.copy()))
    return cells


def _grid_changed(prev: Optional[np.ndarray], curr: np.ndarray) -> bool:
    if prev is None or prev.shape != curr.shape:
        return True
    a = prev[236:838, 1030:1855]
    b = curr[236:838, 1030:1855]
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32)))) > 2.5


def _read_selected_item_name(screen: np.ndarray, mode: str) -> str:
    roi = EQUIP_NAME_ROI if mode == "equipment" else ITEMS_NAME_ROI
    boxes = ocr_recognize(screen, roi=roi, min_score=0.45)
    if not boxes:
        return ""
    candidates = [
        b
        for b in boxes
        if "持有数量" not in b.raw_text
        and not b.raw_text.strip().lower().startswith("x")
        and b.x < 700
        and len(b.raw_text.strip()) >= 1
    ]
    if not candidates:
        return ""
    best = max(candidates, key=lambda b: b.h * b.w)
    # Merge adjacent split boxes sitting on the same title baseline
    same_line = sorted(
        (b for b in candidates if abs(b.cy - best.cy) <= 45),
        key=lambda b: b.x,
    )
    name = "".join(b.raw_text.strip() for b in same_line).strip()
    if mode == "eleph" and (not name or name.startswith("的神名文字")):
        # Fallback: parse 'XXX的神名文字，蕴含着...' from description line right below
        desc_boxes = ocr_recognize(screen, roi=(60, 835, 680, 90), min_score=0.45)
        for db in desc_boxes:
            if "的神名文字" in db.raw_text:
                prefix = db.raw_text.split("的神名文字", 1)[0].strip()
                if prefix:
                    return f"{prefix}的神名文字"
        return ""
    return name


def _wait_sleep(sec: float, stop_event: Optional[threading.Event]) -> bool:
    if stop_event is None:
        time.sleep(sec)
        return True
    return not stop_event.wait(sec)


def _open_bag_from_lobby(
    adb: AdbClient,
    menu_label: str,
    fallback_xy: Tuple[int, int],
    stop_event: Optional[threading.Event],
    log: LogFn,
) -> bool:
    """Navigate cleanly from any game screen -> lobby -> 3x3 menu -> '装备' or '道具'."""
    for _ in range(10):
        if stop_event is not None and stop_event.is_set():
            return False
        scr = adb.screencap()
        cur = detect_current_screen(scr)
        if cur == "loading":
            _wait_sleep(1.2, stop_event)
            continue
        if cur == "lobby":
            break
        adb.tap(BAG_HOME_XY[0], BAG_HOME_XY[1], jitter=0)
        _wait_sleep(1.5, stop_event)

    for attempt in range(4):
        if stop_event is not None and stop_event.is_set():
            return False
        adb.tap(LOBBY_MENU_ICON_XY[0], LOBBY_MENU_ICON_XY[1], jitter=0)
        if not _wait_sleep(1.0, stop_event):
            return False
        scr = adb.screencap()
        boxes = ocr_recognize(scr, roi=(650, 260, 720, 520), min_score=0.45)
        btn = find_text(boxes, (menu_label,), exact=True)
        if btn is not None:
            adb.tap(btn.cx, btn.cy, jitter=0)
            _wait_sleep(1.4, stop_event)
            log("INFO", f"已进入『{menu_label}』界面")
            return True
        if attempt == 3:
            adb.tap(fallback_xy[0], fallback_xy[1], jitter=0)
            _wait_sleep(1.4, stop_event)
            return True
    return False


def _ensure_blueprints_at_top(
    adb: AdbClient,
    stop_event: Optional[threading.Event],
    log: LogFn,
) -> np.ndarray:
    """In '装备', ensure descending sort so blueprints appear right at top (after 4 orbs)."""
    scr = adb.screencap()
    cells = extract_backpack_grid_cells(scr)
    bp_count = sum(1 for _x, _y, _w, _h, c in cells[:10] if is_blueprint_card(c))
    if bp_count >= 2:
        return scr
    log("INFO", "装备背包: 切换排序方向以将『设计图』置顶")
    adb.tap(BAG_SORT_TOGGLE_XY[0], BAG_SORT_TOGGLE_XY[1], jitter=0)
    _wait_sleep(0.9, stop_event)
    return adb.screencap()


def _filter_items_to_eleph(
    adb: AdbClient,
    stop_event: Optional[threading.Event],
    log: LogFn,
) -> np.ndarray:
    """In '道具', open '显示设置' and filter to '神名文字' only."""
    log("INFO", "道具背包: 打开筛选并选择『神名文字』")
    adb.tap(BAG_FILTER_BTN_XY[0], BAG_FILTER_BTN_XY[1], jitter=0)
    _wait_sleep(0.9, stop_event)
    scr = adb.screencap()
    if is_display_settings_open(scr):
        # Reset first so no stale category filter remains
        adb.tap(1662, 243, jitter=0)
        _wait_sleep(0.45, stop_event)
        boxes = ocr_recognize(scr, roi=(360, 360, 1440, 120), min_score=0.45)
        el_box = find_text(boxes, ("神名文字",), exact=True)
        tx, ty = (el_box.cx, el_box.cy) if el_box is not None else ITEMS_FILTER_ELEPH_XY
        adb.tap(tx, ty, jitter=0)
        _wait_sleep(0.45, stop_event)
        adb.tap(ITEMS_FILTER_CONFIRM_XY[0], ITEMS_FILTER_CONFIRM_XY[1], jitter=0)
        _wait_sleep(1.0, stop_event)
    return adb.screencap()


def scan_backpack_to_library(
    adb: AdbClient,
    library: Optional[MaterialLibrary] = None,
    categories: Sequence[str] = ("equipment", "eleph"),
    max_pages_per_tab: int = 6,
    stop_event: Optional[threading.Event] = None,
    log: Optional[LogFn] = None,
    return_lobby: bool = True,
) -> Dict[str, int]:
    """Scan Backpack ('装备' blueprints and/or '道具 -> 神名文字') into MaterialLibrary.

    Returns summary dict: {'added': N, 'skipped_dup': M, 'skipped_non_target': K, 'equipment': E, 'eleph': L}.
    """
    lib = library if library is not None else MaterialLibrary()
    emit: LogFn = log or (lambda _lvl, _msg: None)
    stats = {"added": 0, "skipped_dup": 0, "skipped_non_target": 0, "equipment": 0, "eleph": 0}
    max_pages = max(1, min(30, int(max_pages_per_tab)))

    try:
        for cat in categories:
            if stop_event is not None and stop_event.is_set():
                emit("WARN", "背包扫描已中止")
                break
            if cat not in ("equipment", "eleph"):
                continue

            menu_label = "装备" if cat == "equipment" else "道具"
            fallback_xy = MENU_EQUIP_XY if cat == "equipment" else MENU_ITEMS_XY
            if not _open_bag_from_lobby(adb, menu_label, fallback_xy, stop_event, emit):
                emit("WARN", f"未能进入『{menu_label}』界面，跳过")
                continue

            if cat == "equipment":
                screen = _ensure_blueprints_at_top(adb, stop_event, emit)
            else:
                screen = _filter_items_to_eleph(adb, stop_event, emit)

            prev_page: Optional[np.ndarray] = None
            non_bp_streak = 0

            for page in range(max_pages):
                if stop_event is not None and stop_event.is_set():
                    break
                if page > 0 and not _grid_changed(prev_page, screen):
                    emit("INFO", f"[{menu_label}] 已滚动至列表底部，结束该分类扫描")
                    break

                cells = extract_backpack_grid_cells(screen)
                emit("INFO", f"[{menu_label}] 第 {page + 1}/{max_pages} 页: 检测到 {len(cells)} 个图标")
                for idx, (cx, cy, cw, ch, crop) in enumerate(cells):
                    if stop_event is not None and stop_event.is_set():
                        break

                    # For equipment tab, quickly skip non-blueprint cards (finished gear/orbs)
                    if cat == "equipment" and not is_blueprint_card(crop):
                        stats["skipped_non_target"] += 1
                        continue

                    # Fast visual dedup against already-cataloged items in the same category
                    if lib.find_best_match(crop, category=cat, threshold=0.96) is not None:
                        stats["skipped_dup"] += 1
                        continue

                    # Safe read-only tap on grid cell center (NEVER tap '使用'!)
                    adb.tap(cx + cw // 2, cy + ch // 2, jitter=0)
                    if not _wait_sleep(0.32, stop_event):
                        break
                    detail_scr = adb.screencap()
                    raw_name = _read_selected_item_name(detail_scr, mode=cat)
                    if not raw_name:
                        stats["skipped_non_target"] += 1
                        continue

                    if cat == "equipment":
                        # Reject enhancement orbs (blue orb has high blue_frac!) & finished gear
                        if "强化珠" in raw_name or "设计图" not in raw_name:
                            stats["skipped_non_target"] += 1
                            if page > 0 and "设计图" not in raw_name and "强化珠" not in raw_name:
                                non_bp_streak += 1
                            continue
                        non_bp_streak = 0
                        tier = read_card_tier_badge(crop)
                        disp_name = f"T{tier}_{raw_name}" if tier > 0 else raw_name
                    else:
                        if "神名文字" not in raw_name:
                            stats["skipped_non_target"] += 1
                            continue
                        tier = 0
                        disp_name = raw_name

                    # Guard against saving exact duplicate name+tier already seen
                    lib.save_item_with_image(
                        name=disp_name,
                        raw_name=raw_name,
                        category=cat,
                        tier=tier,
                        crop_bgr=crop,
                        source="backpack",
                        save_now=False,
                    )
                    stats["added"] += 1
                    stats[cat] += 1
                    emit("OK", f"  已收录 [{cat}] {disp_name} (T{tier if tier else '-'})")

                lib.save()

                # In equipment descending sort, blueprints sit in a contiguous block at the top;
                # stop once we pass well into finished gear.
                if cat == "equipment" and non_bp_streak >= 8:
                    emit("INFO", "[装备] 已离开设计图区域，提前结束装备扫描")
                    break

                if page + 1 >= max_pages:
                    break
                prev_page = screen.copy()
                adb.swipe(1450, 740, 1450, 275, duration_ms=420)
                if not _wait_sleep(0.85, stop_event):
                    break
                screen = adb.screencap()
    finally:
        lib.save()
        if return_lobby:
            adb.tap(BAG_HOME_XY[0], BAG_HOME_XY[1], jitter=0)
            _wait_sleep(1.3, stop_event)

    emit(
        "OK",
        f"背包扫描完成: 新增/更新 {stats['added']} 项 "
        f"(装备设计图 {stats['equipment']} / 神名文字 {stats['eleph']}, 跳过重复 {stats['skipped_dup']})",
    )
    return stats
