"""Task: Story clearing (清理剧情) via FSM — clears unread Mini/Group/Main stories, skips combat stages."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from ..navigator import Navigator
from ..ocr import TextBox, find_all_texts, find_text, has_any_text, ocr_recognize
from ..state_machine import (
    FSMContext,
    StepOutcome,
    TaskStateMachine,
    step_continue,
    step_done,
    step_unexpected,
    step_wait,
)
from ..vision import find_modal_close_x, get_template, match_template
from ._story_common import handle_story_skip_step

# Canonical 2x3 card layout on '小故事' / '社团故事' (1920x1080):
# (row, col, badge_roi, tap_xy, title_roi)
_CARD_GRID_SLOTS: List[
    Tuple[int, int, Tuple[int, int, int, int], Tuple[int, int], Tuple[int, int, int, int]]
] = [
    (0, 0, (138, 214, 54, 54), (520, 315), (500, 225, 450, 85)),
    (0, 1, (1004, 214, 54, 54), (1385, 315), (1365, 225, 450, 85)),
    (1, 0, (138, 447, 54, 54), (520, 548), (500, 458, 450, 85)),
    (1, 1, (1004, 447, 54, 54), (1385, 548), (1365, 458, 450, 85)),
    (2, 0, (138, 681, 54, 54), (520, 782), (500, 692, 450, 85)),
    (2, 1, (1004, 681, 54, 54), (1385, 782), (1365, 692, 450, 85)),
]

_VOL_NOISE_RE = re.compile(r"[\s▼▽▸►\|｜·•\.。!！\?？,，、:：;；\-—_()（）\[\]【】]+")
_IGNORE_VOL_TOKENS = frozenset({"新", "通关", "已完成", "空房", "即将开始运营", "完成章节", "最终篇"})


def _norm_key(text: str) -> str:
    return _VOL_NOISE_RE.sub("", text or "").upper()


def _region_changed(
    prev_crop: Optional[np.ndarray],
    cur_crop: np.ndarray,
    thr: float = 3.0,
) -> bool:
    if prev_crop is None or prev_crop.shape != cur_crop.shape or cur_crop.size == 0:
        return True
    return float(np.mean(cv2.absdiff(prev_crop, cur_crop))) >= thr


def _find_orange_dots(
    screen: np.ndarray,
    roi: Tuple[int, int, int, int],
) -> List[Tuple[int, int]]:
    """Detect small orange unread indicator dots inside a region."""
    rx, ry, rw, rh = roi
    crop = screen[ry : ry + rh, rx : rx + rw]
    if crop.size == 0:
        return []
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (12, 160, 200), (26, 255, 255))
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    dots: List[Tuple[int, int]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if 35 <= area <= 600 and 6 <= w <= 32 and 6 <= h <= 32:
            cx = rx + int(round(centroids[lbl][0]))
            cy = ry + int(round(centroids[lbl][1]))
            dots.append((cx, cy))
    dots.sort(key=lambda pt: (pt[1], pt[0]))
    return dots


def _has_right_page_arrow(screen: np.ndarray) -> bool:
    """Detect the dark-blue right pagination chevron '>' on Mini/Group story screens."""
    crop = screen[500:580, 1845:1900]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (95, 70, 80), (125, 220, 195))
    return int(cv2.countNonZero(mask)) >= 250


def _title_in_roi(boxes: List[TextBox], roi: Tuple[int, int, int, int]) -> str:
    rx, ry, rw, rh = roi
    hits = [
        b
        for b in boxes
        if rx <= b.cx <= rx + rw and ry <= b.cy <= ry + rh and b.text and b.text != "空缺"
    ]
    if not hits:
        return ""
    hits.sort(key=lambda b: (b.y, b.x))
    return _norm_key(hits[0].text)


def _find_card_grid_new_targets(
    screen: np.ndarray,
    boxes: List[TextBox],
    cat: str,
) -> List[Tuple[str, int, int]]:
    """Find unread cards on Mini/Group story 2x3 grid via template + OCR union."""
    matched_slots: Dict[Tuple[int, int], Tuple[str, int, int]] = {}
    fallback_targets: List[Tuple[str, int, int]] = []

    for row, col, badge_roi, (tx, ty), title_roi in _CARD_GRID_SLOTS:
        try:
            res = match_template(screen, "badge_story_new", roi=badge_roi, threshold=0.75)
        except FileNotFoundError:
            res = None
        if res is not None and res.found:
            title = _title_in_roi(boxes, title_roi)
            key = f"{cat}:{title}" if title else f"{cat}_r{row}c{col}"
            matched_slots[(row, col)] = (key, tx, ty)

    ocr_news = find_all_texts(boxes, ("新",), roi=(90, 190, 1730, 740), exact=True, min_score=0.45)
    for nb in sorted(ocr_news, key=lambda b: (b.y // 160, b.x)):
        snapped = False
        for row, col, (bx, by, bw, bh), (tx, ty), title_roi in _CARD_GRID_SLOTS:
            bcx = bx + bw // 2
            bcy = by + bh // 2
            if abs(nb.cx - bcx) <= 80 and abs(nb.cy - bcy) <= 80:
                if (row, col) not in matched_slots:
                    title = _title_in_roi(boxes, title_roi)
                    key = f"{cat}:{title}" if title else f"{cat}_r{row}c{col}"
                    matched_slots[(row, col)] = (key, tx, ty)
                snapped = True
                break
        if not snapped:
            tx = min(1720, nb.cx + 220)
            ty = min(850, nb.cy + 90)
            key = f"{cat}:xy_{nb.cx // 120}_{nb.cy // 120}"
            fallback_targets.append((key, tx, ty))

    ordered = [matched_slots[rc] for rc in sorted(matched_slots.keys())]
    ordered.extend(fallback_targets)
    return ordered


def _find_episode_new_points(screen: np.ndarray, boxes: List[TextBox]) -> List[Tuple[int, int]]:
    """Find top-left '新' badge centers on '选择剧情' via OCR + template multi-match."""
    pts: List[Tuple[int, int]] = []

    def _add_pt(cx: int, cy: int) -> None:
        for px, py in pts:
            if abs(px - cx) <= 30 and abs(py - cy) <= 30:
                return
        pts.append((cx, cy))

    for nb in find_all_texts(boxes, ("新",), roi=(720, 250, 560, 740), exact=True, min_score=0.45):
        _add_pt(nb.cx, nb.cy)

    rx, ry, rw, rh = (720, 250, 560, 740)
    crop = screen[ry : ry + rh, rx : rx + rw]
    try:
        tmpl = get_template("badge_story_new", grayscale=False)
    except FileNotFoundError:
        tmpl = None
    if tmpl is not None and crop.shape[0] >= tmpl.shape[0] and crop.shape[1] >= tmpl.shape[1]:
        res = cv2.matchTemplate(crop, tmpl, cv2.TM_CCOEFF_NORMED)
        th, tw = tmpl.shape[:2]
        ys, xs = np.where(res >= 0.78)
        candidates = sorted(
            ((float(res[y, x]), int(x), int(y)) for y, x in zip(ys, xs)),
            reverse=True,
        )
        for _, mx, my in candidates:
            _add_pt(rx + mx + tw // 2, ry + my + th // 2)

    pts.sort(key=lambda pt: (pt[1], pt[0]))
    return pts


def _extract_volume_header(boxes: List[TextBox]) -> str:
    hits = [
        b
        for b in boxes
        if 1430 <= b.cx <= 1910 and 355 <= b.cy <= 435 and b.text
    ]
    if not hits:
        return ""
    hits.sort(key=lambda b: b.x)
    return _norm_key("".join(b.text for b in hits))


def _volume_title_below(boxes: List[TextBox], nb: TextBox) -> str:
    cands = [
        b
        for b in boxes
        if (nb.cx - 80) <= b.cx <= (nb.cx + 460)
        and (nb.cy + 140) <= b.cy <= (nb.cy + 290)
        and b.text
        and b.text not in _IGNORE_VOL_TOKENS
        and ("篇" in b.text or "序章" in b.text or any(ch.isdigit() for ch in b.text))
        and "○" not in b.text
        and "×" not in b.text
        and "△" not in b.text
    ]
    if not cands:
        return ""
    cands.sort(key=lambda b: abs(b.cy - (nb.cy + 225)))
    return _norm_key(cands[0].text)


def _vol_keys_match(vol_key: str, vol_header: str) -> bool:
    if not vol_key or not vol_header or vol_key.startswith("vol_"):
        return False
    return vol_key == vol_header or vol_key in vol_header or vol_header in vol_key


def _reset_ep_state(ctx: FSMContext) -> None:
    ctx.data["ep_wait_ticks"] = 0
    ctx.data["ep_scrolls_down"] = 0
    ctx.data["ep_scrolls_up"] = 0
    ctx.data["prev_ep_crop"] = None


def _mark_current_skipped(
    ctx: FSMContext,
    skipped_chapters: Set[str],
    skipped_cards: Set[str],
) -> None:
    chap_key = ctx.data.get("current_chapter_key")
    if chap_key:
        skipped_chapters.add(str(chap_key))
    card_key = ctx.data.get("current_card_key")
    if card_key:
        skipped_cards.add(str(card_key))


def run_story(
    nav: Navigator,
    timeout: Optional[float] = None,
    max_steps: Optional[int] = None,
) -> None:
    cfg = nav.config.story
    max_episodes = max(0, int(cfg.max_episodes))
    if timeout is None:
        timeout = 14400.0 if max_episodes == 0 else max(600.0, 300.0 + max_episodes * 35.0)
    if max_steps is None:
        max_steps = 20000 if max_episodes == 0 else max(500, 300 + max_episodes * 30)

    category_queue: List[str] = []
    if cfg.include_mini:
        category_queue.append("mini")
    if cfg.include_group:
        category_queue.append("group")
    if cfg.include_main:
        category_queue.append("main")

    def passthrough(ctx: FSMContext) -> Set[str]:
        if ctx.data.get("story_done"):
            return {"story_info", "story_notice"}
        return {"story_info", "story_notice", "story_play", "story_skip_confirm"}

    def _on_story_skipped(ctx: FSMContext) -> None:
        ctx.data["episodes_cleared"] = int(ctx.data.get("episodes_cleared", 0)) + 1
        _reset_ep_state(ctx)

    def step(ctx: FSMContext, screen: np.ndarray, cur_screen: str) -> StepOutcome:
        if not category_queue:
            if cur_screen == "lobby":
                return step_done("剧情清理未勾选任何分类，直接跳过")
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        story_outcome = handle_story_skip_step(
            nav, ctx, screen, cur_screen, on_confirmed=_on_story_skipped
        )
        if story_outcome is not None:
            return story_outcome

        cleared = int(ctx.data.get("episodes_cleared", 0))
        if not ctx.data.get("story_done") and max_episodes > 0 and cleared >= max_episodes:
            nav.log("INFO", f"已达到本次剧情清理上限 ({max_episodes} 话)，返回大厅")
            ctx.data["story_done"] = True

        if ctx.data.get("story_done"):
            ctx.phase = "return_lobby"
            if cur_screen == "lobby":
                return step_done(f"剧情清理完成（共跳过 {cleared} 话）")
            if cur_screen == "story_notice":
                nav.tap(768, 829, wait_after=0.8)
                return step_continue()
            if cur_screen == "story_info":
                cx = find_modal_close_x(screen, threshold=0.78)
                if cx.found:
                    nav.tap(cx.cx, cx.cy, wait_after=0.6)
                else:
                    nav.tap(1372, 235, wait_after=0.6)
                return step_continue()
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        finished_cats: Set[str] = ctx.data.setdefault("finished_cats", set())
        skipped_chapters: Set[str] = ctx.data.setdefault("skipped_chapters", set())
        skipped_cards: Set[str] = ctx.data.setdefault("skipped_cards", set())
        visited_vols: Set[str] = ctx.data.setdefault("visited_vols", set())
        vol_tap_counts: Dict[str, int] = ctx.data.setdefault("vol_tap_counts", {})

        if cur_screen == "story_notice":
            ctx.phase = "confirm_story_notice"
            boxes = ocr_recognize(screen, min_score=0.45)
            conf_btn = find_text(
                boxes, ("确认", "确定"), roi=(980, 740, 340, 150), exact=True, min_score=0.45
            )
            tx, ty = (conf_btn.cx, conf_btn.cy) if conf_btn is not None else (1150, 829)
            nav.log("INFO", "确认主线剧情提示弹窗")
            nav.tap(tx, ty, wait_after=2.2)
            return step_continue()

        if cur_screen == "story_info":
            ctx.phase = "enter_story_info"
            boxes = ocr_recognize(screen, min_score=0.50)
            enter_btn = find_text(boxes, ("进入剧情",), roi=(740, 700, 440, 140))
            tx, ty = (enter_btn.cx, enter_btn.cy) if enter_btn is not None else (961, 773)
            nav.log("INFO", "进入剧情")
            ctx.data["in_story"] = True
            nav.tap(tx, ty, wait_after=2.5)
            return step_continue()

        if cur_screen == "story_episodes":
            ctx.phase = "select_episode"
            boxes = ocr_recognize(screen, min_score=0.45)
            if has_any_text(boxes, ("已通关所有剧情",), roi=(950, 180, 500, 110)):
                nav.log("INFO", "当前章节剧情已全部通关，返回上级")
                _reset_ep_state(ctx)
                nav.tap(85, 58, wait_after=1.2)
                return step_continue()

            new_pts = _find_episode_new_points(screen, boxes)
            enter_btns = find_all_texts(
                boxes, ("入场",), roi=(1320, 260, 560, 760), exact=True, min_score=0.45
            )
            enter_btns.sort(key=lambda b: b.cy)

            matched_pairs: List[Tuple[Tuple[int, int], TextBox]] = []
            if new_pts and enter_btns:
                for nx, ny in new_pts:
                    candidates = [eb for eb in enter_btns if abs(eb.cy - ny) <= 130]
                    if candidates:
                        best_eb = min(
                            candidates,
                            key=lambda eb: (0 if eb.cy >= ny - 15 else 1, abs(eb.cy - ny)),
                        )
                        matched_pairs.append(((nx, ny), best_eb))

            saw_combat = False
            for _, eb in matched_pairs:
                is_combat = any(
                    "战斗" in b.text
                    and abs(b.cx - eb.cx) <= 200
                    and -25 <= (eb.cy - b.cy) <= 130
                    for b in boxes
                )
                if is_combat:
                    saw_combat = True
                    continue
                _reset_ep_state(ctx)
                nav.tap(eb.cx, eb.cy, wait_after=1.2)
                return step_continue()

            if saw_combat:
                nav.log("WARN", "检测到剧情战斗关卡，安全跳过当前章节")
                _mark_current_skipped(ctx, skipped_chapters, skipped_cards)
                _reset_ep_state(ctx)
                nav.tap(85, 58, wait_after=1.2)
                return step_continue()

            ep_scrolls_down = int(ctx.data.get("ep_scrolls_down", 0))
            ep_scrolls_up = int(ctx.data.get("ep_scrolls_up", 0))
            if ep_scrolls_down == 0 and ep_scrolls_up == 0:
                ep_wait_ticks = int(ctx.data.get("ep_wait_ticks", 0))
                if ep_wait_ticks < 3:
                    ctx.data["ep_wait_ticks"] = ep_wait_ticks + 1
                    if ep_wait_ticks == 0:
                        nav.log("INFO", "等待剧情解锁动画完成...")
                    nav.sleep(1.0)
                    return step_wait()

            ep_crop = screen[280:940, 860:1820]
            prev_ep_crop = ctx.data.get("prev_ep_crop")
            if ep_scrolls_down < 4 and (
                ep_scrolls_down == 0 or _region_changed(prev_ep_crop, ep_crop)
            ):
                ctx.data["prev_ep_crop"] = ep_crop.copy()
                ctx.data["ep_scrolls_down"] = ep_scrolls_down + 1
                nav.swipe(1380, 820, 1380, 320, duration_ms=320, wait_after=0.9)
                return step_continue()

            if ep_scrolls_up == 0:
                ctx.data["prev_ep_crop"] = ep_crop.copy()
                ctx.data["ep_scrolls_up"] = 1
                ctx.data["ep_scrolls_down"] = 4
                nav.swipe(1380, 320, 1380, 820, duration_ms=320, wait_after=0.9)
                return step_continue()

            if ep_scrolls_up < 2 and _region_changed(prev_ep_crop, ep_crop):
                ctx.data["prev_ep_crop"] = ep_crop.copy()
                ctx.data["ep_scrolls_up"] = ep_scrolls_up + 1
                nav.swipe(1380, 320, 1380, 820, duration_ms=320, wait_after=0.9)
                return step_continue()

            nav.log("INFO", "当前章节未找到可播放的新剧情，返回上级")
            _mark_current_skipped(ctx, skipped_chapters, skipped_cards)
            _reset_ep_state(ctx)
            nav.tap(85, 58, wait_after=1.2)
            return step_continue()

        if cur_screen in ("story_mini", "story_group"):
            cat = "mini" if cur_screen == "story_mini" else "group"
            cat_label = "小故事" if cat == "mini" else "社团故事"
            ctx.phase = f"browse_{cat}"
            ctx.data["current_chapter_key"] = None
            if cat in finished_cats:
                nav.tap(85, 58, wait_after=1.2)
                return step_continue()

            boxes = ocr_recognize(screen, min_score=0.45)
            targets = _find_card_grid_new_targets(screen, boxes, cat)
            for card_key, tx, ty in targets:
                if card_key in skipped_cards:
                    continue
                ctx.data["current_card_key"] = card_key
                ctx.data["page_turns"] = 0
                ctx.data["prev_page_crop"] = None
                _reset_ep_state(ctx)
                nav.log("INFO", f"进入未读{cat_label}卡片 ({card_key}) ({tx}, {ty})")
                nav.tap(tx, ty, wait_after=1.6)
                return step_continue()

            page_turns = int(ctx.data.get("page_turns", 0))
            page_crop = screen[220:880, 120:1820]
            prev_page_crop = ctx.data.get("prev_page_crop")
            page_changed = page_turns == 0 or _region_changed(prev_page_crop, page_crop)
            if _has_right_page_arrow(screen) and page_changed and page_turns < 15:
                ctx.data["prev_page_crop"] = page_crop.copy()
                ctx.data["page_turns"] = page_turns + 1
                nav.log("INFO", f"{cat_label}当前页已无未读条目，翻至下一页 ({page_turns + 1})")
                nav.tap(1870, 540, wait_after=1.0)
                return step_continue()

            nav.log("INFO", f"{cat_label}已无未读条目")
            finished_cats.add(cat)
            ctx.data["page_turns"] = 0
            ctx.data["prev_page_crop"] = None
            nav.tap(85, 58, wait_after=1.2)
            return step_continue()

        if cur_screen == "story_main":
            ctx.phase = "browse_main"
            ctx.data["current_card_key"] = None
            if "main" in finished_cats:
                nav.tap(85, 58, wait_after=1.2)
                return step_continue()

            boxes = ocr_recognize(screen, min_score=0.45)
            vol_header = _extract_volume_header(boxes)

            # Priority 1: Orange-dot chapters on the right panel
            dots = _find_orange_dots(screen, (1220, 410, 680, 470))
            for dx, dy in dots:
                chap_cands = [
                    b for b in boxes if b.x >= 1260 and abs(b.cy - (dy + 25)) <= 45 and b.text
                ]
                if chap_cands:
                    chap_cands.sort(key=lambda b: b.x)
                    chap_text = _norm_key(chap_cands[0].text)
                    chap_key = f"{vol_header}:{chap_text}" if vol_header else chap_text
                else:
                    chap_key = f"{vol_header}:y{dy // 50}" if vol_header else f"main:y{dy // 50}"
                if chap_key not in skipped_chapters:
                    ctx.data["current_chapter_key"] = chap_key
                    _reset_ep_state(ctx)
                    tx = min(1760, dx + 160)
                    ty = min(860, dy + 25)
                    nav.log("INFO", f"进入带未读标记的主线章节 ({chap_key}) ({tx}, {ty})")
                    nav.tap(tx, ty, wait_after=1.8)
                    return step_continue()

            # Priority 2: Switch away from '最终篇' view during normal scan, or finish during final scan
            if has_any_text(boxes, ("前往主线故事",), roi=(80, 100, 320, 90)):
                ctx.data["final_checked"] = True
                if ctx.data.get("main_scan_phase") == "final":
                    nav.log("INFO", "主线故事（含最终篇）已无未读非战斗章节")
                    finished_cats.add("main")
                    nav.tap(85, 58, wait_after=1.2)
                    return step_continue()
                back_btn = find_text(boxes, ("前往主线故事",), roi=(80, 100, 320, 90))
                tx, ty = (back_btn.cx, back_btn.cy) if back_btn is not None else (223, 151)
                nav.log("INFO", "从最终篇切换回主线故事篇目列表")
                nav.tap(tx, ty, wait_after=1.8)
                return step_continue()

            # Priority 3: Visible Volume cards carrying a '新' badge
            new_vols = find_all_texts(
                boxes, ("新",), roi=(80, 200, 1220, 440), exact=True, min_score=0.45
            )
            for nb in sorted(new_vols, key=lambda b: (b.cx, b.cy)):
                if (nb.cy > 450 and nb.cx > 1160) or (nb.cy <= 450 and nb.cx > 1260):
                    continue
                title = _volume_title_below(boxes, nb)
                vol_key = title or f"vol_{nb.cx // 120}_{nb.cy // 200}"
                if _vol_keys_match(vol_key, vol_header):
                    visited_vols.add(vol_key)
                    continue
                if vol_key in visited_vols:
                    continue
                if "序章" in vol_key:
                    if any("序章" in k for k in skipped_chapters):
                        visited_vols.add(vol_key)
                        continue
                    taps = int(vol_tap_counts.get(vol_key, 0))
                    if taps >= 2:
                        visited_vols.add(vol_key)
                        continue
                    vol_tap_counts[vol_key] = taps + 1
                    ctx.data["current_chapter_key"] = "序章"
                    _reset_ep_state(ctx)
                    tx = min(1180, nb.cx + 180)
                    ty = min(760, nb.cy + 130)
                    nav.log("INFO", f"进入带『新』标记的主线序章 ({tx}, {ty})")
                    nav.tap(tx, ty, wait_after=2.0)
                    return step_continue()
                taps = int(vol_tap_counts.get(vol_key, 0))
                if taps >= 2:
                    visited_vols.add(vol_key)
                    continue
                vol_tap_counts[vol_key] = taps + 1
                tx = min(1180, nb.cx + 180)
                ty = min(760, nb.cy + 130)
                nav.log("INFO", f"选择带『新』标记的主线篇目 ({vol_key}) ({tx}, {ty})")
                nav.tap(tx, ty, wait_after=1.2)
                return step_continue()

            # Priority 4: Two-way horizontal Volume scrolling + Final check
            main_crop = screen[220:860, 100:1220]
            prev_main_crop = ctx.data.get("prev_main_crop")
            scan_phase = str(ctx.data.get("main_scan_phase", "left"))
            scroll_count = int(ctx.data.get("main_scroll_count", 0))

            if scan_phase == "left":
                if scroll_count < 4 and (
                    scroll_count == 0 or _region_changed(prev_main_crop, main_crop, thr=3.5)
                ):
                    ctx.data["prev_main_crop"] = main_crop.copy()
                    ctx.data["main_scroll_count"] = scroll_count + 1
                    nav.log("INFO", f"主线篇目向右滑动浏览 ({scroll_count + 1})")
                    nav.swipe(300, 500, 1100, 500, duration_ms=380, wait_after=1.0)
                    return step_continue()
                ctx.data["main_scan_phase"] = "right"
                ctx.data["main_scroll_count"] = 0
                ctx.data["prev_main_crop"] = None
                scan_phase = "right"
                scroll_count = 0

            if scan_phase == "right":
                if scroll_count < 5 and (
                    scroll_count == 0 or _region_changed(prev_main_crop, main_crop, thr=3.5)
                ):
                    ctx.data["prev_main_crop"] = main_crop.copy()
                    ctx.data["main_scroll_count"] = scroll_count + 1
                    nav.log("INFO", f"主线篇目向左滑动浏览 ({scroll_count + 1})")
                    nav.swipe(1100, 500, 300, 500, duration_ms=380, wait_after=1.0)
                    return step_continue()
                ctx.data["main_scan_phase"] = "final"
                ctx.data["main_scroll_count"] = 0
                ctx.data["prev_main_crop"] = None

            if not ctx.data.get("final_checked"):
                final_btn = find_text(boxes, ("最终篇",), roi=(1160, 890, 220, 100))
                if final_btn is not None:
                    ctx.data["final_checked"] = True
                    nav.log("INFO", "切换至最终篇检查未读章节")
                    nav.tap(final_btn.cx, final_btn.cy, wait_after=1.8)
                    return step_continue()

            nav.log("INFO", "主线故事当前可见范围已无未读非战斗章节")
            finished_cats.add("main")
            nav.tap(85, 58, wait_after=1.2)
            return step_continue()

        if cur_screen == "story_hub":
            ctx.phase = "story_hub"
            ctx.data["page_turns"] = 0
            ctx.data["prev_page_crop"] = None
            ctx.data["current_card_key"] = None
            ctx.data["current_chapter_key"] = None
            ctx.data["main_scan_phase"] = "left"
            ctx.data["main_scroll_count"] = 0
            ctx.data["prev_main_crop"] = None
            ctx.data["final_checked"] = False
            _reset_ep_state(ctx)
            next_cat = next((c for c in category_queue if c not in finished_cats), None)
            if next_cat is None:
                ctx.data["story_done"] = True
                return step_continue()
            if next_cat == "mini":
                nav.log("INFO", "故事大厅 -> 进入小故事")
                nav.tap(1080, 400, wait_after=1.4)
            elif next_cat == "group":
                nav.log("INFO", "故事大厅 -> 进入社团故事")
                nav.tap(1500, 400, wait_after=1.4)
            else:
                nav.log("INFO", "故事大厅 -> 进入主线故事")
                nav.tap(540, 520, wait_after=1.4)
            return step_continue()

        if cur_screen == "campaign":
            ctx.phase = "enter_story_hub"
            nav.log("INFO", "业务区 -> 进入故事")
            sb = find_text(screen, ("故事",), roi=(1420, 190, 320, 160), exact=True)
            if sb is not None:
                nav.tap(sb.cx + 40, sb.cy + 80, wait_after=1.5)
            else:
                nav.tap(1560, 320, wait_after=1.5)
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

        if ctx.phase in ("", "init") and not ctx.data.get("woke_idle"):
            ctx.data["woke_idle"] = True
            nav.log("INFO", "当前画面可能为大厅待机动画，轻触屏幕唤醒 HUD")
            nav.tap(960, 540, wait_after=1.2)
            return step_continue()

        return step_unexpected(f"剧情清理未检测到预期界面 (当前={cur_screen}, 阶段={ctx.phase})")

    TaskStateMachine(
        task_id="story",
        nav=nav,
        step_fn=step,
        passthrough_fn=passthrough,
        timeout=timeout,
        max_steps=max_steps,
    ).run()
