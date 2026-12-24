"""Task: Story clearing (清理剧情) via FSM — clears unread Mini/Group/Main stories, skips combat stages."""

from __future__ import annotations

from typing import List, Set, Tuple

import cv2
import numpy as np

from ..navigator import Navigator
from ..ocr import find_all_texts, find_text, has_any_text, ocr_recognize
from ..state_machine import (
    FSMContext,
    StepOutcome,
    TaskStateMachine,
    step_continue,
    step_done,
    step_unexpected,
)
from ..vision import find_modal_close_x
from ._story_common import handle_story_skip_step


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


def run_story(nav: Navigator, timeout: float = 600.0, max_steps: int = 500) -> None:
    cfg = nav.config.story
    max_episodes = max(0, int(cfg.max_episodes))
    category_queue: List[str] = []
    if cfg.include_mini:
        category_queue.append("mini")
    if cfg.include_group:
        category_queue.append("group")
    if cfg.include_main:
        category_queue.append("main")

    def passthrough(ctx: FSMContext) -> Set[str]:
        if ctx.data.get("story_done"):
            return set()
        return {"story_info", "story_play", "story_skip_confirm"}

    def _on_story_skipped(ctx: FSMContext) -> None:
        ctx.data["episodes_cleared"] = int(ctx.data.get("episodes_cleared", 0)) + 1
        ctx.data["ep_scrolls"] = 0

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
            if cur_screen == "story_info":
                cx = find_modal_close_x(screen, threshold=0.78)
                if cx.found:
                    nav.tap(cx.cx, cx.cy, wait_after=0.6)
                else:
                    nav.tap(1372, 235, wait_after=0.6)
                return step_continue()
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        finished_cats: Set[str] = ctx.data.setdefault("finished_cats", set())
        skipped_main: Set[Tuple[int, int]] = ctx.data.setdefault("skipped_main", set())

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
                ctx.data["ep_scrolls"] = 0
                nav.tap(85, 58, wait_after=1.2)
                return step_continue()

            new_badges = find_all_texts(boxes, ("新",), roi=(960, 260, 300, 700), exact=True, min_score=0.45)
            enter_btns = find_all_texts(boxes, ("入场",), roi=(1350, 280, 520, 700), exact=True, min_score=0.45)
            enter_btns.sort(key=lambda b: b.cy)

            target_enter = None
            if new_badges and enter_btns:
                for nb in sorted(new_badges, key=lambda b: b.cy):
                    candidates = [eb for eb in enter_btns if abs(eb.cy - nb.cy) <= 110]
                    if candidates:
                        target_enter = min(candidates, key=lambda eb: abs(eb.cy - nb.cy))
                        break

            if target_enter is not None:
                # Combat stage safety guard: skip chapters requiring manual combat
                is_combat = any(
                    "战斗" in b.text
                    and abs(b.cx - target_enter.cx) <= 180
                    and -20 <= (target_enter.cy - b.cy) <= 120
                    for b in boxes
                )
                if is_combat:
                    nav.log("WARN", "检测到剧情战斗关卡，安全跳过当前章节")
                    last_main_pt = ctx.data.get("last_main_pt")
                    if last_main_pt is not None:
                        skipped_main.add(last_main_pt)
                    ctx.data["ep_scrolls"] = 0
                    nav.tap(85, 58, wait_after=1.2)
                    return step_continue()

                ctx.data["ep_scrolls"] = 0
                nav.tap(target_enter.cx, target_enter.cy, wait_after=1.2)
                return step_continue()

            ep_scrolls = int(ctx.data.get("ep_scrolls", 0))
            if ep_scrolls < 1:
                ctx.data["ep_scrolls"] = ep_scrolls + 1
                nav.swipe(1380, 820, 1380, 320, duration_ms=320, wait_after=0.8)
                return step_continue()

            nav.log("INFO", "当前章节未找到可播放的新剧情，返回上级")
            ctx.data["ep_scrolls"] = 0
            nav.tap(85, 58, wait_after=1.2)
            return step_continue()

        if cur_screen in ("story_mini", "story_group"):
            cat = "mini" if cur_screen == "story_mini" else "group"
            ctx.phase = f"browse_{cat}"
            if cat in finished_cats:
                nav.tap(85, 58, wait_after=1.2)
                return step_continue()
            boxes = ocr_recognize(screen, min_score=0.45)
            new_badges = find_all_texts(boxes, ("新",), roi=(90, 190, 1730, 740), exact=True, min_score=0.45)
            if new_badges:
                new_badges.sort(key=lambda b: (b.y // 160, b.x))
                nb = new_badges[0]
                ctx.data["last_main_pt"] = None
                ctx.data["ep_scrolls"] = 0
                tx = min(1720, nb.cx + 220)
                ty = min(850, nb.cy + 90)
                nav.log("INFO", f"进入未读{'小故事' if cat == 'mini' else '社团故事'}卡片 ({tx}, {ty})")
                nav.tap(tx, ty, wait_after=1.4)
                return step_continue()

            page_turns = int(ctx.data.get("page_turns", 0))
            if page_turns < 6:
                ctx.data["page_turns"] = page_turns + 1
                nav.tap(1870, 540, wait_after=1.0)
                return step_continue()

            nav.log("INFO", f"{'小故事' if cat == 'mini' else '社团故事'}已无未读条目")
            finished_cats.add(cat)
            ctx.data["page_turns"] = 0
            nav.tap(85, 58, wait_after=1.2)
            return step_continue()

        if cur_screen == "story_main":
            ctx.phase = "browse_main"
            if "main" in finished_cats:
                nav.tap(85, 58, wait_after=1.2)
                return step_continue()
            dots = _find_orange_dots(screen, (1280, 420, 580, 340))
            for dx, dy in dots:
                key = (dx // 40, dy // 40)
                if key not in skipped_main:
                    ctx.data["last_main_pt"] = key
                    ctx.data["ep_scrolls"] = 0
                    tx = min(1760, dx + 140)
                    ty = min(740, dy + 25)
                    nav.log("INFO", f"进入带未读标记的主线章节 ({tx}, {ty})")
                    nav.tap(tx, ty, wait_after=1.5)
                    return step_continue()

            boxes = ocr_recognize(screen, min_score=0.45)
            new_vols = find_all_texts(boxes, ("新",), roi=(120, 220, 1000, 620), exact=True, min_score=0.45)
            for nb in sorted(new_vols, key=lambda b: (b.y, b.x)):
                key = (nb.cx // 40, nb.cy // 40)
                if key not in skipped_main:
                    ctx.data["last_main_pt"] = key
                    ctx.data["ep_scrolls"] = 0
                    tx = min(1150, nb.cx + 150)
                    ty = min(860, nb.cy + 120)
                    nav.log("INFO", f"进入带『新』标记的主线篇目 ({tx}, {ty})")
                    nav.tap(tx, ty, wait_after=1.5)
                    return step_continue()

            nav.log("INFO", "主线故事当前可见范围已无未读非战斗章节")
            finished_cats.add("main")
            nav.tap(85, 58, wait_after=1.2)
            return step_continue()

        if cur_screen == "story_hub":
            ctx.phase = "story_hub"
            ctx.data["page_turns"] = 0
            ctx.data["ep_scrolls"] = 0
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

        return step_unexpected(f"剧情清理未检测到预期界面 (当前={cur_screen}, 阶段={ctx.phase})")

    TaskStateMachine(
        task_id="story",
        nav=nav,
        step_fn=step,
        passthrough_fn=passthrough,
        timeout=timeout,
        max_steps=max_steps,
    ).run()
