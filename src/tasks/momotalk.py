"""Task: MomoTalk clearing (清理桃信) via FSM — replies to unread chats and skips bond stories."""

from __future__ import annotations

import re
from typing import List, Optional, Set, Tuple

import cv2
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
from ._story_common import handle_story_skip_step

_UNREAD_COUNT_RE = re.compile(r"未读信息\s*[\(（]\s*(\d+)\s*[\)）]")
_MOMO_ROW_BADGE_YS = [345, 460, 575, 690, 805]
_CHAT_DIFF_THRESHOLD = 2.0
_LEFT_SCROLL_DIFF_THRESHOLD = 2.0
_IDLE_WAIT_LIMIT = 2


def _has_unread_badge(screen: np.ndarray, top_y: int) -> bool:
    """Return True if the red/orange unread message badge exists on a left-list row."""
    crop = screen[top_y : top_y + 62, 940:1002]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, (0, 120, 150), (14, 255, 255))
    mask2 = cv2.inRange(hsv, (168, 120, 150), (179, 255, 255))
    px = int(cv2.countNonZero(mask1)) + int(cv2.countNonZero(mask2))
    return (float(px) / float(crop.shape[0] * crop.shape[1])) >= 0.08


def _find_unread_badge_ys(screen: np.ndarray) -> List[int]:
    """Find sorted center Y coordinates of all visible red unread badges on the left list."""
    crop = screen[315:915, 935:1008]
    if crop.size == 0:
        return []
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 120, 150), (14, 255, 255)) | cv2.inRange(
        hsv, (168, 120, 150), (179, 255, 255)
    )
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ys: List[int] = []
    for c in cnts:
        _x, y, w, h = cv2.boundingRect(c)
        if w >= 24 and h >= 24 and cv2.contourArea(c) >= 400:
            cy = 315 + y + h // 2
            if 335 <= cy <= 895:
                ys.append(cy)
    ys.sort()
    return ys


def _is_row_selected(screen: np.ndarray, cy: int) -> bool:
    """Detect the blue-gray highlight of the currently selected row in the left list."""
    y1 = max(315, cy - 45)
    y2 = max(y1 + 1, cy - 25)
    patch = screen[y1:y2, 840:935]
    if patch.size == 0:
        return False
    mean_b, mean_g, mean_r = (float(v) for v in patch.mean(axis=(0, 1)))
    mean_lum = (mean_b + mean_g + mean_r) / 3.0
    return 195.0 <= mean_lum <= 236.0 and (mean_b - mean_r) >= 9.0


_REPLY_NOISE_RE = re.compile(r"[\s|丨lI｜!！\[\]（）()]+")


def _find_reply_box(boxes):
    """Return the bottom-most '回复' header box (tolerating leading/trailing OCR noise)."""
    candidates = []
    for b in boxes:
        if not (1080 <= b.cx <= 1700 and 210 <= b.cy <= 930):
            continue
        cleaned = _REPLY_NOISE_RE.sub("", b.raw_text)
        if cleaned == "回复":
            candidates.append(b)
    if not candidates:
        return None
    candidates.sort(key=lambda b: b.cy)
    return candidates[-1]


def _find_pink_story_btn(boxes):
    """Return the bottom-most pink '进入...的好感故事' button box in the chat pane."""
    candidates = [
        b
        for b in boxes
        if 1080 <= b.cx <= 1700
        and 240 <= b.cy <= 940
        and ("的好感故事" in b.raw_text or "进入好感故事" in b.raw_text)
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda b: b.cy)
    return candidates[-1]


def _reset_chat_tracking(ctx: FSMContext, *, reset_reply_scroll: bool = True) -> None:
    ctx.data["idle_ticks"] = 0
    ctx.data["last_chat_crop"] = None
    if reset_reply_scroll:
        ctx.data["reply_scrolled"] = False


def _compute_momotalk_budget(max_chats: int, skip_story: bool) -> Tuple[float, int]:
    """Scale timeout and step budget with max_chats so large runs do not abort early."""
    if max_chats <= 0:
        return 14400.0, 20000
    per_sec = 45.0 if skip_story else 20.0
    per_step = 30 if skip_story else 15
    return max(600.0, 300.0 + max_chats * per_sec), max(500, 300 + max_chats * per_step)


def run_momotalk(
    nav: Navigator,
    timeout: Optional[float] = None,
    max_steps: Optional[int] = None,
) -> None:
    cfg = nav.config.momotalk
    max_chats = max(0, int(cfg.max_chats))
    default_timeout, default_max_steps = _compute_momotalk_budget(max_chats, bool(cfg.skip_story))
    if timeout is None:
        timeout = default_timeout
    if max_steps is None:
        max_steps = default_max_steps

    def passthrough(ctx: FSMContext) -> Set[str]:
        if ctx.data.get("momo_done"):
            return {"momotalk"}
        return {"momotalk", "story_play", "story_skip_confirm"}

    def _on_story_skipped(ctx: FSMContext) -> None:
        ctx.data["stories_skipped"] = int(ctx.data.get("stories_skipped", 0)) + 1
        ctx.data["cleared_count"] = int(ctx.data.get("cleared_count", 0)) + 1
        ctx.data["story_counted_for_current"] = True
        _reset_chat_tracking(ctx)

    def _advance_or_scroll_left(
        ctx: FSMContext,
        screen: np.ndarray,
        badge_ys: List[int],
        after_y: Optional[int],
    ) -> StepOutcome:
        unselected = [y for y in badge_ys if not _is_row_selected(screen, y)]
        target_y: Optional[int] = None
        if after_y is not None:
            for y in unselected:
                if y > after_y + 40:
                    target_y = y
                    break
        elif unselected:
            target_y = unselected[0]

        if target_y is not None:
            ctx.phase = "select_next_unread"
            ctx.data["last_selected_y"] = target_y
            ctx.data["need_select_unread"] = False
            ctx.data["left_scroll_stalls"] = 0
            ctx.data["story_counted_for_current"] = False
            _reset_chat_tracking(ctx)
            nav.tap(600, min(885, max(350, target_y)), wait_after=1.2)
            return step_continue()

        # No unread badge visible below current row -> scroll the left unread list down
        ctx.phase = "scroll_left_list"
        ctx.data["prev_left_crop"] = screen[315:915, 340:1010].copy()
        ctx.data["need_select_unread"] = True
        ctx.data["last_selected_y"] = None
        _reset_chat_tracking(ctx)
        nav.swipe(600, 820, 600, 360, duration_ms=320, wait_after=0.9)
        return step_continue()

    def step(ctx: FSMContext, screen: np.ndarray, cur_screen: str) -> StepOutcome:
        if ctx.data.get("momo_done"):
            ctx.phase = "return_lobby"
            if cur_screen == "lobby":
                cleared = int(ctx.data.get("cleared_count", 0))
                skipped = int(ctx.data.get("stories_skipped", 0))
                return step_done(f"桃信清理完成（共推进 {cleared} 段，跳过好感故事 {skipped} 篇）")
            if cur_screen == "momotalk":
                nav.tap(1681, 176, wait_after=0.8)
                return step_continue()
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        story_outcome = handle_story_skip_step(
            nav, ctx, screen, cur_screen, on_confirmed=_on_story_skipped
        )
        if story_outcome is not None:
            return story_outcome

        cleared_count = int(ctx.data.get("cleared_count", 0))
        if cur_screen == "momotalk":
            boxes = ocr_recognize(screen, min_score=0.50)
            # Post-skip golden flash shows '好感故事奖励' without the blue '进入好感故事' button
            # right before the Pyroxene '获得奖励！' popup animates in.
            if (
                has_any_text(boxes, ("好感故事奖励",), roi=(1050, 560, 620, 130))
                and find_text(boxes, ("进入好感故事",), roi=(1050, 740, 620, 180)) is None
            ):
                ctx.phase = "wait_bond_reward_popup"
                nav.sleep(1.0)
                return step_wait()
        else:
            boxes = []

        if cur_screen in ("momotalk", "lobby") and max_chats > 0 and cleared_count >= max_chats:
            nav.log("INFO", f"已达到本次桃信清理上限 ({max_chats})，关闭桃信返回大厅")
            ctx.data["momo_done"] = True
            return step_continue()

        if cur_screen == "momotalk":
            # 1. Sort dropdown popup open -> select '未读' and confirm
            if has_any_text(boxes, ("排序",), roi=(320, 300, 200, 90)) and has_any_text(
                boxes, ("未读",), roi=(720, 390, 240, 100)
            ):
                ctx.phase = "sort_popup"
                unread_opt = find_text(boxes, ("未读",), roi=(720, 390, 240, 100), exact=True)
                nav.tap(*(unread_opt.cx, unread_opt.cy) if unread_opt else (834, 441), wait_after=0.4)
                conf_opt = find_text(boxes, ("确认",), roi=(560, 650, 240, 110), exact=True)
                nav.tap(*(conf_opt.cx, conf_opt.cy) if conf_opt else (672, 710), wait_after=0.8)
                ctx.data["sort_checked"] = True
                return step_continue()

            # 2. Contacts tab -> switch to Message tab
            if has_any_text(boxes, ("成员(", "即将迎来生日"), roi=(330, 220, 420, 160)):
                ctx.phase = "switch_msg_tab"
                nav.tap(255, 415, wait_after=0.9)
                return step_continue()

            # 3. Check total unread count
            for b in boxes:
                if 320 <= b.cx <= 680 and 220 <= b.cy <= 310:
                    m = _UNREAD_COUNT_RE.search(b.raw_text)
                    if m and int(m.group(1)) == 0:
                        nav.log("INFO", "桃信已全部清理（未读 0 条）")
                        ctx.data["momo_done"] = True
                        return step_continue()

            badge_ys = _find_unread_badge_ys(screen)

            # 4. Ensure sorted by '未读' descending (unread badges at top)
            if not ctx.data.get("sort_checked"):
                if not has_any_text(boxes, ("未读",), roi=(660, 230, 210, 75)):
                    ctx.phase = "open_sort"
                    nav.tap(765, 265, wait_after=0.8)
                    return step_continue()
                if not badge_ys and not ctx.data.get("sort_flipped"):
                    ctx.phase = "flip_sort"
                    nav.tap(940, 265, wait_after=0.8)
                    ctx.data["sort_flipped"] = True
                    return step_continue()
                ctx.data["sort_checked"] = True
                if not badge_ys:
                    return _advance_or_scroll_left(ctx, screen, badge_ys, after_y=None)

            # 4b. After scrolling the left list, pick the newly revealed top-most unread row
            if ctx.data.get("need_select_unread"):
                left_crop = screen[315:915, 340:1010]
                prev_left = ctx.data.get("prev_left_crop")
                moved = True
                if prev_left is not None and prev_left.shape == left_crop.shape:
                    ldiff = float(
                        np.mean(np.abs(left_crop.astype(np.float32) - prev_left.astype(np.float32)))
                    )
                    moved = ldiff >= _LEFT_SCROLL_DIFF_THRESHOLD
                if moved:
                    ctx.data["left_scroll_stalls"] = 0
                else:
                    stalls = int(ctx.data.get("left_scroll_stalls", 0)) + 1
                    ctx.data["left_scroll_stalls"] = stalls
                    if stalls >= 2:
                        nav.log("INFO", "左侧未读列表已滑到底部且无更多可处理未读，结束桃信清理")
                        ctx.data["momo_done"] = True
                        return step_continue()
                return _advance_or_scroll_left(ctx, screen, badge_ys, after_y=None)

            # 5. Right pane actions
            # 5a. Relationship story preview modal ('进入好感故事' big blue button)
            enter_story_btn = find_text(boxes, ("进入好感故事",), roi=(1050, 740, 620, 180))
            if enter_story_btn is not None:
                if cfg.skip_story:
                    ctx.phase = "enter_bond_story"
                    nav.log("INFO", "进入学生好感故事")
                    ctx.data["in_story"] = True
                    ctx.data["post_story_wait"] = False
                    ctx.data["story_counted_for_current"] = False
                    _reset_chat_tracking(ctx)
                    nav.tap(enter_story_btn.cx, enter_story_btn.cy, wait_after=2.5)
                else:
                    ctx.phase = "skip_bond_preview"
                    nav.log("INFO", "已关闭好感故事自动跳过，关闭预览并切换下一位学生")
                    nav.tap(1671, 275, wait_after=0.7)
                    ctx.data["cleared_count"] = cleared_count + 1
                    ctx.data["story_counted_for_current"] = False
                    return _advance_or_scroll_left(
                        ctx, screen, badge_ys, after_y=ctx.data.get("last_selected_y")
                    )
                return step_continue()

            # 5b. Reply choice box ('回复') — prioritized over older pink story buttons above it.
            # Single-option reply cards sit around y≈770..790 already fully visible, so only
            # swipe when genuinely clipped near the bottom edge (cy >= 835) and at most once.
            reply_box = _find_reply_box(boxes)
            if reply_box is not None:
                ctx.data["story_counted_for_current"] = False
                _reset_chat_tracking(ctx, reset_reply_scroll=False)
                if reply_box.cy >= 835 and not ctx.data.get("reply_scrolled"):
                    ctx.phase = "scroll_reply_into_view"
                    ctx.data["reply_scrolled"] = True
                    nav.swipe(1380, 780, 1380, 360, duration_ms=260, wait_after=0.6)
                else:
                    ctx.phase = "tap_reply"
                    ctx.data["reply_scrolled"] = False
                    nav.tap(1430, min(885, reply_box.cy + 78), wait_after=1.8)
                return step_continue()
            ctx.data["reply_scrolled"] = False

            # 5c. Pink '进入...的好感故事' button in chat stream (bottom-most)
            pink_story_btn = _find_pink_story_btn(boxes)
            if pink_story_btn is not None:
                ctx.phase = "open_bond_preview"
                ctx.data["story_counted_for_current"] = False
                _reset_chat_tracking(ctx)
                nav.tap(pink_story_btn.cx, pink_story_btn.cy, wait_after=1.0)
                return step_continue()

            # 5d. Empty right pane ('请选择成员')
            if has_any_text(boxes, ("请选择成员",), roi=(1120, 480, 480, 180)):
                ctx.phase = "select_first_unread"
                return _advance_or_scroll_left(ctx, screen, badge_ys, after_y=None)

            # 5e. Typing/animation detection — NO repeated right-pane swipes!
            chat_crop = screen[240:920, 1060:1700]
            prev_crop = ctx.data.get("last_chat_crop")
            if prev_crop is not None and prev_crop.shape == chat_crop.shape:
                diff = float(np.mean(np.abs(chat_crop.astype(np.float32) - prev_crop.astype(np.float32))))
                if diff >= _CHAT_DIFF_THRESHOLD:
                    ctx.phase = "wait_chat_animating"
                    ctx.data["last_chat_crop"] = chat_crop.copy()
                    ctx.data["idle_ticks"] = 0
                    nav.sleep(1.0)
                    return step_wait()
            ctx.data["last_chat_crop"] = chat_crop.copy()

            idle_ticks = int(ctx.data.get("idle_ticks", 0)) + 1
            ctx.data["idle_ticks"] = idle_ticks
            last_y = ctx.data.get("last_selected_y")
            if idle_ticks <= _IDLE_WAIT_LIMIT:
                ctx.phase = "wait_chat_typing"
                nav.sleep(1.0)
                return step_wait()

            # Red badge persists while staying on the same chat; tapping the next unselected
            # student clears it automatically. Avoid double-counting if bond story already counted.
            if not ctx.data.get("story_counted_for_current"):
                ctx.data["cleared_count"] = cleared_count + 1
            ctx.data["story_counted_for_current"] = False
            return _advance_or_scroll_left(ctx, screen, badge_ys, after_y=last_y)

        if cur_screen == "lobby":
            ctx.phase = "enter_momotalk"
            ctx.data["sort_checked"] = False
            ctx.data["sort_flipped"] = False
            ctx.data["last_selected_y"] = None
            ctx.data["need_select_unread"] = False
            ctx.data["prev_left_crop"] = None
            ctx.data["left_scroll_stalls"] = 0
            ctx.data["story_counted_for_current"] = False
            _reset_chat_tracking(ctx)
            nav.log("INFO", "进入桃信")
            momo_box = find_text(screen, ("桃信",), roi=(160, 170, 140, 120))
            if momo_box is not None:
                nav.tap(momo_box.cx, max(160, momo_box.cy - 25), wait_after=1.5)
            else:
                nav.tap(223, 215, wait_after=1.5)
            return step_continue()

        if cur_screen != "unknown":
            ctx.phase = "return_lobby_first"
            return nav.return_lobby_step(screen, cur_screen, ctx.data)

        if ctx.phase in ("", "init") and not ctx.data.get("woke_idle"):
            ctx.data["woke_idle"] = True
            nav.log("INFO", "当前画面可能为大厅待机动画，轻触屏幕唤醒 HUD")
            nav.tap(960, 540, wait_after=1.2)
            return step_continue()

        return step_unexpected(f"桃信清理未检测到预期界面 (当前={cur_screen}, 阶段={ctx.phase})")

    TaskStateMachine(
        task_id="momotalk",
        nav=nav,
        step_fn=step,
        passthrough_fn=passthrough,
        timeout=timeout,
        max_steps=max_steps,
    ).run()
