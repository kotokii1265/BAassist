"""Task: MomoTalk clearing (清理桃信) via FSM — replies to unread chats and skips bond stories."""

from __future__ import annotations

import re
from typing import Set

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
_MOMO_ROW_TAP_YS = [380, 492, 608, 723, 839]
_CHAT_DIFF_THRESHOLD = 2.0
_IDLE_WAIT_LIMIT = 8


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


def _find_next_unread_row(screen: np.ndarray, start_idx: int = 0):
    """Return (row_idx, tap_y) for the next unread row starting from start_idx, else None."""
    n = len(_MOMO_ROW_BADGE_YS)
    for offset in range(n):
        idx = (start_idx + offset) % n
        if _has_unread_badge(screen, _MOMO_ROW_BADGE_YS[idx]):
            return idx, _MOMO_ROW_TAP_YS[idx]
    return None


def _reset_chat_tracking(ctx: FSMContext, *, reset_reply_scroll: bool = True) -> None:
    ctx.data["idle_ticks"] = 0
    ctx.data["last_chat_crop"] = None
    if reset_reply_scroll:
        ctx.data["reply_scrolled"] = False


def run_momotalk(nav: Navigator, timeout: float = 600.0, max_steps: int = 500) -> None:
    cfg = nav.config.momotalk
    max_chats = max(0, int(cfg.max_chats))

    def passthrough(ctx: FSMContext) -> Set[str]:
        if ctx.data.get("momo_done"):
            return set()
        return {"momotalk", "story_play", "story_skip_confirm"}

    def _on_story_skipped(ctx: FSMContext) -> None:
        ctx.data["stories_skipped"] = int(ctx.data.get("stories_skipped", 0)) + 1
        ctx.data["cleared_count"] = int(ctx.data.get("cleared_count", 0)) + 1
        _reset_chat_tracking(ctx)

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

            # 4. Ensure sorted by '未读' descending (unread badges at top)
            if not ctx.data.get("sort_checked"):
                if not has_any_text(boxes, ("未读",), roi=(660, 230, 210, 75)):
                    ctx.phase = "open_sort"
                    nav.tap(765, 265, wait_after=0.8)
                    return step_continue()
                if not _has_unread_badge(screen, _MOMO_ROW_BADGE_YS[0]) and not ctx.data.get("sort_flipped"):
                    ctx.phase = "flip_sort"
                    nav.tap(940, 265, wait_after=0.8)
                    ctx.data["sort_flipped"] = True
                    return step_continue()
                ctx.data["sort_checked"] = True

            # 5. Right pane actions
            # 5a. Relationship story preview modal ('进入好感故事' big blue button)
            enter_story_btn = find_text(boxes, ("进入好感故事",), roi=(1050, 740, 620, 180))
            if enter_story_btn is not None:
                if cfg.skip_story:
                    ctx.phase = "enter_bond_story"
                    nav.log("INFO", "进入学生好感故事")
                    ctx.data["in_story"] = True
                    ctx.data["post_story_wait"] = False
                    _reset_chat_tracking(ctx)
                    nav.tap(enter_story_btn.cx, enter_story_btn.cy, wait_after=2.5)
                else:
                    ctx.phase = "skip_bond_preview"
                    nav.log("INFO", "已关闭好感故事自动跳过，关闭预览并切换下一位学生")
                    nav.tap(1671, 275, wait_after=0.7)
                    ctx.data["cleared_count"] = cleared_count + 1
                    _reset_chat_tracking(ctx)
                    cur_idx = int(ctx.data.get("selected_row_idx", 0))
                    nxt = _find_next_unread_row(screen, start_idx=cur_idx + 1)
                    if nxt is not None:
                        ctx.data["selected_row_idx"] = nxt[0]
                        nav.tap(600, nxt[1], wait_after=1.0)
                return step_continue()

            # 5b. Reply choice box ('回复') — prioritized over older pink story buttons above it.
            # Single-option reply cards sit around y≈770..790 already fully visible, so only
            # swipe when genuinely clipped near the bottom edge (cy >= 835) and at most once.
            reply_box = _find_reply_box(boxes)
            if reply_box is not None:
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
                _reset_chat_tracking(ctx)
                nav.tap(pink_story_btn.cx, pink_story_btn.cy, wait_after=1.0)
                return step_continue()

            # 5d. Empty right pane ('请选择成员')
            if has_any_text(boxes, ("请选择成员",), roi=(1120, 480, 480, 180)):
                ctx.phase = "select_first_unread"
                _reset_chat_tracking(ctx)
                nxt = _find_next_unread_row(screen, start_idx=0)
                if nxt is None:
                    nav.log("INFO", "左侧列表前 5 行已无未读红标，结束桃信清理")
                    ctx.data["momo_done"] = True
                    return step_continue()
                ctx.data["selected_row_idx"] = nxt[0]
                nav.tap(600, nxt[1], wait_after=1.2)
                return step_continue()

            # 5e. Typing/animation detection & patient bottom-scrolling before advancing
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
            if idle_ticks in (2, 4):
                ctx.phase = "scroll_chat_down"
                nav.swipe(1380, 780, 1380, 320, duration_ms=280, wait_after=0.8)
                return step_wait()
            if idle_ticks <= _IDLE_WAIT_LIMIT:
                ctx.phase = "wait_chat_typing"
                nav.sleep(1.0)
                return step_wait()

            # Truly static & bottom-scrolled chat with no reply/story prompt -> advance
            ctx.data["cleared_count"] = cleared_count + 1
            _reset_chat_tracking(ctx)
            cur_idx = int(ctx.data.get("selected_row_idx", 0))
            nxt = _find_next_unread_row(screen, start_idx=cur_idx + 1)
            if nxt is None:
                nav.log("INFO", "左侧列表前 5 行已无未读红标，结束桃信清理")
                ctx.data["momo_done"] = True
                return step_continue()
            ctx.phase = "select_next_unread"
            ctx.data["selected_row_idx"] = nxt[0]
            nav.tap(600, nxt[1], wait_after=1.2)
            return step_continue()

        if cur_screen == "lobby":
            ctx.phase = "enter_momotalk"
            ctx.data["sort_checked"] = False
            ctx.data["sort_flipped"] = False
            ctx.data["selected_row_idx"] = 0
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

        return step_unexpected(f"桃信清理未检测到预期界面 (当前={cur_screen}, 阶段={ctx.phase})")

    TaskStateMachine(
        task_id="momotalk",
        nav=nav,
        step_fn=step,
        passthrough_fn=passthrough,
        timeout=timeout,
        max_steps=max_steps,
    ).run()
