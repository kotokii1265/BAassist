"""Shared story-playback skipping helper for MomoTalk and Story clearing tasks."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from ..navigator import Navigator
from ..ocr import find_text, ocr_recognize
from ..state_machine import FSMContext, StepOutcome, step_continue, step_wait


_NON_STORY_SCREENS = frozenset(
    {
        "momotalk",
        "lobby",
        "story_episodes",
        "story_mini",
        "story_group",
        "story_main",
        "story_hub",
        "story_notice",
    }
)


def handle_story_skip_step(
    nav: Navigator,
    ctx: FSMContext,
    screen: np.ndarray,
    cur_screen: str,
    on_confirmed: Optional[Callable[[FSMContext], None]] = None,
) -> Optional[StepOutcome]:
    """Handle story playback menu -> skip >> -> summary confirm popup and post-skip transitions."""
    if cur_screen in _NON_STORY_SCREENS:
        ctx.data["in_story"] = False
        ctx.data["post_story_wait"] = False
        ctx.data["story_wait_ticks"] = 0
        ctx.data["menu_opened"] = False
        return None

    if cur_screen == "story_skip_confirm":
        ctx.phase = "confirm_story_skip"
        boxes = ocr_recognize(screen, min_score=0.50)
        conf_box = find_text(
            boxes, ("确认", "确定"), roi=(980, 720, 340, 140), exact=True, min_score=0.50
        )
        tx, ty = (conf_box.cx, conf_box.cy) if conf_box is not None else (1151, 780)
        nav.log("INFO", "确认跳过剧情")
        nav.tap(tx, ty, wait_after=2.2)
        ctx.data["menu_opened"] = False
        ctx.data["in_story"] = False
        ctx.data["post_story_wait"] = True
        ctx.data["story_wait_ticks"] = 0
        if on_confirmed is not None:
            on_confirmed(ctx)
        return step_continue()

    if cur_screen == "story_play":
        ctx.phase = "skip_story_play"
        ctx.data["in_story"] = True
        ctx.data["post_story_wait"] = False
        ctx.data["story_wait_ticks"] = 0
        if ctx.data.get("menu_opened"):
            nav.log("INFO", "点击剧情跳过图标 (>>)")
            nav.tap(1810, 177, wait_after=0.9)
            ctx.data["menu_opened"] = False
            return step_continue()
        boxes = ocr_recognize(screen, min_score=0.50)
        menu_box = find_text(
            boxes, ("菜单",), roi=(1700, 10, 220, 100), exact=True, min_score=0.50
        )
        tx, ty = (menu_box.cx, menu_box.cy) if menu_box is not None else (1805, 57)
        nav.tap(tx, ty, wait_after=0.7)
        ctx.data["menu_opened"] = True
        return step_continue()

    if cur_screen == "unknown" and (ctx.data.get("in_story") or ctx.data.get("post_story_wait")):
        ticks = int(ctx.data.get("story_wait_ticks", 0)) + 1
        ctx.data["story_wait_ticks"] = ticks
        if ctx.data.get("post_story_wait"):
            if ticks <= 2:
                ctx.phase = "wait_post_story_settle"
                nav.sleep(1.0)
                return step_wait()
            if ticks <= 25:
                ctx.phase = "wait_post_story_reward"
                nav.tap(960, 540, wait_after=1.0)
                return step_wait()
            ctx.data["post_story_wait"] = False
            ctx.data["story_wait_ticks"] = 0
            return None
        if ticks <= 25:
            ctx.phase = "wait_story_hud"
            nav.tap(960, 540, wait_after=1.0)
            return step_wait()
        ctx.data["in_story"] = False
        ctx.data["story_wait_ticks"] = 0

    return None
