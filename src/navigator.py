"""Navigation helpers, template-anchored tapping, and state-aware return-to-lobby."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from .adb_client import AdbClient
from .config import AppConfig
from .ocr import find_text
from .state_machine import (
    DEFAULT_DEBUG_UNKNOWN_DIR,
    StepOutcome,
    intercept_global_popup,
    save_unknown_snapshot,
    step_continue,
    step_done,
    step_unexpected,
)
from .vision import (
    MatchResult,
    ROI,
    detect_current_screen,
    find_modal_close_x,
    has_subscreen_topbar,
    is_lobby,
    match_template,
)


class TaskStopped(Exception):
    """Raised cooperatively when the user requests to stop execution."""


class Navigator:
    """Shared screen navigation, polling, and popup handling across all tasks."""

    def __init__(
        self,
        adb: AdbClient,
        config: AppConfig,
        stop_event: threading.Event,
        log: Callable[[str, str], None],
        debug_unknown_dir: Optional[Path] = None,
    ) -> None:
        self.adb = adb
        self.config = config
        self.stop_event = stop_event
        self.log = log
        self.debug_unknown_dir = Path(debug_unknown_dir) if debug_unknown_dir else DEFAULT_DEBUG_UNKNOWN_DIR
        self.current_task_id: str = "global"
        self.last_snapshot_task_id: Optional[str] = None

    def check_stop(self) -> None:
        if self.stop_event.is_set():
            raise TaskStopped("用户已停止任务")

    def sleep(self, seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, seconds)
        while time.monotonic() < deadline:
            self.check_stop()
            time.sleep(min(0.15, max(0.0, deadline - time.monotonic())))

    def screencap(self) -> np.ndarray:
        self.check_stop()
        return self.adb.screencap()

    def tap(self, x: int, y: int, wait_after: Optional[float] = None, jitter: int = 2) -> None:
        self.check_stop()
        self.adb.tap(x, y, jitter=jitter)
        delay = self.config.adb.action_delay if wait_after is None else wait_after
        if delay > 0:
            self.sleep(delay)

    def tap_template(
        self,
        template_name: str,
        fallback_xy: Tuple[int, int],
        roi: Optional[ROI] = None,
        threshold: float = 0.78,
        wait_after: Optional[float] = None,
        jitter: int = 2,
    ) -> bool:
        """Match a template on the live screen and tap its center; fall back to fixed coordinates."""
        screen = self.screencap()
        m = match_template(screen, template_name, roi=roi, threshold=threshold)
        if m.found:
            self.tap(m.cx, m.cy, wait_after=wait_after, jitter=jitter)
            return True
        self.log("INFO", f"模板 {template_name} 未命中({m.score:.2f})，使用预设坐标 {fallback_xy}")
        self.tap(fallback_xy[0], fallback_xy[1], wait_after=wait_after, jitter=jitter)
        return False

    def tap_text(
        self,
        keywords: Sequence[str],
        fallback_xy: Optional[Tuple[int, int]] = None,
        roi: Optional[ROI] = None,
        exact: bool = False,
        min_score: float = 0.55,
        wait_after: Optional[float] = None,
        jitter: int = 2,
        screen: Optional[np.ndarray] = None,
    ) -> bool:
        """Locate text via OCR and tap its center; optionally fall back to fixed coordinates."""
        live_screen = screen if screen is not None else self.screencap()
        box = find_text(live_screen, keywords=keywords, roi=roi, exact=exact, min_score=min_score)
        if box is not None:
            self.log("INFO", f"OCR命中文字 '{box.raw_text}' ({box.score:.2f}) -> 点击 ({box.cx}, {box.cy})")
            self.tap(box.cx, box.cy, wait_after=wait_after, jitter=jitter)
            return True
        if fallback_xy is not None:
            self.log("INFO", f"OCR未命中 {list(keywords)}，使用预设坐标 {fallback_xy}")
            self.tap(fallback_xy[0], fallback_xy[1], wait_after=wait_after, jitter=jitter)
        return False

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 320, wait_after: float = 0.6) -> None:
        self.check_stop()
        self.adb.swipe(x1, y1, x2, y2, duration_ms=duration_ms)
        if wait_after > 0:
            self.sleep(wait_after)

    def wait_for(
        self,
        template_name: str,
        timeout: Optional[float] = None,
        interval: float = 0.45,
        roi: Optional[ROI] = None,
        threshold: float = 0.80,
    ) -> Optional[MatchResult]:
        limit = self.config.adb.wait_timeout if timeout is None else timeout
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline:
            screen = self.screencap()
            m = match_template(screen, template_name, roi=roi, threshold=threshold)
            if m.found:
                return m
            self.sleep(interval)
        return None

    def dismiss_popups(self, max_steps: int = 6) -> None:
        """Dismiss reward banners, bond-up animations, or generic confirm/close dialogs."""
        for _ in range(max_steps):
            screen = self.screencap()
            cur_screen = detect_current_screen(screen)
            res = intercept_global_popup(self, screen, cur_screen=cur_screen)
            if not res.handled:
                break

    def return_lobby_step(
        self,
        screen: np.ndarray,
        cur_screen: str,
        state: Dict[str, Any],
    ) -> StepOutcome:
        """Single-step state handler for returning to the main Lobby inside a TaskStateMachine."""
        if cur_screen == "lobby" or is_lobby(screen):
            return step_done()

        if cur_screen == "social" or match_template(
            screen, "social_club_card", roi=(220, 420, 350, 180), threshold=0.78
        ).found:
            self.tap(960, 860, wait_after=0.8)
            return step_continue()

        if cur_screen == "momotalk":
            self.tap(1681, 176, wait_after=0.8)
            return step_continue()

        if cur_screen == "story_notice":
            self.tap(768, 829, wait_after=0.8)
            return step_continue()

        if has_subscreen_topbar(screen):
            home_attempts = int(state.get("home_attempts", 0))
            if home_attempts < 2:
                state["home_attempts"] = home_attempts + 1
                self.tap(1855, 52, wait_after=1.1, jitter=1)
            else:
                state["home_attempts"] = 0
                self.tap(85, 58, wait_after=1.0, jitter=1)
            return step_continue()

        close_x = find_modal_close_x(screen, threshold=0.78)
        if close_x.found:
            self.tap(close_x.cx, close_x.cy, wait_after=0.8)
            return step_continue()

        return step_unexpected(f"返回大厅时遇到未知界面: {cur_screen}")

    def ensure_lobby(self, timeout: float = 24.0) -> bool:
        """Return safely to the main Lobby from any sub-screen or open modal."""
        deadline = time.monotonic() + timeout
        state: Dict[str, Any] = {}
        unknown_streak = 0
        snapshot_saved = False

        while time.monotonic() < deadline:
            screen = self.screencap()
            cur_screen = detect_current_screen(screen)
            if cur_screen == "lobby" or is_lobby(screen):
                return True

            if intercept_global_popup(self, screen, cur_screen=cur_screen).handled:
                unknown_streak = 0
                snapshot_saved = False
                continue

            outcome = self.return_lobby_step(screen, cur_screen, state)
            if outcome.status.value == "done":
                return True
            if outcome.status.value == "continue":
                unknown_streak = 0
                snapshot_saved = False
                continue

            unknown_streak += 1
            if unknown_streak >= 3 and not snapshot_saved:
                save_unknown_snapshot(
                    screen=screen,
                    task_id=self.current_task_id or "ensure_lobby",
                    reason=f"返回大厅连续 {unknown_streak} 次未识别预期界面",
                    phase="ensure_lobby",
                    screen_name=cur_screen,
                    debug_dir=self.debug_unknown_dir,
                    log=self.log,
                )
                self.last_snapshot_task_id = self.current_task_id or "ensure_lobby"
                snapshot_saved = True

            # Fallback for transitional overlays / loading banners
            self.tap(960, 930, wait_after=0.8)
        return False

    def go_campaign(self, timeout: float = 20.0) -> bool:
        """Navigate from anywhere to the 业务区 (Campaign) hub using state checks."""
        deadline = time.monotonic() + timeout
        unknown_streak = 0
        snapshot_saved = False

        while time.monotonic() < deadline:
            screen = self.screencap()
            cur_screen = detect_current_screen(screen)
            if cur_screen == "campaign":
                return True

            if intercept_global_popup(self, screen, cur_screen=cur_screen).handled:
                unknown_streak = 0
                snapshot_saved = False
                continue

            if cur_screen == "lobby" or is_lobby(screen):
                unknown_streak = 0
                snapshot_saved = False
                self.tap_template(
                    "lobby_campaign",
                    (1800, 905),
                    roi=(1690, 860, 220, 100),
                    threshold=0.78,
                    wait_after=1.2,
                )
                continue

            if cur_screen == "social" or has_subscreen_topbar(screen):
                unknown_streak = 0
                snapshot_saved = False
                if not self.ensure_lobby(timeout=max(5.0, deadline - time.monotonic())):
                    return False
                continue

            unknown_streak += 1
            if unknown_streak >= 3 and not snapshot_saved:
                save_unknown_snapshot(
                    screen=screen,
                    task_id=self.current_task_id or "go_campaign",
                    reason=f"前往业务区连续 {unknown_streak} 次未识别预期界面",
                    phase="go_campaign",
                    screen_name=cur_screen,
                    debug_dir=self.debug_unknown_dir,
                    log=self.log,
                )
                self.last_snapshot_task_id = self.current_task_id or "go_campaign"
                snapshot_saved = True
            self.sleep(0.6)

        return False
