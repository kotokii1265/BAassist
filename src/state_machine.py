"""Looping finite-state machine, global popup interception, and unknown-screen snapshots."""

from __future__ import annotations

import datetime
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, AbstractSet, Any, Callable, Dict, Optional

import numpy as np

from .ocr import find_text, format_ocr_summary, has_any_text, ocr_recognize
from .vision import (
    BASE_DIR,
    detect_current_screen,
    find_confirm_button,
    find_modal_close_x,
    find_skip_button,
    is_stage_info_open,
    match_template,
    save_image,
)

if TYPE_CHECKING:
    from .navigator import Navigator

DEFAULT_DEBUG_UNKNOWN_DIR = BASE_DIR / "debug_unknown"


class TaskFailedError(RuntimeError):
    """Raised when a task encounters an unrecoverable state or exceeded unexpected retries."""


class TaskTimeoutError(TaskFailedError):
    """Raised when a task exceeds its maximum time or step budget."""


class TaskSkippedError(TaskFailedError):
    """Raised when a task aborts/skips abnormally instead of completing normally."""


def _sanitize_task_name(task_id: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", (task_id or "unknown").strip())
    return cleaned.strip("_") or "unknown"


def save_unknown_snapshot(
    screen: np.ndarray,
    task_id: str,
    reason: str,
    phase: str = "",
    screen_name: str = "unknown",
    debug_dir: Optional[Path] = None,
    log: Optional[Callable[[str, str], None]] = None,
) -> Path:
    """Save a full-resolution PNG snapshot to debug_unknown/<timestamp>_<task>.png and log state."""
    target_dir = Path(debug_dir) if debug_dir is not None else DEFAULT_DEBUG_UNKNOWN_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
    safe_task = _sanitize_task_name(task_id)
    out_path = target_dir / f"{ts}_{safe_task}.png"
    save_image(out_path, screen)

    if log is not None:
        ocr_note = ""
        try:
            boxes = ocr_recognize(screen, min_score=0.50)
            if boxes:
                ocr_note = f" | OCR={format_ocr_summary(boxes, limit=8)}"
        except Exception:
            ocr_note = ""
        phase_part = f" | 阶段: {phase}" if phase else ""
        log(
            "WARN",
            f"[未知画面快照] 任务={task_id}{phase_part} | 当前识别={screen_name} | 原因={reason}{ocr_note} | 保存={out_path}",
        )
    return out_path


@dataclass(frozen=True)
class PopupAction:
    kind: str
    tap_x: int
    tap_y: int
    wait_after: float
    detail: str


@dataclass(frozen=True)
class PopupInterceptResult:
    handled: bool
    action: Optional[PopupAction] = None


_OCR_POPUP_SCREENS = frozenset(
    {"unknown", "battle_result", "battle_tip", "reward", "bond_up", "notice", "sweep_done", "cafe_intro"}
)
_HIGH_RISK_SPEND_KEYWORDS = (
    "青辉石",
    "消耗青辉石",
    "购买体力",
    "恢复体力",
    "购买AP",
    "恢复AP",
    "回复AP",
    "兑换挑战券",
    "购买悬赏通缉挑战券",
    "购买学院交流会挑战券",
    "购买战术对抗赛挑战券",
    "购买挑战券",
    "购买入场券",
    "要购买",
    "单价",
    "总价",
    "充值",
    "限时招募",
    "通常招募",
    "确定招募",
    "进行招募",
)
_FREE_PACK_STRICT_RISK_KEYWORDS = (
    "消耗青辉石",
    "购买体力",
    "恢复体力",
    "购买AP",
    "恢复AP",
    "兑换挑战券",
    "购买挑战券",
    "是否使用",
    "充值",
    "限时招募",
    "通常招募",
)


def find_sweep_done_confirm_xy(screen: np.ndarray, use_ocr: bool = True) -> Tuple[int, int]:
    """Locate the '确认' button on the '快速战斗完成' modal accurately across UI variants."""
    conf_m = find_confirm_button(screen, threshold=0.80)
    if conf_m.found:
        return conf_m.cx, conf_m.cy
    if use_ocr:
        conf_box = find_text(
            screen,
            ("确认", "确定"),
            roi=(650, 700, 620, 320),
            exact=True,
            min_score=0.55,
            max_len=4,
        )
        if conf_box is not None:
            return conf_box.cx, conf_box.cy
    return 960, 871


def _detect_high_risk_spend_action(
    screen: np.ndarray,
    active_screen: str,
) -> Optional[PopupAction]:
    """Detect any Pyroxene/purchase/recruit confirmation dialog before template confirm clicks."""
    boxes = ocr_recognize(screen, min_score=0.50)
    if not boxes:
        return None
    keywords = (
        _FREE_PACK_STRICT_RISK_KEYWORDS
        if active_screen == "free_pack_modal"
        else _HIGH_RISK_SPEND_KEYWORDS
    )
    if not has_any_text(boxes, keywords, roi=(420, 180, 1080, 680), min_score=0.50):
        return None

    cancel_box = find_text(
        boxes,
        ("取消", "关闭", "放弃", "返回"),
        roi=(0, 120, 1920, 960),
        exact=True,
        min_score=0.55,
        max_len=4,
    )
    if cancel_box is not None:
        return PopupAction(
            "ocr_cancel_risk",
            cancel_box.cx,
            cancel_box.cy,
            0.7,
            f"OCR安全拦截(防误花青辉石/充值)->点击[{cancel_box.raw_text}]",
        )
    if active_screen == "notice":
        close_m = match_template(screen, "modal_close_x", roi=(1180, 180, 360, 160), threshold=0.78)
        if close_m.found:
            return PopupAction(
                "ocr_cancel_risk",
                close_m.cx,
                close_m.cy,
                0.7,
                "OCR安全拦截(防误花青辉石/充值)->点击通知关闭×",
            )
    return PopupAction(
        "ocr_cancel_risk",
        770,
        770,
        0.7,
        "OCR安全拦截(防误花青辉石/充值)->点击取消区域",
    )


def _detect_popup_by_ocr(
    screen: np.ndarray,
    active_screen: str,
    passthrough: AbstractSet[str],
) -> Optional[PopupAction]:
    boxes = ocr_recognize(screen, min_score=0.50)
    if not boxes:
        return None

    # 1. Safety guard against spending Pyroxenes / AP refills accidentally
    risk_action = _detect_high_risk_spend_action(screen, active_screen)
    if risk_action is not None:
        return risk_action

    # 2. OCR SKIP / 跳过按钮 (exclude '跳过对抗赛')
    if "skip" not in passthrough and active_screen != "pvp_formation":
        skip_boxes = [
            b
            for b in boxes
            if len(b.text) <= 4
            and "跳过对抗赛" not in b.text
            and b.text in ("SKIP", "跳过", "跳过动画")
        ]
        if skip_boxes:
            skip_boxes.sort(key=lambda b: -b.score)
            sb = skip_boxes[0]
            return PopupAction("ocr_skip", sb.cx, sb.cy, 0.7, f"OCR跳过按钮[{sb.raw_text}]({sb.score:.2f})")

    # 3. OCR settlement / confirm / retry buttons (covers bottom-right '确认' & unknown modals)
    if "confirm" not in passthrough:
        conf_box = find_text(
            boxes,
            ("确认", "确定", "我知道了", "好的", "重试", "重新连接", "下一步", "继续"),
            roi=(0, 120, 1920, 960),
            exact=True,
            min_score=0.55,
            max_len=5,
        )
        if conf_box is not None:
            return PopupAction(
                "ocr_confirm",
                conf_box.cx,
                conf_box.cy,
                0.8,
                f"OCR确认按钮[{conf_box.raw_text}]({conf_box.score:.2f})",
            )

    # 4. OCR modal close buttons (close Schale News / X-headed dialogs via top-right X, never checkbox)
    if "close_x" not in passthrough:
        if has_any_text(boxes, ("沙勒新闻",), roi=(120, 90, 320, 130)):
            return PopupAction("ocr_close", 1712, 154, 0.7, "OCR关闭沙勒新闻弹窗")
        x_box = find_text(
            boxes,
            ("X", "×"),
            roi=(1100, 80, 720, 260),
            exact=True,
            min_score=0.60,
            max_len=2,
        )
        if x_box is not None:
            return PopupAction(
                "ocr_close",
                x_box.cx,
                x_box.cy,
                0.7,
                f"OCR关闭按钮[{x_box.raw_text}]({x_box.score:.2f})",
            )
        close_box = find_text(
            boxes,
            ("关闭", "今日不再显示", "今日不再提示"),
            roi=(0, 100, 1920, 980),
            exact=True,
            min_score=0.55,
            max_len=6,
        )
        if close_box is not None:
            return PopupAction(
                "ocr_close",
                close_box.cx,
                close_box.cy,
                0.7,
                f"OCR关闭按钮[{close_box.raw_text}]({close_box.score:.2f})",
            )

    # 5. OCR tap-to-continue banners
    if "reward" not in passthrough and has_any_text(
        boxes,
        ("点击继续", "触摸屏幕", "点击屏幕", "获得奖励", "好感等级提升", "等级提升", "TOUCHTOSTART"),
        min_score=0.55,
    ):
        return PopupAction("ocr_tap_continue", 960, 930, 0.7, "OCR轻触继续横幅")

    return None


def detect_global_popup(
    screen: np.ndarray,
    cur_screen: Optional[str] = None,
    passthrough: AbstractSet[str] = frozenset(),
    use_ocr: bool = True,
) -> Optional[PopupAction]:
    """Detect common blocking overlays (template Tier 1 + OCR Tier 2) before task logic."""
    active_screen = cur_screen if cur_screen is not None else detect_current_screen(screen, use_ocr=use_ocr)
    is_passthrough_modal = (active_screen in passthrough) or (
        "stage_info" in passthrough and is_stage_info_open(screen)
    )
    check_overlay_templates = (cur_screen is None) or (active_screen in _OCR_POPUP_SCREENS)

    if check_overlay_templates:
        if "reward" not in passthrough and match_template(
            screen, "banner_reward", roi=(680, 165, 560, 160), threshold=0.78
        ).found:
            return PopupAction("reward", 960, 930, 0.7, "获得奖励弹窗")

        if "bond_up" not in passthrough and match_template(
            screen, "banner_bond_up", roi=(660, 850, 600, 150), threshold=0.75
        ).found:
            return PopupAction("bond_up", 960, 540, 0.7, "好感等级提升弹窗")

    if "skip" not in passthrough and active_screen != "pvp_formation":
        skip_m = find_skip_button(screen, threshold=0.82)
        if skip_m.found:
            return PopupAction("skip", skip_m.cx, skip_m.cy, 0.7, f"SKIP/跳过按钮({skip_m.score:.2f})")

    if check_overlay_templates:
        if "sweep_done" not in passthrough and match_template(
            screen, "modal_sweep_done", roi=(760, 90, 400, 120), threshold=0.78
        ).found:
            tx, ty = find_sweep_done_confirm_xy(screen, use_ocr=use_ocr)
            return PopupAction("sweep_done", tx, ty, 0.7, "快速战斗完成弹窗")

        if "cafe_intro" not in passthrough and match_template(
            screen, "modal_cafe_intro", roi=(830, 220, 260, 110), threshold=0.78
        ).found:
            conf_m = find_confirm_button(screen, threshold=0.82)
            tx, ty = (conf_m.cx, conf_m.cy) if conf_m.found else (960, 690)
            return PopupAction("cafe_intro", tx, ty, 0.7, "说明弹窗")

        if use_ocr and not is_passthrough_modal:
            risk_action = _detect_high_risk_spend_action(screen, active_screen)
            if risk_action is not None:
                return risk_action

        if "notice" not in passthrough and match_template(
            screen, "modal_schale_news", roi=(140, 100, 260, 110), threshold=0.78
        ).found:
            close_m = match_template(screen, "modal_news_close_x", roi=(1640, 100, 140, 110), threshold=0.78)
            tx, ty = (close_m.cx, close_m.cy) if close_m.found else (1712, 154)
            return PopupAction("close_x", tx, ty, 0.7, "沙勒新闻公告弹窗->点击×关闭")

        if "notice" not in passthrough and match_template(
            screen, "modal_notice", roi=(820, 180, 280, 120), threshold=0.78
        ).found:
            conf_m = find_confirm_button(screen, threshold=0.82)
            tx, ty = (conf_m.cx, conf_m.cy) if conf_m.found else (1150, 770)
            return PopupAction("notice", tx, ty, 0.7, "通知确认弹窗")

    if use_ocr and not is_passthrough_modal:
        risk_action = _detect_high_risk_spend_action(screen, active_screen)
        if risk_action is not None:
            return risk_action

    if not is_passthrough_modal and "confirm" not in passthrough:
        conf_m = find_confirm_button(screen, threshold=0.82)
        if conf_m.found:
            return PopupAction("confirm", conf_m.cx, conf_m.cy, 0.7, f"通用确认按钮({conf_m.score:.2f})")

    if not is_passthrough_modal and "close_x" not in passthrough:
        close_m = find_modal_close_x(screen, threshold=0.80)
        if close_m.found:
            return PopupAction("close_x", close_m.cx, close_m.cy, 0.7, f"通用关闭按钮×({close_m.score:.2f})")

    # Tier 2: OCR fallback for unseen modals, battle results, and text buttons
    if use_ocr and not is_passthrough_modal and active_screen in _OCR_POPUP_SCREENS:
        return _detect_popup_by_ocr(screen, active_screen=active_screen, passthrough=passthrough)

    return None


def intercept_global_popup(
    nav: Navigator,
    screen: np.ndarray,
    cur_screen: Optional[str] = None,
    passthrough: AbstractSet[str] = frozenset(),
) -> PopupInterceptResult:
    """Detect and dismiss one global popup if present."""
    action = detect_global_popup(screen, cur_screen=cur_screen, passthrough=passthrough)
    if action is None:
        return PopupInterceptResult(handled=False, action=None)
    nav.log("INFO", f"[全局弹窗拦截] {action.detail} -> 点击 ({action.tap_x}, {action.tap_y})")
    nav.tap(action.tap_x, action.tap_y, wait_after=action.wait_after)
    return PopupInterceptResult(handled=True, action=action)


class StepStatus(Enum):
    CONTINUE = "continue"
    WAIT = "wait"
    UNEXPECTED = "unexpected"
    DONE = "done"
    SKIP = "skip"
    FAIL = "fail"


@dataclass
class StepOutcome:
    status: StepStatus
    message: str = ""


def step_continue(message: str = "") -> StepOutcome:
    return StepOutcome(StepStatus.CONTINUE, message)


def step_wait(message: str = "") -> StepOutcome:
    return StepOutcome(StepStatus.WAIT, message)


def step_unexpected(message: str = "") -> StepOutcome:
    return StepOutcome(StepStatus.UNEXPECTED, message)


def step_done(message: str = "") -> StepOutcome:
    return StepOutcome(StepStatus.DONE, message)


def step_skip(message: str = "") -> StepOutcome:
    return StepOutcome(StepStatus.SKIP, message)


def step_fail(message: str = "") -> StepOutcome:
    return StepOutcome(StepStatus.FAIL, message)


@dataclass
class FSMContext:
    task_id: str
    nav: Navigator
    phase: str = "init"
    step_count: int = 0
    unknown_streak: int = 0
    snapshot_saved_for_streak: bool = False
    consecutive_popups: int = 0
    last_screen: str = "unknown"
    data: Dict[str, Any] = field(default_factory=dict)


class TaskStateMachine:
    """Screen-recognition-driven loop state machine for BA daily tasks."""

    def __init__(
        self,
        task_id: str,
        nav: Navigator,
        step_fn: Callable[[FSMContext, np.ndarray, str], StepOutcome],
        passthrough_fn: Optional[Callable[[FSMContext], AbstractSet[str]] | AbstractSet[str]] = None,
        timeout: float = 90.0,
        max_steps: int = 120,
        unknown_snapshot_threshold: int = 3,
        max_unknown_before_fail: Optional[int] = 6,
        max_consecutive_popups: int = 15,
        unknown_retry_delay: float = 0.6,
        min_loop_interval: float = 0.25,
    ) -> None:
        self.task_id = task_id
        self.nav = nav
        self.step_fn = step_fn
        self.passthrough_fn = passthrough_fn
        self.timeout = timeout
        self.max_steps = max_steps
        self.unknown_snapshot_threshold = max(1, int(unknown_snapshot_threshold))
        self.max_unknown_before_fail = max_unknown_before_fail
        self.max_consecutive_popups = max(1, int(max_consecutive_popups))
        self.unknown_retry_delay = unknown_retry_delay
        self.min_loop_interval = max(0.0, float(min_loop_interval))

    def _get_passthrough(self, ctx: FSMContext) -> AbstractSet[str]:
        if self.passthrough_fn is None:
            return frozenset()
        if callable(self.passthrough_fn):
            return self.passthrough_fn(ctx)
        return self.passthrough_fn

    def _record_snapshot(
        self,
        screen: np.ndarray,
        ctx: FSMContext,
        reason: str,
        cur_screen: str,
    ) -> Path:
        path = save_unknown_snapshot(
            screen=screen,
            task_id=self.task_id,
            reason=reason,
            phase=ctx.phase,
            screen_name=cur_screen,
            debug_dir=getattr(self.nav, "debug_unknown_dir", None),
            log=self.nav.log,
        )
        if hasattr(self.nav, "last_snapshot_task_id"):
            self.nav.last_snapshot_task_id = self.task_id
        return path

    def _throttle_loop(self, iter_start: float) -> None:
        if self.min_loop_interval <= 0 or float(self.nav.config.adb.action_delay) <= 0:
            return
        remaining = self.min_loop_interval - (time.monotonic() - iter_start)
        if remaining > 0.01:
            self.nav.sleep(remaining)

    def run(self) -> str:
        ctx = FSMContext(task_id=self.task_id, nav=self.nav)
        deadline = time.monotonic() + max(0.05, float(self.timeout))
        last_screen_img: Optional[np.ndarray] = None

        while time.monotonic() < deadline and ctx.step_count < self.max_steps:
            iter_start = time.monotonic()
            self.nav.check_stop()
            screen = self.nav.screencap()
            last_screen_img = screen
            cur_screen = detect_current_screen(screen)
            ctx.last_screen = cur_screen
            ctx.step_count += 1

            # Layer 1: Global popup interception before task-specific state dispatch
            passthrough = self._get_passthrough(ctx)
            intercepted = intercept_global_popup(
                self.nav, screen, cur_screen=cur_screen, passthrough=passthrough
            )
            if intercepted.handled:
                ctx.consecutive_popups += 1
                if ctx.consecutive_popups >= self.max_consecutive_popups:
                    reason = (
                        f"全局弹窗连续拦截达到上限 {self.max_consecutive_popups} 次"
                        f" ({intercepted.action.detail if intercepted.action else 'unknown'})"
                    )
                    self._record_snapshot(screen, ctx, reason, cur_screen)
                    raise TaskFailedError(reason)
                self._throttle_loop(iter_start)
                continue
            ctx.consecutive_popups = 0

            if cur_screen == "loading":
                self.nav.log("INFO", f"[{self.task_id}] 检测到加载画面，等待加载完成...")
                ctx.unknown_streak = 0
                ctx.snapshot_saved_for_streak = False
                self.nav.sleep(0.8)
                continue

            # Layer 2: Task-specific state transition
            outcome = self.step_fn(ctx, screen, cur_screen)

            if outcome.status == StepStatus.DONE:
                if outcome.message:
                    self.nav.log("OK", outcome.message)
                return outcome.message

            if outcome.status in (StepStatus.CONTINUE, StepStatus.WAIT):
                ctx.unknown_streak = 0
                ctx.snapshot_saved_for_streak = False
                self._throttle_loop(iter_start)
                continue

            if outcome.status == StepStatus.UNEXPECTED:
                ctx.unknown_streak += 1
                reason = outcome.message or f"未检测到预期界面 (当前={cur_screen}, 阶段={ctx.phase})"
                self.nav.log(
                    "WARN",
                    f"[{self.task_id}] 阶段={ctx.phase} | 当前识别={cur_screen} | "
                    f"连续未命中={ctx.unknown_streak}/{self.unknown_snapshot_threshold} | {reason}",
                )
                if (
                    ctx.unknown_streak >= self.unknown_snapshot_threshold
                    and not ctx.snapshot_saved_for_streak
                ):
                    self._record_snapshot(screen, ctx, reason, cur_screen)
                    ctx.snapshot_saved_for_streak = True

                if (
                    self.max_unknown_before_fail is not None
                    and ctx.unknown_streak >= self.max_unknown_before_fail
                ):
                    raise TaskFailedError(
                        f"[{self.task_id}] 连续 {ctx.unknown_streak} 次未检测到预期界面: {reason}"
                    )
                if self.unknown_retry_delay > 0:
                    self.nav.sleep(self.unknown_retry_delay)
                continue

            if outcome.status == StepStatus.SKIP:
                reason = outcome.message or f"异常跳过 (阶段={ctx.phase}, 界面={cur_screen})"
                self._record_snapshot(screen, ctx, reason, cur_screen)
                raise TaskSkippedError(reason)

            if outcome.status == StepStatus.FAIL:
                reason = outcome.message or f"状态异常失败 (阶段={ctx.phase}, 界面={cur_screen})"
                self._record_snapshot(screen, ctx, reason, cur_screen)
                raise TaskFailedError(reason)

        # Timeout or max_steps reached
        timeout_reason = (
            f"[{self.task_id}] 任务执行超时/达到最大步数 "
            f"(steps={ctx.step_count}/{self.max_steps}, phase={ctx.phase}, last_screen={ctx.last_screen})"
        )
        if last_screen_img is None:
            try:
                last_screen_img = self.nav.screencap()
            except Exception:
                last_screen_img = None
        if last_screen_img is not None:
            self._record_snapshot(last_screen_img, ctx, timeout_reason, ctx.last_screen)
        raise TaskTimeoutError(timeout_reason)
