"""Computer-vision utilities: template matching, button state, Cafe symbols, Schedule grid."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    cv2.setNumThreads(2)
except Exception:
    pass

from .ocr import find_text, has_any_text, ocr_recognize
from .paths import get_app_dir, get_resource_dir

BASE_DIR = get_app_dir()
TEMPLATES_DIR = get_resource_dir() / "assets" / "templates"

ROI = Tuple[int, int, int, int]  # (x, y, w, h)

# Canonical 3x3 card coordinates on "全部日程" modal in 1920x1080
SCHEDULE_GRID_XS = [194, 710, 1226]
SCHEDULE_GRID_YS = [278, 505, 732]
SCHEDULE_CARD_W = 505
SCHEDULE_CARD_H = 212
SCHEDULE_PORTRAIT_XS = [28, 143, 258, 373]


@dataclass(frozen=True)
class MatchResult:
    found: bool
    score: float
    x: int = 0
    y: int = 0
    w: int = 0
    h: int = 0

    @property
    def cx(self) -> int:
        return self.x + self.w // 2

    @property
    def cy(self) -> int:
        return self.y + self.h // 2


@dataclass(frozen=True)
class CafeSymbol:
    x: int
    y: int
    w: int
    h: int
    score: float
    tap_x: int
    tap_y: int


@dataclass(frozen=True)
class ScheduleCardInfo:
    row: int
    col: int
    x: int
    y: int
    w: int
    h: int
    exists: bool
    done: bool
    locked: bool
    hearts: int

    @property
    def cx(self) -> int:
        return self.x + self.w // 2

    @property
    def cy(self) -> int:
        return self.y + self.h // 2

    @property
    def available(self) -> bool:
        return self.exists and not self.done and not self.locked


def load_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """Unicode-safe image reader."""
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, flags)
    if img is None:
        raise RuntimeError(f"Failed to decode image: {path}")
    return img


def save_image(path: Path, img: np.ndarray) -> None:
    """Unicode-safe PNG image writer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    buf.tofile(str(path))


@lru_cache(maxsize=128)
def get_template(name: str, grayscale: bool = False) -> np.ndarray:
    path = TEMPLATES_DIR / f"{name}.png"
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    return load_image(path, flag)


@lru_cache(maxsize=4)
def _get_schedule_heart_template() -> Tuple[np.ndarray, np.ndarray]:
    patch = get_template("schedule_heart_patch", grayscale=False)
    tmpl = patch[:, :, 2].astype(np.float32) - patch[:, :, 1].astype(np.float32)
    weight = np.ones_like(tmpl, dtype=np.float32)
    weight[8:28, 8:36] = 0.0
    return tmpl, weight


def match_template(
    screen: np.ndarray,
    template_name: str,
    roi: Optional[ROI] = None,
    threshold: float = 0.80,
) -> MatchResult:
    """Match a named 1080p template on the full screen or within an ROI."""
    tmpl = get_template(template_name, grayscale=False)
    th, tw = tmpl.shape[:2]

    ox, oy = 0, 0
    region = screen
    if roi is not None:
        rx, ry, rw, rh = roi
        rx = max(0, rx)
        ry = max(0, ry)
        region = screen[ry : ry + rh, rx : rx + rw]
        ox, oy = rx, ry

    if region.shape[0] < th or region.shape[1] < tw:
        return MatchResult(found=False, score=0.0)

    res = cv2.matchTemplate(region, tmpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    score = float(max_val)
    x = ox + int(max_loc[0])
    y = oy + int(max_loc[1])
    return MatchResult(
        found=score >= threshold,
        score=score,
        x=x,
        y=y,
        w=tw,
        h=th,
    )


def _color_ratio(screen: np.ndarray, roi: ROI, lower_hsv: Tuple[int, int, int], upper_hsv: Tuple[int, int, int]) -> float:
    x, y, w, h = roi
    crop = screen[y : y + h, x : x + w]
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_hsv, upper_hsv)
    return float(cv2.countNonZero(mask)) / float(crop.shape[0] * crop.shape[1])


def is_button_yellow(screen: np.ndarray, roi: ROI, min_ratio: float = 0.18) -> bool:
    """Check whether an active BA yellow button (e.g., 一键领取/开始制造) is enabled."""
    return _color_ratio(screen, roi, (18, 90, 150), (35, 255, 255)) >= min_ratio


def is_button_blue(screen: np.ndarray, roi: ROI, min_ratio: float = 0.18) -> bool:
    """Check whether an active BA cyan/blue button (e.g., 购买/开始快速战斗) is enabled."""
    return _color_ratio(screen, roi, (88, 70, 130), (115, 255, 255)) >= min_ratio


def detect_cafe_head_symbols(
    screen: np.ndarray,
    threshold: float = 0.58,
) -> List[CafeSymbol]:
    """Detect yellow 3-ray head symbols above pattable students in the Cafe."""
    base_mask = get_template("cafe_symbol_mask", grayscale=True)
    hsv = cv2.cvtColor(screen, cv2.COLOR_BGR2HSV)
    ym = cv2.inRange(hsv, (19, 120, 140), (32, 255, 255))

    # Exclude Cafe HUD elements (top bar, split bottom toolbar/HUD, left visit buttons)
    ym[:145, :] = 0
    ym[945:, :1180] = 0
    ym[865:, 1180:] = 0
    ym[:500, :165] = 0

    candidates: List[Tuple[int, int, int, int, float]] = []
    for scale in (0.92, 1.00, 1.08):
        if scale == 1.00:
            tmpl = base_mask
        else:
            nh = max(12, int(round(base_mask.shape[0] * scale)))
            nw = max(12, int(round(base_mask.shape[1] * scale)))
            tmpl = cv2.resize(base_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

        th, tw = tmpl.shape[:2]
        if ym.shape[0] < th or ym.shape[1] < tw:
            continue

        res = cv2.matchTemplate(ym, tmpl, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(res >= threshold)
        for py, px in zip(ys, xs):
            candidates.append((int(px), int(py), tw, th, float(res[py, px])))

    # Non-maximum suppression across scales
    candidates.sort(key=lambda item: item[4], reverse=True)
    results: List[CafeSymbol] = []
    for sx, sy, sw, sh, score in candidates:
        if any(abs(sx - existing.x) < 55 and abs(sy - existing.y) < 65 for existing in results):
            continue
        # Student head/body sits slightly below and to the right of the 3-ray symbol
        tap_x = max(180, min(1880, sx + sw + 10))
        tap_y = max(170, min(915, sy + int(sh * 0.72)))
        results.append(
            CafeSymbol(
                x=sx,
                y=sy,
                w=sw,
                h=sh,
                score=score,
                tap_x=tap_x,
                tap_y=tap_y,
            )
        )
    return results


def analyze_schedule_grid(screen: np.ndarray) -> List[ScheduleCardInfo]:
    """Analyze the 3x3 '全部日程' grid and count owned affection students per room."""
    tmpl, weight = _get_schedule_heart_template()
    hsv = cv2.cvtColor(screen, cv2.COLOR_BGR2HSV)
    cards: List[ScheduleCardInfo] = []

    for r, y in enumerate(SCHEDULE_GRID_YS):
        for c, x in enumerate(SCHEDULE_GRID_XS):
            card = screen[y : y + SCHEDULE_CARD_H, x : x + SCHEDULE_CARD_W]
            card_hsv = hsv[y : y + SCHEDULE_CARD_H, x : x + SCHEDULE_CARD_W]

            exists = float(np.std(card[15:95, 15:95])) > 15.0
            if not exists:
                cards.append(
                    ScheduleCardInfo(
                        row=r,
                        col=c,
                        x=x,
                        y=y,
                        w=SCHEDULE_CARD_W,
                        h=SCHEDULE_CARD_H,
                        exists=False,
                        done=False,
                        locked=False,
                        hearts=0,
                    )
                )
                continue

            # Locked room overlay is significantly darker across the header bar
            locked = float(np.mean(card_hsv[15:85, 110:450, 2])) < 115.0

            # Completed room has bright green checkmarks on portraits
            green_mask = cv2.inRange(card_hsv[105:205, 15:490], (35, 80, 120), (85, 255, 255))
            done = cv2.countNonZero(green_mask) > 80

            rg = card[:, :, 2].astype(np.float32) - card[:, :, 1].astype(np.float32)
            hearts = 0
            for sx in SCHEDULE_PORTRAIT_XS:
                if float(np.std(card_hsv[120:185, sx + 10 : sx + 95, 2])) < 8.0:
                    continue
                roi = rg[148:206, sx + 52 : sx + 116]
                res = cv2.matchTemplate(roi, tmpl, cv2.TM_CCOEFF_NORMED, mask=weight)
                _, max_val, _, _ = cv2.minMaxLoc(res)
                mv = float(max_val)

                # Bottom-left frame border helps separate owned pink borders under tap-ripple dimming
                strip = card[192:199, sx + 16 : sx + 46].astype(np.float32)
                rg_max = float((strip[:, :, 2] - strip[:, :, 1]).max())
                br_mean = float((strip[:, :, 0] - strip[:, :, 2]).mean())
                if mv >= 0.67 or (mv >= 0.60 and rg_max >= 30.0 and br_mean < 6.0):
                    hearts += 1

            cards.append(
                ScheduleCardInfo(
                    row=r,
                    col=c,
                    x=x,
                    y=y,
                    w=SCHEDULE_CARD_W,
                    h=SCHEDULE_CARD_H,
                    exists=True,
                    done=done,
                    locked=locked,
                    hearts=hearts,
                )
            )
    return cards


def _is_momotalk_header_bar(screen: np.ndarray) -> bool:
    """Detect the wide pink top header bar of the MomoTalk overlay."""
    crop = screen[145:205, 400:1500]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, (160, 60, 140), (179, 255, 255))
    mask2 = cv2.inRange(hsv, (0, 60, 140), (8, 255, 255))
    pink_px = int(cv2.countNonZero(mask1)) + int(cv2.countNonZero(mask2))
    return (float(pink_px) / float(crop.shape[0] * crop.shape[1])) > 0.65


def is_lobby(screen: np.ndarray) -> bool:
    """Return True when the main Lobby (not dimmed by Social or an overlay modal) is active."""
    if match_template(screen, "social_club_card", roi=(220, 420, 350, 180), threshold=0.78).found:
        return False
    if match_template(screen, "modal_schale_news", roi=(140, 100, 260, 110), threshold=0.78).found:
        return False
    if find_modal_close_x(screen, threshold=0.82).found:
        return False
    if _is_momotalk_header_bar(screen):
        return False
    bot_bar = screen[980:1060, 80:200]
    if bot_bar.size > 0:
        bot_v = float(np.mean(cv2.cvtColor(bot_bar, cv2.COLOR_BGR2HSV)[:, :, 2]))
        if bot_v < 95.0:
            return False
    return (
        match_template(screen, "lobby_campaign", roi=(1690, 860, 220, 100), threshold=0.78).found
        or match_template(screen, "lobby_nav_cafe", roi=(50, 920, 180, 150), threshold=0.78).found
    )


def find_modal_close_x(screen: np.ndarray, threshold: float = 0.80) -> MatchResult:
    """Locate the generic dark '×' close button in the top-right header of an open modal."""
    return match_template(screen, "modal_close_x", roi=(1100, 40, 810, 340), threshold=threshold)


def find_confirm_button(screen: np.ndarray, threshold: float = 0.82) -> MatchResult:
    """Locate a generic cyan '确认' button inside dialog/settlement modals."""
    return match_template(screen, "btn_confirm", roi=(380, 480, 1160, 500), threshold=threshold)


def find_skip_button(screen: np.ndarray, threshold: float = 0.82) -> MatchResult:
    """Locate a generic '跳过' / 'SKIP' button in sweep or story overlays."""
    center_match = match_template(screen, "btn_skip", roi=(400, 500, 1120, 480), threshold=threshold)
    corner_match = match_template(screen, "btn_skip", roi=(1480, 10, 430, 180), threshold=threshold)
    if corner_match.found and (not center_match.found or corner_match.score > center_match.score):
        return corner_match
    return center_match


def is_stage_info_open(screen: np.ndarray, threshold: float = 0.78) -> bool:
    """Return True when the stage info ('任务信息') modal is open.

    Normal-stage '任务信息' header sits higher (y~119) than Bounty/Scrimmage/Commission (y~175).
    """
    return match_template(screen, "modal_stage_info", roi=(790, 105, 340, 165), threshold=threshold).found


def has_subscreen_topbar(screen: np.ndarray) -> bool:
    """Check for FPS-free top-bar navigation landmarks (settings gear or round back arrow)."""
    return (
        match_template(screen, "btn_settings", roi=(1690, 0, 115, 95), threshold=0.78).found
        or match_template(screen, "btn_back", roi=(20, 0, 130, 115), threshold=0.78).found
    )


SCREEN_TO_TASK: Dict[str, str] = {
    "social": "club",
    "club": "club",
    "pvp": "pvp",
    "pvp_opp": "pvp",
    "pvp_formation": "pvp",
    "pvp_result": "pvp",
    "bounty": "bounty",
    "scrimmage": "scrimmage",
    "commission": "commission",
    "mission": "hard_sweep",
    "hard_sweep_modal": "hard_sweep",
    "crafting": "crafting",
    "quick_craft_modal": "crafting",
    "schedule": "schedule",
    "schedule_map": "schedule",
    "schedule_all": "schedule",
    "schedule_info": "schedule",
    "schedule_report": "schedule",
    "cafe": "cafe",
    "cafe_1": "cafe",
    "cafe_2": "cafe",
    "cafe_intro": "cafe",
    "cafe_earnings": "cafe",
    "cafe_invite": "cafe",
    "free_pack_modal": "free_pack",
    "mail": "mail",
    "tasks": "tasks_claim",
    "momotalk": "momotalk",
    "story_hub": "story",
    "story_main": "story",
    "story_mini": "story",
    "story_group": "story",
    "story_episodes": "story",
    "story_info": "story",
    "story_notice": "story",
}


def task_for_screen(screen_name: str) -> Optional[str]:
    """Return the task ID corresponding to an in-game screen/modal, or None."""
    return SCREEN_TO_TASK.get(screen_name)


def is_stage_list_open(screen: np.ndarray, threshold: float = 0.80) -> bool:
    """Return True when Bounty/Scrimmage/Commission stage list ('关卡列表') is visible."""
    return match_template(screen, "header_stage_list", roi=(1250, 120, 300, 100), threshold=threshold).found


HARD_SWEEP_ROW_YS = [460, 583, 706]


def detect_hard_sweep_unchecked_rows(screen: np.ndarray) -> List[int]:
    """Return Y coordinates of available, unchecked stage rows in '一键快速战斗' modal."""
    unchecked_ys: List[int] = []
    for y in HARD_SWEEP_ROW_YS:
        left_crop = screen[y - 40 : y + 40, 90:450]
        inner_crop = screen[y - 18 : y + 18, 1756:1798]
        outer_crop = screen[y - 28 : y + 28, 1742:1812]
        if left_crop.size == 0 or inner_crop.size == 0 or outer_crop.size == 0:
            continue
        if float(np.std(left_crop)) < 20.0:
            continue
        hsv = cv2.cvtColor(inner_crop, cv2.COLOR_BGR2HSV)
        blue_px = int(cv2.countNonZero(cv2.inRange(hsv, (85, 70, 120), (120, 255, 255))))
        inner_mean_v = float(np.mean(hsv[:, :, 2]))
        outer_std = float(np.std(outer_crop))
        if blue_px >= 120:
            continue
        if inner_mean_v < 140.0:
            continue
        if outer_std >= 6.0:
            unchecked_ys.append(y)
    return unchecked_ys


def _detect_quick_sweep_row_difficulty(screen: np.ndarray, row_y: int) -> str:
    """Detect row difficulty badge color inside '一键快速战斗': 'normal', 'hard', or 'unknown'."""
    sh, sw = screen.shape[:2]
    y1, y2 = row_y + 10, row_y + 42
    x1, x2 = 260, 390
    if y1 < 0 or y2 > sh or x2 > sw:
        return "unknown"
    badge = screen[y1:y2, x1:x2]
    if badge.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(badge, cv2.COLOR_BGR2HSV)
    red_px = int(
        cv2.countNonZero(cv2.inRange(hsv, (0, 90, 90), (18, 255, 255)))
        + cv2.countNonZero(cv2.inRange(hsv, (162, 90, 90), (180, 255, 255)))
    )
    navy_px = int(cv2.countNonZero(cv2.inRange(hsv, (95, 60, 40), (130, 255, 190))))
    if red_px >= 120 and red_px > navy_px:
        return "hard"
    if navy_px >= 120 and navy_px > red_px:
        return "normal"
    return "unknown"


def detect_quick_sweep_available_rows(
    screen: np.ndarray,
    difficulty: str = "any",
) -> List[Tuple[int, bool]]:
    """Return list of (row_y, is_checked) for all unlocked/available rows in '一键快速战斗'.

    When difficulty is 'normal' or 'hard', rows whose badge explicitly shows the opposite
    difficulty are filtered out (unstyled/unknown rows remain eligible for synthetic tests).
    """
    diff_filter = (difficulty or "any").strip().lower()
    rows: List[Tuple[int, bool]] = []
    for y in HARD_SWEEP_ROW_YS:
        left_crop = screen[y - 40 : y + 40, 90:450]
        inner_crop = screen[y - 18 : y + 18, 1756:1798]
        if left_crop.size == 0 or inner_crop.size == 0:
            continue
        if float(np.std(left_crop)) < 20.0:
            continue
        left_v = float(np.mean(cv2.cvtColor(left_crop, cv2.COLOR_BGR2HSV)[:, :, 2]))
        hsv = cv2.cvtColor(inner_crop, cv2.COLOR_BGR2HSV)
        inner_v = float(np.mean(hsv[:, :, 2]))
        # Locked/uncleared rows are dimmed (left_v ~ 69, inner_v ~ 74); available rows are bright (>=140)
        if inner_v < 140.0 or left_v < 120.0:
            continue
        if diff_filter in ("normal", "hard"):
            row_diff = _detect_quick_sweep_row_difficulty(screen, y)
            if row_diff in ("normal", "hard") and row_diff != diff_filter:
                continue
        blue_px = int(cv2.countNonZero(cv2.inRange(hsv, (85, 70, 120), (120, 255, 255))))
        rows.append((y, blue_px >= 120))
    return rows


_QUICK_SWEEP_COUNT_RE = re.compile(r"^\d{1,3}$")
_QUICK_SWEEP_AP_PREVIEW_RE = re.compile(r"(\d{1,4})\s*[→\-–>]+\s*(\d{1,4})")


def read_quick_sweep_count(screen: np.ndarray) -> Optional[int]:
    """Read the sweep count number box '(935, 850, 155, 76)' at the bottom of '一键快速战斗'.

    First checks raw ROI OCR (fast when cached/mocked); if empty, crops tightly inside
    the slanted parallelogram dark-slate inner core '(968..1058, 864..914)', scrubs any
    bright outer border pixels connected to left/right edges so they cannot invert into
    spurious vertical strokes ('21'/'24'), then inverts, upscales, and pads for OCR.
    """
    if screen is None or screen.size == 0:
        return None
    boxes = ocr_recognize(screen, roi=(935, 850, 155, 76), min_score=0.45)
    for b in boxes:
        if _QUICK_SWEEP_COUNT_RE.match(b.text):
            return int(b.text)
    if screen.shape[0] >= 914 and screen.shape[1] >= 1058:
        crop = screen[864:914, 968:1058]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).copy()
        # Estimate dark-slate background from top & bottom rows inside the box
        dark_samples = np.concatenate([gray[0:5, :].ravel(), gray[-5:, :].ravel()])
        dark_bg = int(np.median(dark_samples[dark_samples < 150])) if np.any(dark_samples < 150) else 80
        # Remove bright outer parallelogram frame pixels connected to left/right 10px margins
        h, w = gray.shape
        bright = (gray > 165).astype(np.uint8)
        num_labels, labels = cv2.connectedComponents(bright)
        for lbl in range(1, num_labels):
            mask = labels == lbl
            ys, xs = np.where(mask)
            if xs.size == 0:
                continue
            touches_edge = int(xs.min()) <= 9 or int(xs.max()) >= (w - 10)
            if touches_edge:
                gray[mask] = dark_bg
        inv = 255 - gray
        up = cv2.resize(inv, (0, 0), fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        bg_val = int(np.median(up[0:10, :]))
        pad = cv2.cvtColor(
            cv2.copyMakeBorder(up, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=bg_val),
            cv2.COLOR_GRAY2BGR,
        )
        inv_boxes = ocr_recognize(pad, min_score=0.35)
        for b in inv_boxes:
            if _QUICK_SWEEP_COUNT_RE.match(b.text):
                return int(b.text)
    return None


def read_quick_sweep_ap_preview(screen: np.ndarray) -> Optional[Tuple[int, int]]:
    """Parse AP cost preview pill above '一键快速战斗' button, e.g. '227→217' -> (227, 217)."""
    if screen is None or screen.size == 0:
        return None
    boxes = ocr_recognize(screen, roi=(1600, 790, 270, 65), min_score=0.40)
    for b in boxes:
        m = _QUICK_SWEEP_AP_PREVIEW_RE.search(b.raw_text)
        if m:
            before_ap, after_ap = int(m.group(1)), int(m.group(2))
            if before_ap >= after_ap >= 0:
                return before_ap, after_ap
    return None


def is_backpack_open(screen: np.ndarray) -> bool:
    """Return True when the Backpack ('道具' or '装备') screen is active."""
    if screen is None or screen.size == 0:
        return False
    boxes = ocr_recognize(screen, roi=(70, 0, 320, 100), min_score=0.50)
    return has_any_text(boxes, ("道具", "装备"), exact=True)


def is_register_target_open(screen: np.ndarray) -> bool:
    """Return True when the '目标选择' modal is active."""
    if screen is None or screen.size == 0:
        return False
    return has_any_text(ocr_recognize(screen, roi=(760, 100, 400, 100), min_score=0.50), ("目标选择",))


def is_display_settings_open(screen: np.ndarray) -> bool:
    """Return True when the '显示设置' filter modal is active."""
    if screen is None or screen.size == 0:
        return False
    return has_any_text(ocr_recognize(screen, roi=(760, 80, 400, 100), min_score=0.50), ("显示设置",))


def detect_screen_by_ocr(screen: np.ndarray) -> str:
    """Fallback screen classifier using Chinese/English OCR when templates miss."""
    boxes = ocr_recognize(screen, min_score=0.55)
    if not boxes:
        return "unknown"

    # 0. Loading overlay
    if has_any_text(boxes, ("正在加载中", "加载中", "NOWLOADING", "LOADING"), roi=(1100, 880, 820, 200)):
        return "loading"

    # 1. Battle result screen (e.g. '完成战斗' or PvP '失败/胜利 + 战斗时间 + 确认')
    if has_any_text(boxes, ("完成战斗", "战斗胜利", "战斗失败", "战斗结果"), roi=(40, 0, 720, 190)):
        return "battle_result"
    if has_any_text(boxes, ("战斗时间",), roi=(500, 400, 920, 400)) and has_any_text(
        boxes, ("确认", "确定"), roi=(600, 860, 720, 200), exact=True
    ):
        return "battle_result"

    # 1b. Post-defeat gameplay tip banner ('提示!' at top-left of center panel)
    if has_any_text(boxes, ("提示!", "提示！"), roi=(340, 100, 380, 160)) and has_any_text(
        boxes, ("确认", "确定"), roi=(600, 860, 720, 200), exact=True
    ):
        return "battle_tip"

    # 2. Top-layer sweep completion & reward/bond-up banners
    if has_any_text(boxes, ("快速战斗完成",), roi=(420, 70, 1080, 240)):
        return "sweep_done"
    if has_any_text(boxes, ("获得奖励", "奖励获取"), roi=(700, 140, 520, 180)):
        return "reward"
    if has_any_text(boxes, ("好感等级提升", "羁绊等级提升")):
        return "bond_up"

    # 3. Modal titles in center-top header region (top-most overlays before underlying modals)
    if has_any_text(boxes, ("是否跳过该故事",), roi=(550, 560, 820, 200)) or (
        has_any_text(boxes, ("概要",), roi=(820, 160, 280, 100))
        and has_any_text(boxes, ("取消",), roi=(600, 720, 340, 140), exact=True)
        and has_any_text(boxes, ("确认",), roi=(980, 720, 340, 140), exact=True)
    ):
        return "story_skip_confirm"
    if has_any_text(boxes, ("自动",), roi=(1500, 10, 220, 100), exact=True) and has_any_text(
        boxes, ("菜单",), roi=(1700, 10, 220, 100), exact=True
    ):
        return "story_play"
    if (
        has_any_text(boxes, ("桃信",), roi=(220, 140, 260, 80))
        and (
            has_any_text(boxes, ("未读信息", "成员("), roi=(300, 220, 380, 100))
            or has_any_text(boxes, ("好感故事", "请选择成员", "回复"), roi=(1020, 220, 700, 720))
        )
    ) or has_any_text(boxes, ("未读信息",), roi=(300, 220, 380, 100)) or has_any_text(
        boxes, ("好感故事奖励",), roi=(1050, 560, 620, 130)
    ):
        return "momotalk"
    if has_any_text(boxes, ("剧情信息",), roi=(760, 180, 400, 110)) and has_any_text(
        boxes, ("进入剧情",), roi=(740, 700, 440, 140)
    ):
        return "story_info"
    if has_any_text(boxes, ("注意",), roi=(760, 100, 400, 120), exact=True) and has_any_text(
        boxes, ("故事剧情", "先进行主线故事", "本内容包含"), roi=(440, 200, 1040, 420)
    ):
        return "story_notice"
    if has_any_text(boxes, ("沙勒新闻",), roi=(120, 90, 320, 130)):
        return "notice"
    modal_roi: ROI = (420, 70, 1080, 240)
    center_notice_roi: ROI = (680, 100, 560, 210)
    if has_any_text(
        boxes,
        (
            "通知",
            "提示",
            "公告",
            "快速战斗内容",
            "购买悬赏通缉挑战券",
            "购买学院交流会挑战券",
            "购买战术对抗赛挑战券",
            "购买挑战券",
            "购买体力",
            "购买AP",
            "恢复体力",
        ),
        roi=center_notice_roi,
    ):
        return "notice"
    modal_map = [
        ("cafe_intro", ("说明",)),
        ("free_pack_modal", ("购买青辉石",)),
        ("pvp_opp", ("对战对手",)),
        ("hard_sweep_modal", ("一键快速战斗",)),
        ("quick_craft_modal", ("快速制造",)),
        ("schedule_report", ("日程报告",)),
        ("schedule_info", ("日程信息",)),
        ("schedule_all", ("全部日程",)),
        ("cafe_earnings", ("咖啡厅收益",)),
        ("cafe_invite", ("桃信邀请",)),
        ("register_target_modal", ("目标选择",)),
        ("display_settings_modal", ("显示设置",)),
        ("stage_info", ("任务信息",)),
    ]
    for screen_name, kws in modal_map:
        if has_any_text(boxes, kws, roi=modal_roi):
            return screen_name

    # 4. PvP formation screen
    if has_any_text(boxes, ("跳过对抗赛",), roi=(1520, 820, 400, 260)) or (
        has_any_text(boxes, ("攻击编组",), roi=(40, 0, 480, 140))
        and has_any_text(boxes, ("出击",), roi=(1520, 820, 400, 260))
    ):
        return "pvp_formation"

    # 5. Social overlay vs Lobby bottom bar
    if has_any_text(boxes, ("小组",), roi=(180, 340, 520, 360)) and has_any_text(
        boxes, ("好友",), roi=(180, 340, 520, 360)
    ):
        return "social"

    lobby_hits = sum(
        1
        for kw in ("咖啡厅", "日程", "社交", "制造", "业务区")
        if has_any_text(boxes, (kw,), roi=(0, 820, 1920, 260))
    )
    if lobby_hits >= 2:
        return "lobby"

    # 6. Top-left sub-screen headers
    header_roi: ROI = (70, 0, 480, 120)
    if has_any_text(boxes, ("业务区",), roi=header_roi):
        return "campaign"
    if has_any_text(boxes, ("战术对抗赛",), roi=header_roi):
        return "pvp"
    if has_any_text(boxes, ("悬赏通缉",), roi=header_roi):
        return "bounty"
    if has_any_text(boxes, ("学院交流会",), roi=header_roi):
        return "scrimmage"
    if has_any_text(boxes, ("特别委托", "特殊委托"), roi=header_roi):
        return "commission"
    if has_any_text(boxes, ("工作任务",), roi=header_roi):
        return "tasks"
    if find_text(boxes, ("任务",), roi=header_roi, exact=True) is not None:
        return "mission"
    if has_any_text(boxes, ("制造",), roi=header_roi):
        return "crafting"
    if has_any_text(boxes, ("日程",), roi=header_roi):
        if has_any_text(boxes, ("全部日程",), roi=(1400, 880, 520, 200)):
            return "schedule_map"
        return "schedule"
    if has_any_text(boxes, ("咖啡厅",), roi=header_roi):
        if has_any_text(boxes, ("2号店", "前往2号店"), roi=(120, 90, 300, 140)):
            return "cafe_1"
        if has_any_text(boxes, ("1号店", "前往1号店"), roi=(120, 90, 300, 140)):
            return "cafe_2"
        return "cafe"
    if has_any_text(boxes, ("邮箱",), roi=header_roi):
        return "mail"
    if has_any_text(boxes, ("道具", "装备"), roi=header_roi, exact=True):
        return "backpack"
    if has_any_text(boxes, ("小组",), roi=header_roi):
        return "club"
    if has_any_text(boxes, ("选择剧情",), roi=header_roi):
        return "story_episodes"
    if has_any_text(boxes, ("小故事",), roi=header_roi):
        return "story_mini"
    if has_any_text(boxes, ("社团故事",), roi=header_roi):
        return "story_group"
    if has_any_text(boxes, ("故事",), roi=header_roi):
        if has_any_text(boxes, ("小故事",), roi=(950, 480, 450, 200)) and has_any_text(
            boxes, ("社团故事",), roi=(1380, 480, 450, 200)
        ):
            return "story_hub"
        return "story_main"

    return "unknown"


def detect_current_screen(screen: np.ndarray, use_ocr: bool = True) -> str:
    """Identify the current major game screen or active mid-task modal."""
    # 1. Specific open modals & mid-task battle/formation screens take priority over dimmed headers.
    # Top-most confirmation/settlement overlays MUST be checked before underlying dimmed modals.
    modal_checks = [
        ("reward", "banner_reward", (680, 165, 560, 160), 0.78),
        ("bond_up", "banner_bond_up", (660, 850, 600, 150), 0.75),
        ("notice", "modal_schale_news", (140, 100, 260, 110), 0.78),
        ("notice", "modal_notice", (820, 180, 280, 120), 0.78),
        ("sweep_done", "modal_sweep_done", (760, 90, 400, 120), 0.78),
        ("cafe_intro", "modal_cafe_intro", (830, 220, 260, 110), 0.78),
        ("free_pack_modal", "modal_pyroxene", (760, 100, 400, 110), 0.78),
        ("pvp_opp", "modal_pvp_opp", (790, 90, 340, 110), 0.78),
        ("pvp_result", "pvp_result_confirm", (780, 730, 360, 150), 0.78),
        ("pvp_formation", "pvp_skip_unchecked", (1620, 860, 290, 100), 0.78),
        ("pvp_formation", "pvp_skip_checked", (1620, 860, 290, 100), 0.78),
        ("hard_sweep_modal", "modal_quick_sweep", (760, 90, 400, 100), 0.78),
        ("quick_craft_modal", "modal_quick_craft", (800, 90, 320, 100), 0.78),
        ("schedule_report", "modal_schedule_report", (800, 130, 320, 120), 0.78),
        ("schedule_info", "modal_schedule_info", (800, 100, 320, 110), 0.78),
        ("schedule_all", "modal_all_schedules", (800, 100, 320, 110), 0.78),
        ("cafe_earnings", "modal_cafe_earnings", (700, 160, 520, 120), 0.78),
        ("cafe_invite", "modal_cafe_invite", (550, 100, 300, 100), 0.78),
    ]
    for screen_name, tmpl_name, roi, thr in modal_checks:
        if match_template(screen, tmpl_name, roi=roi, threshold=thr).found:
            return screen_name

    # 2. Social overlay vs Lobby
    if match_template(screen, "social_club_card", roi=(220, 420, 350, 180), threshold=0.78).found:
        return "social"
    if is_lobby(screen):
        return "lobby"

    # 3. Sub-screen headers
    checks = [
        ("club", "header_club", (90, 0, 260, 100)),
        ("campaign", "header_campaign", (90, 0, 260, 100)),
        ("pvp", "header_pvp", (90, 0, 320, 100)),
        ("bounty", "header_bounty", (90, 0, 300, 100)),
        ("scrimmage", "header_scrimmage", (90, 0, 320, 100)),
        ("commission", "header_commission", (90, 0, 300, 100)),
        ("mission", "header_mission", (90, 0, 300, 100)),
        ("crafting", "header_crafting", (90, 0, 300, 100)),
        ("schedule_map", "header_schedule_map", (90, 0, 300, 100)),
        ("schedule", "header_schedule", (90, 0, 220, 100)),
        ("mail", "header_mail", (90, 0, 240, 100)),
        ("tasks", "header_tasks", (90, 0, 300, 100)),
    ]
    for screen_name, tmpl_name, roi in checks:
        if match_template(screen, tmpl_name, roi=roi, threshold=0.80).found:
            if screen_name == "schedule_map" and use_ocr and find_modal_close_x(screen, threshold=0.80).found:
                modal_boxes = ocr_recognize(screen, roi=(760, 100, 400, 120), min_score=0.55)
                if has_any_text(modal_boxes, ("全部日程",)):
                    return "schedule_all"
                if has_any_text(modal_boxes, ("日程信息",)):
                    return "schedule_info"
                if has_any_text(modal_boxes, ("日程报告",)):
                    return "schedule_report"
            if screen_name == "crafting" and use_ocr and find_modal_close_x(screen, threshold=0.78).found:
                modal_boxes = ocr_recognize(screen, roi=(740, 90, 440, 130), min_score=0.55)
                if has_any_text(modal_boxes, ("快速制造",)):
                    return "quick_craft_modal"
            if screen_name == "mission" and use_ocr and find_modal_close_x(screen, threshold=0.78).found:
                modal_boxes = ocr_recognize(screen, roi=(740, 80, 440, 120), min_score=0.50)
                if has_any_text(modal_boxes, ("显示设置",)):
                    return "display_settings_modal"
                if has_any_text(modal_boxes, ("目标选择",)):
                    return "register_target_modal"
                if has_any_text(modal_boxes, ("一键快速战斗",)):
                    return "hard_sweep_modal"
            return screen_name

    if match_template(screen, "header_cafe", roi=(90, 0, 420, 100), threshold=0.80).found:
        m1 = match_template(screen, "cafe_goto_1", roi=(175, 115, 145, 80), threshold=0.78)
        m2 = match_template(screen, "cafe_goto_2", roi=(175, 115, 145, 80), threshold=0.78)
        if m1.found and (not m2.found or m1.score > m2.score):
            return "cafe_2"
        if m2.found:
            return "cafe_1"
        return "cafe"

    if is_stage_info_open(screen, threshold=0.78):
        return "stage_info"

    if use_ocr:
        return detect_screen_by_ocr(screen)

    return "unknown"


# --- Normal Mission (普通关) lightweight vision helpers calibrated at 1920x1080 ---

_MISSION_AREA_RE = re.compile(r"第\s*(\d{1,2})\s*任务")
_MISSION_STAGE_RE = re.compile(r"(\d{1,2})\s*[-–—－]\s*(\d{1,2})")
_AP_RATIO_RE = re.compile(r"(\d{1,4})\s*/\s*(\d{2,4})")


def detect_mission_difficulty(screen: np.ndarray) -> str:
    """Detect active difficulty tab on '选择地点' screen: 'normal', 'hard', or 'unknown'.

    Uses fast HSV color stats calibrated on MuMu 12 1080p:
    - Normal active: left tab dark slate-blue (S ~ 121, V ~ 104), right tab white (S ~ 12, V ~ 244).
    - Hard active: left tab white (S ~ 12, V ~ 244), right tab crimson red (S ~ 175, V ~ 202).
    """
    if screen is None or screen.size == 0 or screen.shape[0] < 270 or screen.shape[1] < 1800:
        return "unknown"
    normal_crop = screen[205:260, 1020:1380]
    hard_crop = screen[205:260, 1420:1780]
    n_hsv = cv2.cvtColor(normal_crop, cv2.COLOR_BGR2HSV)
    h_hsv = cv2.cvtColor(hard_crop, cv2.COLOR_BGR2HSV)
    n_s, n_v = float(np.mean(n_hsv[:, :, 1])), float(np.mean(n_hsv[:, :, 2]))
    h_s, h_v = float(np.mean(h_hsv[:, :, 1])), float(np.mean(h_hsv[:, :, 2]))

    if n_s >= 50.0 and n_v <= 170.0 and h_v >= 190.0 and h_s <= 50.0:
        return "normal"
    if h_s >= 80.0 and n_v >= 190.0 and n_s <= 50.0:
        return "hard"
    return "unknown"


def detect_mission_area_arrows(screen: np.ndarray) -> Tuple[bool, bool]:
    """Return (has_left_arrow, has_right_arrow) on '选择地点' screen."""
    if screen is None or screen.size == 0 or screen.shape[0] < 610 or screen.shape[1] < 1900:
        return False, False
    hsv = cv2.cvtColor(screen, cv2.COLOR_BGR2HSV)
    left_crop = hsv[480:600, 25:100]
    right_crop = hsv[480:600, 1820:1895]
    left_px = int(cv2.countNonZero(cv2.inRange(left_crop, (95, 70, 50), (130, 255, 185))))
    right_px = int(cv2.countNonZero(cv2.inRange(right_crop, (95, 70, 50), (130, 255, 185))))
    return left_px >= 250, right_px >= 250


def read_mission_area_number(screen: np.ndarray) -> Optional[int]:
    """Parse current mission area number from the left header card via small-ROI OCR."""
    if screen is None or screen.size == 0:
        return None
    boxes = ocr_recognize(screen, roi=(150, 200, 340, 130), min_score=0.45)
    for b in boxes:
        m = _MISSION_AREA_RE.search(b.text)
        if m:
            num = int(m.group(1))
            if 1 <= num <= 99:
                return num
    # Fallback: standalone 1-2 digit box under '区域' badge (x~214, y~289)
    for b in boxes:
        if 170 <= b.cx <= 265 and 265 <= b.cy <= 325 and b.text.isdigit():
            num = int(b.text)
            if 1 <= num <= 99:
                return num
    return None


def detect_visible_normal_stages(screen: np.ndarray) -> List[Tuple[int, int, int]]:
    """Parse visible stage rows on the right list of '选择地点' (normal tab).

    Returns sorted list of (area, stage_num, row_center_y) for fully tappable rows.
    """
    if screen is None or screen.size == 0:
        return []
    boxes = ocr_recognize(screen, roi=(1000, 275, 165, 680), min_score=0.45)
    rows: Dict[Tuple[int, int], int] = {}
    for b in boxes:
        m = _MISSION_STAGE_RE.search(b.text)
        if not m:
            continue
        area = int(m.group(1))
        st = int(m.group(2))
        if not (1 <= area <= 99 and 1 <= st <= 10):
            continue
        # Ensure the row's '入场' button (center ~ b.cy + 16) is cleanly inside list viewport
        if 325 <= b.cy <= 890:
            rows[(area, st)] = b.cy
    return sorted(((a, s, y) for (a, s), y in rows.items()), key=lambda t: t[1])


def read_current_ap(screen: np.ndarray) -> Optional[Tuple[int, int]]:
    """Parse top-bar AP counter '(current, max)' via small-ROI OCR."""
    if screen is None or screen.size == 0:
        return None
    boxes = ocr_recognize(screen, roi=(740, 0, 270, 75), min_score=0.45)
    for b in boxes:
        m = _AP_RATIO_RE.search(b.text)
        if m:
            cur_ap = int(m.group(1))
            max_ap = int(m.group(2))
            if max_ap >= 30 and cur_ap <= 9999:
                return cur_ap, max_ap
    return None
