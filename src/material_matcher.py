"""Multi-feature material template matching for Blue Archive normal stage drops.

Calibrated against 1920x1080 CN Official '任务信息' and '快速战斗完成' screenshots:
- Each blueprint slot card is ~110x96 px, spaced every 105 px starting at (210, 821).
- All T-tier blueprints share nearly identical white parallelogram borders and blue
  schematic backgrounds, so matching focuses on the inner equipment photo region and
  combines BGR normalized cross-correlation, foreground silhouette IoU, foreground
  color MAE similarity, and foreground-masked HSV 2D histogram correlation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .ocr import ocr_recognize

# Calibrated 1080p geometry of '可获得奖励' row inside '任务信息' modal
STAGE_INFO_SLOT_START_X = 210
STAGE_INFO_SLOT_Y = 821
STAGE_INFO_SLOT_STEP_X = 105
STAGE_INFO_SLOT_W = 110
STAGE_INFO_SLOT_H = 96
STAGE_INFO_MAX_SLOTS = 8
# Right-side limit of the left reward panel inside '任务信息'
STAGE_INFO_PANEL_MAX_X = 1060

# Inner equipment photo crop inside a canonical 110x96 blueprint card (y1:y2, x1:x2)
CANONICAL_ICON_SLICE = (16, 58, 28, 78)  # height=42, width=50
SLOT_SEARCH_SLICE = (8, 68, 18, 90)      # slightly padded window for shift tolerance

# Calibrated 1080p geometry of '快速战斗完成' reward grid (first card top-left)
SWEEP_DONE_GRID_START_X = 562
SWEEP_DONE_GRID_START_Y = 330
SWEEP_DONE_GRID_STEP_X = 105
SWEEP_DONE_GRID_STEP_Y = 112
SWEEP_DONE_SLOT_W = 110
SWEEP_DONE_SLOT_H = 104
SWEEP_DONE_MAX_COLS = 8
SWEEP_DONE_MAX_ROWS = 2

# Calibrated 1080p geometry of '目标选择' (Register Target) 6x3 equipment grid
REGISTER_GRID_START_X = 877
REGISTER_GRID_START_Y = 328
REGISTER_GRID_STEP_X = 156
REGISTER_GRID_STEP_Y = 148
REGISTER_GRID_SLOT_W = 150
REGISTER_GRID_SLOT_H = 134
REGISTER_GRID_COLS = 6
REGISTER_GRID_ROWS = 3

_QTY_RE = re.compile(r"[xX×*]?\s*(\d{1,4})")
_TIER_BADGE_RE = re.compile(r"[Tt]\s*(10|[1-9])(?!\d)")


@dataclass(frozen=True)
class DropSlot:
    """One extracted reward card slot from the '任务信息' modal."""

    index: int
    x: int
    y: int
    w: int
    h: int
    is_primary: bool
    image: np.ndarray


@dataclass(frozen=True)
class MaterialMatch:
    """Result of matching a target material screenshot against drop slots."""

    found: bool
    score: float
    bgr_score: float
    hsv_score: float
    slot_index: int
    is_primary: bool
    x: int
    y: int
    w: int
    h: int
    iou_score: float = 0.0
    mae_score: float = 0.0


@dataclass(frozen=True)
class SweepDropItem:
    """One matched target material card on the '快速战斗完成' settlement screen."""

    x: int
    y: int
    w: int
    h: int
    count: int
    match_score: float


def _is_non_empty_slot(crop: np.ndarray, bg_bgr: Optional[np.ndarray] = None) -> bool:
    """Return True if a slot region actually contains a reward card (not blank panel)."""
    if crop is None or crop.size == 0 or crop.shape[0] < 40 or crop.shape[1] < 40:
        return False
    # Inner area excludes outer rounded corners
    inner = crop[10 : crop.shape[0] - 10, 12 : crop.shape[1] - 12]
    if inner.size == 0:
        return False
    std_val = float(np.std(inner))
    if std_val < 16.0:
        return False
    if bg_bgr is not None:
        diff = float(np.mean(np.max(np.abs(inner.astype(np.float32) - bg_bgr), axis=2)))
        if diff < 12.0:
            return False
    # Check that there is meaningful dark/saturated content inside (icon or blueprint)
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    rich_px = int(np.sum((hsv[:, :, 1] >= 45) | (hsv[:, :, 2] < 175)))
    return rich_px >= 120


def extract_stage_info_drop_slots(screen: np.ndarray) -> List[DropSlot]:
    """Extract all visible reward blueprint slots from an open '任务信息' screen.

    On CN Official normal stages, slot 0 is the primary equipment blueprint drop
    and slots 1..N are secondary blueprint drops.
    """
    if screen is None or screen.size == 0:
        return []
    sh, sw = screen.shape[:2]
    if sh < STAGE_INFO_SLOT_Y + STAGE_INFO_SLOT_H or sw < STAGE_INFO_SLOT_START_X + STAGE_INFO_SLOT_W:
        return []

    # Sample background panel color to the right of slots (clean cream/white surface)
    bg_patch = screen[840:900, min(sw - 10, 680) : min(sw, 900)]
    bg_bgr = np.median(bg_patch, axis=(0, 1)).astype(np.float32) if bg_patch.size > 0 else None

    slots: List[DropSlot] = []
    for idx in range(STAGE_INFO_MAX_SLOTS):
        sx = STAGE_INFO_SLOT_START_X + idx * STAGE_INFO_SLOT_STEP_X
        if sx + STAGE_INFO_SLOT_W > min(sw, STAGE_INFO_PANEL_MAX_X):
            break
        crop = screen[
            STAGE_INFO_SLOT_Y : STAGE_INFO_SLOT_Y + STAGE_INFO_SLOT_H,
            sx : sx + STAGE_INFO_SLOT_W,
        ]
        if not _is_non_empty_slot(crop, bg_bgr=bg_bgr):
            break
        slots.append(
            DropSlot(
                index=idx,
                x=sx,
                y=STAGE_INFO_SLOT_Y,
                w=STAGE_INFO_SLOT_W,
                h=STAGE_INFO_SLOT_H,
                is_primary=(idx == 0),
                image=crop.copy(),
            )
        )
    return slots


def prepare_material_template(img: np.ndarray) -> np.ndarray:
    """Normalize an imported or cropped material screenshot to 3-channel BGR.

    - Converts BGRA (compositing alpha over white) and grayscale images to BGR.
    - Trims extreme uniform white/solid outer padding when the crop is large.
    """
    if img is None or img.size == 0:
        raise ValueError("材料图片为空")

    out = img
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    elif out.ndim == 3 and out.shape[2] == 4:
        alpha = (out[:, :, 3:4].astype(np.float32)) / 255.0
        white = np.full_like(out[:, :, :3], 255, dtype=np.float32)
        blended = out[:, :, :3].astype(np.float32) * alpha + white * (1.0 - alpha)
        out = np.clip(blended, 0, 255).astype(np.uint8)
    elif out.ndim == 3 and out.shape[2] > 3:
        out = out[:, :, :3]

    # Trim extreme uniform border only if significantly larger than a single card
    h, w = out.shape[:2]
    if h >= 130 or w >= 145:
        border_px = np.concatenate(
            [out[0, :, :], out[-1, :, :], out[:, 0, :], out[:, -1, :]], axis=0
        )
        bg = np.median(border_px, axis=0)
        diff = np.max(np.abs(out.astype(np.float32) - bg), axis=2)
        ys, xs = np.where(diff > 18)
        if len(xs) >= 100 and len(ys) >= 100:
            x1, x2 = max(0, int(xs.min()) - 2), min(w, int(xs.max()) + 3)
            y1, y2 = max(0, int(ys.min()) - 2), min(h, int(ys.max()) + 3)
            if (x2 - x1) >= 24 and (y2 - y1) >= 24:
                out = out[y1:y2, x1:x2]

    return np.ascontiguousarray(out)


def _is_full_card_template(tmpl: np.ndarray) -> bool:
    """Heuristic: True when template looks like a full ~110x96 / ~150x134 / ~162x148 card."""
    th, tw = tmpl.shape[:2]
    return tw >= 88 and th >= 74 and (0.85 <= (tw / max(1, th)) <= 1.45)


def is_blueprint_card(card: np.ndarray) -> bool:
    """Return True when card carries the blue schematic background of an equipment blueprint.

    Calibrated on CN Official 1080p:
    - Equipment blueprint cards: blue_frac = 0.163..0.190
    - Hexagonal '神名文字' Eleph portraits: blue_frac = 0.000..0.012
    """
    if card is None or card.size == 0:
        return False
    hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (95, 80, 110), (125, 255, 255))
    frac = float(cv2.countNonZero(mask)) / float(max(1, card.shape[0] * card.shape[1]))
    return frac >= 0.08


def _inner_hex_face_crop(card: np.ndarray) -> np.ndarray:
    """Locate the purple/pink hexagonal Eleph border and crop the tight inner face box."""
    ch, cw = card.shape[:2]
    hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)
    pm = cv2.inRange(hsv, (125, 35, 110), (168, 255, 255))
    ys, xs = np.where(pm > 0)
    if len(xs) >= 150:
        cx, cy = int(np.median(xs)), int(np.median(ys))
        hw, hh = int(cw * 0.23), int(ch * 0.24)
        x1, y1 = max(0, cx - hw), max(0, cy - hh)
        x2, y2 = min(cw, cx + hw), min(ch, cy + hh)
        if (x2 - x1) >= 24 and (y2 - y1) >= 24:
            return card[y1:y2, x1:x2]
    return card[int(ch * 0.24) : int(ch * 0.70), int(cw * 0.26) : int(cw * 0.74)]


def _match_non_blueprint_card(
    slot_img: np.ndarray,
    tmpl: np.ndarray,
    threshold: float,
) -> Tuple[bool, float, float, float, float, float]:
    """Match hexagonal '神名文字' Eleph portraits (or other non-blueprint cards) cross-screen.

    Combines joint NCC + SQDIFF localization with CIE-Lab perceptual color similarity so
    skin tone, hair shade, and eye color cleanly distinguish students sharing identical
    purple hexagonal frames (17x17 cross max = 0.707, 40x17 cross max = 0.761).
    """
    if is_blueprint_card(slot_img):
        return False, 0.0, 0.0, 0.0, 0.0, 0.0
    th_ref, tw_ref = tmpl.shape[:2]
    sh, sw = slot_img.shape[:2]
    if abs(sw - tw_ref) > 6 or abs(sh - th_ref) > 6:
        norm_slot = cv2.resize(
            slot_img,
            (tw_ref, th_ref),
            interpolation=cv2.INTER_AREA if sw > tw_ref else cv2.INTER_CUBIC,
        )
    else:
        norm_slot = slot_img

    ic_t = _inner_hex_face_crop(tmpl)
    ih, iw = ic_t.shape[:2]
    srch = norm_slot[
        int(th_ref * 0.08) : int(th_ref * 0.88),
        int(tw_ref * 0.12) : int(tw_ref * 0.88),
    ]

    best_score = -1.0
    best_tuple = (0.0, 0.0, 0.0, 0.0)
    for scale in (0.90, 0.96, 1.0, 1.06):
        nw = max(20, int(round(iw * scale)))
        nh = max(20, int(round(ih * scale)))
        if srch.shape[0] < nh or srch.shape[1] < nw:
            continue
        scaled = (
            ic_t
            if abs(scale - 1.0) < 1e-3
            else cv2.resize(
                ic_t,
                (nw, nh),
                interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
            )
        )
        r_ncc = np.nan_to_num(
            cv2.matchTemplate(srch, scaled, cv2.TM_CCOEFF_NORMED),
            nan=-1.0,
            posinf=-1.0,
            neginf=-1.0,
        )
        r_sq = np.nan_to_num(
            cv2.matchTemplate(srch, scaled, cv2.TM_SQDIFF_NORMED),
            nan=1.0,
            posinf=1.0,
            neginf=1.0,
        )
        joint = 0.55 * r_ncc + 0.45 * (1.0 - np.clip(r_sq, 0.0, 1.0))
        _, _mv, _, max_loc = cv2.minMaxLoc(joint)
        lx, ly = max_loc
        matched = srch[ly : ly + nh, lx : lx + nw]
        ncc = float(r_ncc[ly, lx])
        sq_sim = max(0.0, 1.0 - float(r_sq[ly, lx]))
        lab_a = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_b = cv2.cvtColor(matched, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_sim = max(0.0, 1.0 - float(np.mean(np.sqrt(np.sum((lab_a - lab_b) ** 2, axis=2)))) / 80.0)
        comp = 0.40 * max(0.0, ncc) + 0.35 * sq_sim + 0.25 * lab_sim
        if comp > best_score:
            best_score = comp
            best_tuple = (ncc, lab_sim, sq_sim, lab_sim)

    if best_score < 0.0:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0
    ncc, lab_sim, sq_sim, _mae = best_tuple
    found = (
        best_score >= threshold
        and ncc >= max(0.72, threshold - 0.04)
        and lab_sim >= 0.70
    )
    return found, best_score, ncc, lab_sim, sq_sim, lab_sim


def read_card_tier_badge(card_img: np.ndarray) -> int:
    """OCR bottom-left tier badge ('T1'..'T10') from a blueprint/equipment card; returns 0 if absent."""
    if card_img is None or card_img.size == 0:
        return 0
    ch, cw = card_img.shape[:2]
    y1 = max(0, int(round(ch * 0.58)))
    x2 = min(cw, max(24, int(round(cw * 0.48))))
    badge = card_img[y1:ch, 0:x2]
    if badge.size == 0:
        return 0
    up = cv2.resize(badge, (0, 0), fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(up, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=(245, 245, 245))
    for b in ocr_recognize(padded, min_score=0.35):
        m = _TIER_BADGE_RE.search(b.raw_text)
        if m:
            val = int(m.group(1))
            if 1 <= val <= 10:
                return val
    return 0


def _extract_icon_from_card(card: np.ndarray) -> np.ndarray:
    """Crop the inner equipment photo region proportionally from a full slot card."""
    ch, cw = card.shape[:2]
    if cw == STAGE_INFO_SLOT_W and ch == STAGE_INFO_SLOT_H:
        y1, y2, x1, x2 = CANONICAL_ICON_SLICE
        return card[y1:y2, x1:x2]
    sx = cw / float(STAGE_INFO_SLOT_W)
    sy = ch / float(STAGE_INFO_SLOT_H)
    y1 = max(0, int(round(CANONICAL_ICON_SLICE[0] * sy)))
    y2 = min(ch, max(y1 + 16, int(round(CANONICAL_ICON_SLICE[1] * sy))))
    x1 = max(0, int(round(CANONICAL_ICON_SLICE[2] * sx)))
    x2 = min(cw, max(x1 + 16, int(round(CANONICAL_ICON_SLICE[3] * sx))))
    return card[y1:y2, x1:x2]


def _foreground_mask(patch_hsv: np.ndarray) -> np.ndarray:
    """Isolate the equipment item pixels from the near-white/pale-blue photo background."""
    sat = patch_hsv[:, :, 1]
    val = patch_hsv[:, :, 2]
    return ((sat >= 40) | (val < 190)).astype(np.uint8)


def _score_aligned_patches(
    patch_a: np.ndarray,
    patch_b: np.ndarray,
    bgr_score: float,
) -> Tuple[float, float, float, float]:
    """Compute (composite_score, iou_score, mae_score, fg_hsv_score) for two aligned patches."""
    hsv_a = cv2.cvtColor(patch_a, cv2.COLOR_BGR2HSV)
    hsv_b = cv2.cvtColor(patch_b, cv2.COLOR_BGR2HSV)
    fg_a = _foreground_mask(hsv_a)
    fg_b = _foreground_mask(hsv_b)

    union_mask = (fg_a | fg_b) > 0
    union_px = int(union_mask.sum())
    inter_px = int(((fg_a & fg_b) > 0).sum())

    if union_px >= 20:
        iou_score = float(inter_px) / float(union_px)
        va = patch_a[union_mask].astype(np.float32)
        vb = patch_b[union_mask].astype(np.float32)
        mae_sim = max(0.0, 1.0 - float(np.mean(np.abs(va - vb))) / 128.0)

        mask_u8 = union_mask.astype(np.uint8) * 255
        hist_a = cv2.calcHist([hsv_a], [0, 1], mask_u8, [18, 12], [0, 180, 0, 256])
        hist_b = cv2.calcHist([hsv_b], [0, 1], mask_u8, [18, 12], [0, 180, 0, 256])
        cv2.normalize(hist_a, hist_a, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(hist_b, hist_b, 0, 1, cv2.NORM_MINMAX)
        corr = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))
        fg_hsv = max(0.0, corr) if np.isfinite(corr) else 0.0
    else:
        # Nearly flat/bright monochrome icon fallback
        mae_sim = max(0.0, 1.0 - float(np.mean(np.abs(patch_a.astype(np.float32) - patch_b.astype(np.float32)))) / 128.0)
        iou_score = mae_sim
        fg_hsv = max(0.0, bgr_score)

    clamped_bgr = max(0.0, float(bgr_score))
    composite = 0.35 * clamped_bgr + 0.25 * iou_score + 0.25 * mae_sim + 0.15 * fg_hsv
    return composite, iou_score, mae_sim, fg_hsv


def _build_corner_mask(h: int, w: int) -> np.ndarray:
    """Build a matchTemplate mask hiding the bottom-right quantity badge ('x1'/'x5')."""
    mask = np.full((h, w), 255, dtype=np.uint8)
    y_cut = int(round(h * 0.72))
    x_cut = int(round(w * 0.55))
    mask[y_cut:, x_cut:] = 0
    return mask


def match_material_in_slot(
    slot_img: np.ndarray,
    template: np.ndarray,
    threshold: float = 0.80,
) -> Tuple[bool, float, float, float]:
    """Match a material template against a single drop slot image.

    Returns (found, composite_score, bgr_score, hsv_score).
    """
    ok, comp, bgr, hsv, _iou, _mae = _match_material_detailed(slot_img, template, threshold=threshold)
    return ok, comp, bgr, hsv


def _match_material_detailed(
    slot_img: np.ndarray,
    template: np.ndarray,
    threshold: float = 0.80,
) -> Tuple[bool, float, float, float, float, float]:
    """Internal detailed matcher returning (found, score, bgr, hsv, iou, mae)."""
    if slot_img is None or slot_img.size == 0 or template is None or template.size == 0:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0

    tmpl = prepare_material_template(template)
    sh, sw = slot_img.shape[:2]

    # Case 1: Full card template (blueprint OR hexagonal '神名文字' / general item)
    if _is_full_card_template(tmpl) and _is_full_card_template(slot_img):
        th_ref, tw_ref = tmpl.shape[:2]
        if not is_blueprint_card(tmpl):
            return _match_non_blueprint_card(slot_img, tmpl, threshold=threshold)

        icon_t = _extract_icon_from_card(tmpl)
        if abs(sw - tw_ref) > 12 or abs(sh - th_ref) > 12:
            norm_slot = cv2.resize(
                slot_img,
                (tw_ref, th_ref),
                interpolation=cv2.INTER_AREA if sw > tw_ref else cv2.INTER_CUBIC,
            )
            scales_c1: Sequence[float] = (0.90, 0.96, 1.0, 1.06, 1.12)
        else:
            norm_slot = slot_img
            scales_c1 = (0.94, 1.0, 1.06)

        nsh, nsw = norm_slot.shape[:2]
        if (nsh, nsw) == (STAGE_INFO_SLOT_H, STAGE_INFO_SLOT_W):
            sy1, sy2, sx1, sx2 = SLOT_SEARCH_SLICE
            search_img = norm_slot[sy1:sy2, sx1:sx2]
        else:
            sy1 = max(0, int(round(nsh * 0.04)))
            sy2 = min(nsh, max(sy1 + 24, int(round(nsh * 0.75))))
            sx1 = max(0, int(round(nsw * 0.12)))
            sx2 = min(nsw, max(sx1 + 24, int(round(nsw * 0.92))))
            search_img = norm_slot[sy1:sy2, sx1:sx2]
        scorer = _score_aligned_patches

        best_score = -1.0
        best_tuple = (0.0, 0.0, 0.0, 0.0)
        for scale in scales_c1:
            nw = max(16, int(round(icon_t.shape[1] * scale)))
            nh = max(16, int(round(icon_t.shape[0] * scale)))
            if search_img.shape[0] < nh or search_img.shape[1] < nw:
                continue
            scaled = (
                icon_t
                if abs(scale - 1.0) < 1e-3
                else cv2.resize(
                    icon_t,
                    (nw, nh),
                    interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
                )
            )
            res = cv2.matchTemplate(search_img, scaled, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if not np.isfinite(max_val):
                continue
            lx, ly = max_loc
            matched = search_img[ly : ly + nh, lx : lx + nw]
            comp, iou, mae, fg_hsv = scorer(scaled, matched, float(max_val))
            if comp > best_score:
                best_score = comp
                best_tuple = (float(max_val), fg_hsv, iou, mae)
        if best_score < 0.0:
            return False, 0.0, 0.0, 0.0, 0.0, 0.0
        bgr, hsv, iou, mae = best_tuple
        found = (
            best_score >= threshold
            and bgr >= max(0.70, threshold - 0.06)
            and hsv >= 0.65
        )
        return found, best_score, bgr, hsv, iou, mae

    # Case 2: User freely cropped the inner equipment icon (or differently sized image)
    best_score = -1.0
    best_tuple = (0.0, 0.0, 0.0, 0.0)
    scales: Sequence[float] = (0.86, 0.93, 1.0, 1.07, 1.14)
    # Also try a fit-scale when user's crop is larger than a slot card
    th0, tw0 = tmpl.shape[:2]
    if tw0 > sw or th0 > sh:
        fit = min((sw - 6) / max(1, tw0), (sh - 6) / max(1, th0))
        if fit > 0.15:
            scales = (fit * 0.92, fit, fit * 1.06)

    for scale in scales:
        nw = max(14, int(round(tw0 * scale)))
        nh = max(14, int(round(th0 * scale)))
        if nw > sw or nh > sh:
            continue
        scaled = (
            tmpl
            if (nw == tw0 and nh == th0)
            else cv2.resize(
                tmpl,
                (nw, nh),
                interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
            )
        )
        use_mask = nw >= 60 and nh >= 55
        if use_mask:
            mask = _build_corner_mask(nh, nw)
            res = cv2.matchTemplate(slot_img, scaled, cv2.TM_CCOEFF_NORMED, mask=mask)
        else:
            res = cv2.matchTemplate(slot_img, scaled, cv2.TM_CCOEFF_NORMED)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        lx, ly = max_loc
        matched = slot_img[ly : ly + nh, lx : lx + nw]
        if matched.shape[:2] != scaled.shape[:2]:
            continue
        comp, iou, mae, fg_hsv = _score_aligned_patches(scaled, matched, float(max_val))
        if comp > best_score:
            best_score = comp
            best_tuple = (float(max_val), fg_hsv, iou, mae)

    if best_score < 0.0:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0
    bgr, hsv, iou, mae = best_tuple
    found = (
        best_score >= threshold
        and bgr >= max(0.70, threshold - 0.08)
        and hsv >= 0.65
    )
    return found, best_score, bgr, hsv, iou, mae


def match_material_in_slots(
    slots: Sequence[DropSlot],
    template: np.ndarray,
    threshold: float = 0.80,
    primary_only: bool = False,
) -> MaterialMatch:
    """Match a target template across extracted drop slots and return the best hit."""
    candidates = [s for s in slots if (s.is_primary or not primary_only)]
    best = MaterialMatch(
        found=False,
        score=0.0,
        bgr_score=0.0,
        hsv_score=0.0,
        slot_index=-1,
        is_primary=False,
        x=0,
        y=0,
        w=0,
        h=0,
    )
    for slot in candidates:
        found, comp, bgr, hsv, iou, mae = _match_material_detailed(
            slot.image, template, threshold=threshold
        )
        # Prefer primary hits on ties or near-ties
        better = False
        if comp > best.score + 1e-4:
            better = True
        elif abs(comp - best.score) <= 1e-4 and slot.is_primary and not best.is_primary:
            better = True
        if better:
            best = MaterialMatch(
                found=found,
                score=comp,
                bgr_score=bgr,
                hsv_score=hsv,
                slot_index=slot.index,
                is_primary=slot.is_primary,
                x=slot.x,
                y=slot.y,
                w=slot.w,
                h=slot.h,
                iou_score=iou,
                mae_score=mae,
            )
    return best


def match_material_in_stage_info(
    screen: np.ndarray,
    template: np.ndarray,
    threshold: float = 0.80,
    primary_only: bool = False,
) -> MaterialMatch:
    """Extract '可获得奖励' slots from a '任务信息' screen and match the target template."""
    slots = extract_stage_info_drop_slots(screen)
    return match_material_in_slots(
        slots,
        template=template,
        threshold=threshold,
        primary_only=primary_only,
    )


def _read_card_quantity(card_img: np.ndarray) -> int:
    """OCR the bottom-right 'xN' quantity badge of a reward card (fallback to 1)."""
    ch, cw = card_img.shape[:2]
    y1 = max(0, int(round(ch * 0.56)))
    x1 = max(0, int(round(cw * 0.42)))
    badge = card_img[y1:ch, x1:cw]
    if badge.size == 0:
        return 1
    up = cv2.resize(badge, (0, 0), fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    # Dark text on white parallelogram card; pad with white border for OCR stability
    _, bw = cv2.threshold(gray, 130, 255, cv2.THRESH_BINARY)
    padded = cv2.copyMakeBorder(bw, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    bgr_pad = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)
    boxes = ocr_recognize(bgr_pad, min_score=0.35)
    for b in boxes:
        m = _QTY_RE.search(b.raw_text)
        if m:
            val = int(m.group(1))
            if 1 <= val <= 999:
                return val
    # Fallback: try raw upscaled color crop
    boxes_raw = ocr_recognize(
        cv2.copyMakeBorder(up, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=(245, 245, 245)),
        min_score=0.35,
    )
    for b in boxes_raw:
        m = _QTY_RE.search(b.raw_text)
        if m:
            val = int(m.group(1))
            if 1 <= val <= 999:
                return val
    return 1


def find_material_drops_in_sweep_done(
    screen: np.ndarray,
    template: np.ndarray,
    threshold: float = 0.78,
) -> List[SweepDropItem]:
    """Locate all cards matching template on the '快速战斗完成' settlement grid."""
    if screen is None or screen.size == 0 or template is None or template.size == 0:
        return []
    sh, sw = screen.shape[:2]
    bg_patch = screen[380:460, min(sw - 10, 1400) : min(sw, 1580)]
    bg_bgr = np.median(bg_patch, axis=(0, 1)).astype(np.float32) if bg_patch.size > 0 else None

    items: List[SweepDropItem] = []
    for row in range(SWEEP_DONE_MAX_ROWS):
        cy = SWEEP_DONE_GRID_START_Y + row * SWEEP_DONE_GRID_STEP_Y
        if cy + SWEEP_DONE_SLOT_H > sh:
            break
        for col in range(SWEEP_DONE_MAX_COLS):
            cx = SWEEP_DONE_GRID_START_X + col * SWEEP_DONE_GRID_STEP_X
            if cx + SWEEP_DONE_SLOT_W > min(sw, 1620):
                break
            crop = screen[cy : cy + SWEEP_DONE_SLOT_H, cx : cx + SWEEP_DONE_SLOT_W]
            if not _is_non_empty_slot(crop, bg_bgr=bg_bgr):
                if row == 0 and col >= 1:
                    break
                continue
            found, score, _bgr, _hsv, _iou, _mae = _match_material_detailed(
                crop, template, threshold=threshold
            )
            if found:
                qty = _read_card_quantity(crop)
                items.append(
                    SweepDropItem(
                        x=cx,
                        y=cy,
                        w=SWEEP_DONE_SLOT_W,
                        h=SWEEP_DONE_SLOT_H,
                        count=qty,
                        match_score=score,
                    )
                )
    return items


def count_material_in_sweep_done(
    screen: np.ndarray,
    template: np.ndarray,
    threshold: float = 0.78,
) -> int:
    """Count total obtained quantity of the target material on a '快速战斗完成' screen."""
    return sum(item.count for item in find_material_drops_in_sweep_done(screen, template, threshold=threshold))


# --- '目标选择' (Register Target) 6x3 grid extraction, selection check, and matching ---


def extract_register_target_grid_slots(screen: np.ndarray) -> List[DropSlot]:
    """Extract all visible non-empty material cards from the '目标选择' 6x3 grid."""
    if screen is None or screen.size == 0:
        return []
    sh, sw = screen.shape[:2]
    slots: List[DropSlot] = []
    idx = 0
    for r in range(REGISTER_GRID_ROWS):
        y = REGISTER_GRID_START_Y + r * REGISTER_GRID_STEP_Y
        if y + REGISTER_GRID_SLOT_H > sh:
            break
        for c in range(REGISTER_GRID_COLS):
            x = REGISTER_GRID_START_X + c * REGISTER_GRID_STEP_X
            if x + REGISTER_GRID_SLOT_W > sw:
                break
            crop = screen[y : y + REGISTER_GRID_SLOT_H, x : x + REGISTER_GRID_SLOT_W]
            if not _is_non_empty_slot(crop):
                continue
            slots.append(
                DropSlot(
                    index=idx,
                    x=x,
                    y=y,
                    w=REGISTER_GRID_SLOT_W,
                    h=REGISTER_GRID_SLOT_H,
                    is_primary=False,
                    image=crop.copy(),
                )
            )
            idx += 1
    return slots


def is_register_cell_selected(cell_img: np.ndarray, min_green_px: int = 100) -> bool:
    """Return True if a '目标选择' grid cell carries the bright green checkmark at top-right."""
    if cell_img is None or cell_img.size == 0:
        return False
    ch, cw = cell_img.shape[:2]
    corner = cell_img[0 : min(ch, 44), max(0, cw - 48) : cw]
    if corner.size == 0:
        return False
    hsv = cv2.cvtColor(corner, cv2.COLOR_BGR2HSV)
    green_px = int(cv2.countNonZero(cv2.inRange(hsv, (32, 95, 135), (80, 255, 255))))
    return green_px >= min_green_px


def find_selected_register_cells(screen: np.ndarray) -> List[DropSlot]:
    """Return all currently selected (green-checked) cells visible in '目标选择'."""
    return [s for s in extract_register_target_grid_slots(screen) if is_register_cell_selected(s.image)]


def match_material_in_register_grid(
    screen: np.ndarray,
    template: np.ndarray,
    threshold: float = 0.78,
) -> MaterialMatch:
    """Match a target material screenshot across all visible cells in '目标选择'."""
    slots = extract_register_target_grid_slots(screen)
    return match_material_in_slots(slots, template=template, threshold=threshold, primary_only=False)
