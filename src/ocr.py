"""Offline Chinese/English OCR utilities powered by RapidOCR with frame-level caching."""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

ROI = Tuple[int, int, int, int]  # (x, y, w, h)

_ENGINE_LOCK = threading.Lock()
_OCR_ENGINE = None
_CUSTOM_BACKEND: Optional[Callable[[np.ndarray], List["TextBox"]]] = None
_CACHE_LOCK = threading.Lock()
_FRAME_CACHE: "OrderedDict[Tuple[Tuple[int, ...], bytes], List[TextBox]]" = OrderedDict()
_MAX_CACHE_FRAMES = 4


@dataclass(frozen=True)
class TextBox:
    """Single OCR-detected text region in 1920x1080 canonical coordinates."""

    text: str
    raw_text: str
    score: float
    x: int
    y: int
    w: int
    h: int

    @property
    def cx(self) -> int:
        return self.x + self.w // 2

    @property
    def cy(self) -> int:
        return self.y + self.h // 2


def normalize_text(text: str) -> str:
    """Normalize OCR output by removing whitespace, converting full-width ASCII, and uppercasing."""
    if not text:
        return ""
    chars: List[str] = []
    for ch in text:
        code = ord(ch)
        if code == 0x3000:
            continue
        if 0xFF01 <= code <= 0xFF5E:
            ch = chr(code - 0xFEE0)
        if ch.isspace():
            continue
        if "a" <= ch <= "z":
            ch = ch.upper()
        chars.append(ch)
    return "".join(chars)


def _frame_fingerprint(screen: np.ndarray) -> Tuple[Tuple[int, ...], bytes]:
    sampled = np.ascontiguousarray(screen[::13, ::13])
    digest = hashlib.blake2b(sampled.tobytes(), digest_size=16).digest()
    return tuple(screen.shape), digest


def clear_ocr_cache() -> None:
    """Clear the per-frame OCR result cache."""
    with _CACHE_LOCK:
        _FRAME_CACHE.clear()


def set_ocr_backend(backend: Optional[Callable[[np.ndarray], List[TextBox]]]) -> None:
    """Override the OCR backend (mainly for deterministic unit tests); pass None to restore RapidOCR."""
    global _CUSTOM_BACKEND
    with _ENGINE_LOCK:
        _CUSTOM_BACKEND = backend
    clear_ocr_cache()


def get_ocr_engine():
    """Lazily initialize and return the singleton RapidOCR engine."""
    global _OCR_ENGINE
    if _OCR_ENGINE is not None:
        return _OCR_ENGINE
    with _ENGINE_LOCK:
        if _OCR_ENGINE is None:
            for name in ("RapidOCR", "rapidocr"):
                logging.getLogger(name).setLevel(logging.ERROR)
            from rapidocr import RapidOCR

            try:
                _OCR_ENGINE = RapidOCR(
                    params={
                        "Global.log_level": "error",
                        "Global.use_cls": False,
                        "Global.max_side_len": 1280,
                        "EngineConfig.onnxruntime.intra_op_num_threads": 2,
                        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                    }
                )
            except Exception:
                _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _run_raw_ocr(img: np.ndarray, offset_x: int = 0, offset_y: int = 0) -> List[TextBox]:
    if _CUSTOM_BACKEND is not None:
        boxes = _CUSTOM_BACKEND(img)
        if offset_x == 0 and offset_y == 0:
            return list(boxes)
        return [
            TextBox(
                text=b.text or normalize_text(b.raw_text),
                raw_text=b.raw_text,
                score=b.score,
                x=b.x + offset_x,
                y=b.y + offset_y,
                w=b.w,
                h=b.h,
            )
            for b in boxes
        ]

    engine = get_ocr_engine()
    res = engine(img)
    raw_boxes = getattr(res, "boxes", None)
    raw_txts = getattr(res, "txts", None)
    raw_scores = getattr(res, "scores", None)
    if raw_boxes is None or raw_txts is None:
        return []

    if raw_scores is None:
        raw_scores = [1.0] * len(raw_txts)

    results: List[TextBox] = []
    for poly, raw_txt, score in zip(raw_boxes, raw_txts, raw_scores):
        if raw_txt is None:
            continue
        norm = normalize_text(str(raw_txt))
        if not norm:
            continue
        xs = [float(pt[0]) for pt in poly]
        ys = [float(pt[1]) for pt in poly]
        x1 = int(round(min(xs))) + offset_x
        y1 = int(round(min(ys))) + offset_y
        x2 = int(round(max(xs))) + offset_x
        y2 = int(round(max(ys))) + offset_y
        results.append(
            TextBox(
                text=norm,
                raw_text=str(raw_txt),
                score=float(score),
                x=x1,
                y=y1,
                w=max(1, x2 - x1),
                h=max(1, y2 - y1),
            )
        )
    return results


def _filter_boxes(
    boxes: Sequence[TextBox],
    roi: Optional[ROI] = None,
    min_score: float = 0.50,
) -> List[TextBox]:
    out: List[TextBox] = []
    for b in boxes:
        if b.score < min_score:
            continue
        if roi is not None:
            rx, ry, rw, rh = roi
            if not (rx <= b.cx <= rx + rw and ry <= b.cy <= ry + rh):
                continue
        out.append(b)
    return out


def ocr_recognize(
    screen: np.ndarray,
    roi: Optional[ROI] = None,
    min_score: float = 0.50,
) -> List[TextBox]:
    """Run OCR on a 1080p BGR image (or ROI), reusing cached full-frame detections."""
    if screen is None or screen.size == 0:
        return []

    key = _frame_fingerprint(screen)
    with _CACHE_LOCK:
        cached = _FRAME_CACHE.get(key)
        if cached is not None:
            _FRAME_CACHE.move_to_end(key)
            return _filter_boxes(cached, roi=roi, min_score=min_score)

    if roi is not None:
        rx, ry, rw, rh = roi
        rx = max(0, rx)
        ry = max(0, ry)
        crop = screen[ry : ry + rh, rx : rx + rw]
        if crop.size == 0:
            return []
        if rw < 1400 or rh < 800:
            boxes = _run_raw_ocr(crop, offset_x=rx, offset_y=ry)
            return _filter_boxes(boxes, roi=None, min_score=min_score)

    full_boxes = _run_raw_ocr(screen, offset_x=0, offset_y=0)
    with _CACHE_LOCK:
        _FRAME_CACHE[key] = full_boxes
        _FRAME_CACHE.move_to_end(key)
        while len(_FRAME_CACHE) > _MAX_CACHE_FRAMES:
            _FRAME_CACHE.popitem(last=False)
    return _filter_boxes(full_boxes, roi=roi, min_score=min_score)


def _resolve_boxes(
    source: Union[np.ndarray, Sequence[TextBox]],
    roi: Optional[ROI],
    min_score: float,
) -> List[TextBox]:
    if isinstance(source, np.ndarray):
        return ocr_recognize(source, roi=roi, min_score=min_score)
    return _filter_boxes(source, roi=roi, min_score=min_score)


def _match_keywords(text: str, norm_keywords: Sequence[str], exact: bool) -> bool:
    if exact:
        return text in norm_keywords
    return any(kw in text for kw in norm_keywords)


def find_all_texts(
    source: Union[np.ndarray, Sequence[TextBox]],
    keywords: Sequence[str],
    roi: Optional[ROI] = None,
    exact: bool = False,
    min_score: float = 0.55,
    max_len: Optional[int] = None,
) -> List[TextBox]:
    """Find all OCR boxes matching any keyword (optionally constrained to ROI and max length)."""
    norm_keywords = [normalize_text(k) for k in keywords if normalize_text(k)]
    if not norm_keywords:
        return []

    boxes = _resolve_boxes(source, roi=roi, min_score=min_score)
    matches: List[TextBox] = []
    for b in boxes:
        if max_len is not None and len(b.text) > max_len:
            continue
        if _match_keywords(b.text, norm_keywords, exact=exact):
            matches.append(b)
    matches.sort(key=lambda b: (-b.score, b.y, b.x))
    return matches


def find_text(
    source: Union[np.ndarray, Sequence[TextBox]],
    keywords: Sequence[str],
    roi: Optional[ROI] = None,
    exact: bool = False,
    min_score: float = 0.55,
    max_len: Optional[int] = None,
) -> Optional[TextBox]:
    """Return the highest-confidence OCR box matching any keyword, or None."""
    matches = find_all_texts(
        source,
        keywords=keywords,
        roi=roi,
        exact=exact,
        min_score=min_score,
        max_len=max_len,
    )
    return matches[0] if matches else None


def has_any_text(
    source: Union[np.ndarray, Sequence[TextBox]],
    keywords: Sequence[str],
    roi: Optional[ROI] = None,
    exact: bool = False,
    min_score: float = 0.55,
) -> bool:
    """Return True if any OCR box in source/ROI matches one of the keywords."""
    return find_text(source, keywords=keywords, roi=roi, exact=exact, min_score=min_score) is not None


def format_ocr_summary(boxes: Sequence[TextBox], limit: int = 12) -> str:
    """Format top OCR detections into a compact one-line summary for logs."""
    if not boxes:
        return "无识别文字"
    ordered = sorted(boxes, key=lambda b: (b.y // 40, b.x))
    shown = [f"{b.text}@({b.cx},{b.cy})" for b in ordered[:limit]]
    extra = f" ...(+{len(ordered) - limit})" if len(ordered) > limit else ""
    return ", ".join(shown) + extra
