"""Local persistent drop-slot cache for Blue Archive normal stages.

Stores cropped 1080p blueprint drop images and an index.json under:
    <app_dir>/materials/stage_cache/
so subsequent runs can locate matching stages in milliseconds before touching ADB.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .material_matcher import DropSlot, match_material_in_slots
from .paths import get_app_dir
from .vision import load_image, save_image


def get_materials_dir() -> Path:
    """Return writable directory for user-imported/cropped material screenshots."""
    d = get_app_dir() / "materials"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_stage_cache_dir() -> Path:
    """Return writable directory for cached normal-stage drop slot crops."""
    d = get_materials_dir() / "stage_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass(frozen=True)
class CachedStageMatch:
    """One cached normal stage matching a material template."""

    area: int
    stage: int
    score: float
    is_primary: bool
    slot_index: int


class NormalDropCache:
    """Persistent index of scanned normal-stage reward slots."""

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else get_stage_cache_dir()
        self.index_path = self.cache_dir / "index.json"
        self._entries: Dict[str, dict] = {}
        self._load()

    @staticmethod
    def _stage_key(area: int, stage: int) -> str:
        return f"{int(area)}-{int(stage)}"

    def _load(self) -> None:
        if not self.index_path.is_file():
            self._entries = {}
            return
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("stages"), dict):
                self._entries = dict(raw["stages"])
            else:
                self._entries = {}
        except (OSError, json.JSONDecodeError):
            self._entries = {}

    def _save(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": int(time.time()),
            "stages": self._entries,
        }
        self.index_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def stage_count(self) -> int:
        return len(self._entries)

    def has_stage(self, area: int, stage: int) -> bool:
        return self._stage_key(area, stage) in self._entries

    def record_stage(self, area: int, stage: int, slots: List[DropSlot]) -> None:
        """Persist cropped drop-slot images for a normal stage."""
        if not slots:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        key = self._stage_key(area, stage)
        # Clean stale slot files for this stage first
        self._delete_slot_files(key)

        slot_records = []
        for s in slots:
            fname = f"N_{int(area):02d}_{int(stage)}_slot{s.index}.png"
            save_image(self.cache_dir / fname, s.image)
            slot_records.append(
                {
                    "index": int(s.index),
                    "is_primary": bool(s.is_primary),
                    "file": fname,
                    "x": int(s.x),
                    "y": int(s.y),
                    "w": int(s.w),
                    "h": int(s.h),
                }
            )
        self._entries[key] = {
            "area": int(area),
            "stage": int(stage),
            "updated_at": int(time.time()),
            "slots": slot_records,
        }
        self._save()

    def _delete_slot_files(self, key: str) -> None:
        entry = self._entries.get(key)
        if not entry:
            return
        for srec in entry.get("slots", []):
            fname = srec.get("file")
            if fname:
                p = self.cache_dir / fname
                try:
                    if p.is_file():
                        p.unlink()
                except OSError:
                    pass

    def invalidate_stage(self, area: int, stage: int) -> None:
        """Remove a stage from the cache (e.g., after live verification mismatch)."""
        key = self._stage_key(area, stage)
        if key not in self._entries:
            return
        self._delete_slot_files(key)
        self._entries.pop(key, None)
        self._save()

    def clear(self) -> None:
        """Delete all cached stage records and slot PNG crops."""
        for key in list(self._entries.keys()):
            self._delete_slot_files(key)
        self._entries.clear()
        if self.index_path.is_file():
            try:
                self.index_path.unlink()
            except OSError:
                pass
        # Also remove any orphaned slot PNGs
        if self.cache_dir.is_dir():
            for p in self.cache_dir.glob("N_*.png"):
                try:
                    p.unlink()
                except OSError:
                    pass

    def find_matching_stages(
        self,
        template: np.ndarray,
        threshold: float = 0.80,
        primary_only: bool = False,
        min_area: int = 1,
        max_area: int = 99,
        prefer_high_area: bool = True,
    ) -> List[CachedStageMatch]:
        """Search cached normal stages offline and rank hits by priority."""
        results: List[CachedStageMatch] = []
        lo = min(int(min_area), int(max_area))
        hi = max(int(min_area), int(max_area))

        for entry in self._entries.values():
            area = int(entry.get("area", 0))
            stage = int(entry.get("stage", 0))
            if not (lo <= area <= hi):
                continue

            loaded_slots: List[DropSlot] = []
            for srec in entry.get("slots", []):
                fname = srec.get("file", "")
                p = self.cache_dir / fname
                if not p.is_file():
                    continue
                try:
                    img = load_image(p)
                except Exception:
                    continue
                loaded_slots.append(
                    DropSlot(
                        index=int(srec.get("index", 0)),
                        x=int(srec.get("x", 0)),
                        y=int(srec.get("y", 0)),
                        w=int(srec.get("w", img.shape[1])),
                        h=int(srec.get("h", img.shape[0])),
                        is_primary=bool(srec.get("is_primary", False)),
                        image=img,
                    )
                )

            if not loaded_slots:
                continue

            m = match_material_in_slots(
                loaded_slots,
                template=template,
                threshold=threshold,
                primary_only=primary_only,
            )
            if m.found:
                results.append(
                    CachedStageMatch(
                        area=area,
                        stage=stage,
                        score=m.score,
                        is_primary=m.is_primary,
                        slot_index=m.slot_index,
                    )
                )

        # Rank: primary drops first -> high/low area preference -> stage desc -> match score desc
        results.sort(
            key=lambda r: (
                0 if r.is_primary else 1,
                -r.area if prefer_high_area else r.area,
                -r.stage,
                -r.score,
            )
        )
        return results
