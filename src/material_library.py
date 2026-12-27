"""Local persistent Material Library for BAassist (Blueprints, Elephs, and General Items).

Stores cropped 1080p item card images and metadata under:
    <app_dir>/materials/library/catalog.json
    <app_dir>/materials/library/equipment/*.png
    <app_dir>/materials/library/eleph/*.png
    <app_dir>/materials/library/material/*.png
"""

from __future__ import annotations

import datetime
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .material_matcher import match_material_in_slot, prepare_material_template
from .normal_drop_cache import get_materials_dir
from .paths import get_app_dir
from .vision import load_image, save_image

LIBRARY_CATEGORIES = ("equipment", "eleph", "material")
_TIER_TEXT_RE = re.compile(r"[Tt]\s*(10|[1-9])(?!\d)")


def get_material_library_dir() -> Path:
    """Return writable root directory of the local material library."""
    d = get_materials_dir() / "library"
    d.mkdir(parents=True, exist_ok=True)
    return d


def infer_tier_from_text(text: str) -> int:
    """Extract equipment tier 1..10 from text like 'T10手表' or 'T8_运动鞋设计图'; returns 0 if none."""
    if not text:
        return 0
    m = _TIER_TEXT_RE.search(text)
    if m:
        val = int(m.group(1))
        if 1 <= val <= 10:
            return val
    return 0


def infer_category_from_text(text: str) -> str:
    """Infer material category ('eleph' | 'equipment' | 'material') from item name."""
    s = (text or "").strip()
    if "神名文字" in s or "神名" in s:
        return "eleph"
    if "设计图" in s or "图纸" in s or infer_tier_from_text(s) > 0:
        return "equipment"
    return "material"


def _safe_slug(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\s]+', "_", (name or "").strip()).strip("_.")
    if not cleaned:
        cleaned = f"item_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    return cleaned


@dataclass
class LibraryMaterial:
    """One cataloged material/blueprint/eleph entry stored in the local library."""

    id: str
    name: str
    raw_name: str
    category: str  # "equipment" | "eleph" | "material"
    tier: int = 0  # 0 = N/A or unknown, 1..10 = T1..T10
    image_path: str = ""  # relative to get_app_dir() when possible
    source: str = "backpack"
    updated_at: int = 0


class MaterialLibrary:
    """Persistent JSON-indexed catalog of material icons & names."""

    def __init__(self, library_dir: Optional[Path] = None) -> None:
        self.library_dir = Path(library_dir) if library_dir is not None else get_material_library_dir()
        self.catalog_path = self.library_dir / "catalog.json"
        self._items: Dict[str, LibraryMaterial] = {}
        self._tmpl_cache: Dict[str, np.ndarray] = {}
        self.load()

    def load(self) -> None:
        self._items = {}
        self._tmpl_cache = {}
        if not self.catalog_path.is_file():
            return
        try:
            raw = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        entries = raw.get("items") if isinstance(raw, dict) else None
        if not isinstance(entries, list):
            return
        for rec in entries:
            if not isinstance(rec, dict):
                continue
            item_id = str(rec.get("id") or "").strip()
            if not item_id:
                continue
            cat = str(rec.get("category") or "material").strip()
            if cat not in LIBRARY_CATEGORIES:
                cat = "material"
            tier = max(0, min(10, int(rec.get("tier") or 0)))
            self._items[item_id] = LibraryMaterial(
                id=item_id,
                name=str(rec.get("name") or item_id),
                raw_name=str(rec.get("raw_name") or rec.get("name") or item_id),
                category=cat,
                tier=tier,
                image_path=str(rec.get("image_path") or ""),
                source=str(rec.get("source") or "backpack"),
                updated_at=int(rec.get("updated_at") or 0),
            )

    def save(self) -> None:
        self.library_dir.mkdir(parents=True, exist_ok=True)
        ordered = sorted(
            self._items.values(),
            key=lambda it: (
                0 if it.category == "equipment" else (1 if it.category == "eleph" else 2),
                -it.tier,
                it.name,
            ),
        )
        payload = {
            "version": 1,
            "updated_at": int(time.time()),
            "items": [asdict(it) for it in ordered],
        }
        self.catalog_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def resolve_image_path(self, item: LibraryMaterial) -> Path:
        p = Path(item.image_path)
        if p.is_absolute():
            return p
        app_candidate = get_app_dir() / p
        if app_candidate.is_file():
            return app_candidate
        lib_candidate = self.library_dir / p
        if lib_candidate.is_file():
            return lib_candidate
        return app_candidate

    def _to_stored_path(self, path: Path) -> str:
        resolved = path.resolve()
        try:
            return resolved.relative_to(get_app_dir().resolve()).as_posix()
        except ValueError:
            try:
                return resolved.relative_to(self.library_dir.resolve()).as_posix()
            except ValueError:
                return str(resolved)

    def count(self, category: Optional[str] = None) -> int:
        if not category:
            return len(self._items)
        return sum(1 for it in self._items.values() if it.category == category)

    def list_items(
        self,
        category: Optional[str] = None,
        tier: Optional[int] = None,
        query: str = "",
    ) -> List[LibraryMaterial]:
        q = (query or "").strip().lower()
        results: List[LibraryMaterial] = []
        for it in self._items.values():
            if category and category != "all" and it.category != category:
                continue
            if tier is not None and tier > 0 and it.tier != int(tier):
                continue
            if q and (q not in it.name.lower() and q not in it.raw_name.lower() and q not in it.id.lower()):
                continue
            results.append(it)
        results.sort(
            key=lambda it: (
                0 if it.category == "equipment" else (1 if it.category == "eleph" else 2),
                -it.tier,
                it.name,
            )
        )
        return results

    def get_item(self, item_id: str) -> Optional[LibraryMaterial]:
        return self._items.get(item_id)

    def upsert_item(self, item: LibraryMaterial, save_now: bool = True) -> LibraryMaterial:
        item.updated_at = int(time.time())
        if item.category not in LIBRARY_CATEGORIES:
            item.category = "material"
        item.tier = max(0, min(10, int(item.tier)))
        self._items[item.id] = item
        self._tmpl_cache.pop(item.id, None)
        if save_now:
            self.save()
        return item

    def delete_item(self, item_id: str, delete_image: bool = False) -> bool:
        item = self._items.pop(item_id, None)
        self._tmpl_cache.pop(item_id, None)
        if item is None:
            return False
        if delete_image and item.image_path:
            p = self.resolve_image_path(item)
            try:
                if p.is_file():
                    p.unlink()
            except OSError:
                pass
        self.save()
        return True

    def _load_template(self, item: LibraryMaterial) -> Optional[np.ndarray]:
        if item.id in self._tmpl_cache:
            return self._tmpl_cache[item.id]
        p = self.resolve_image_path(item)
        if not p.is_file():
            return None
        try:
            tmpl = prepare_material_template(load_image(p))
        except Exception:
            return None
        self._tmpl_cache[item.id] = tmpl
        return tmpl

    def find_best_match(
        self,
        crop_bgr: np.ndarray,
        category: Optional[str] = None,
        tier: Optional[int] = None,
        threshold: float = 0.80,
    ) -> Optional[Tuple[LibraryMaterial, float]]:
        """Search catalog offline for the best visual match to a cropped card image."""
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        best_item: Optional[LibraryMaterial] = None
        best_score = -1.0
        candidates = self.list_items(category=category, tier=tier)
        for item in candidates:
            tmpl = self._load_template(item)
            if tmpl is None:
                continue
            ok, comp, _bgr, _hsv = match_material_in_slot(crop_bgr, tmpl, threshold=threshold)
            if ok and comp > best_score:
                best_score = comp
                best_item = item
        if best_item is None:
            return None
        return best_item, best_score

    def save_item_with_image(
        self,
        name: str,
        raw_name: str,
        category: str,
        tier: int,
        crop_bgr: np.ndarray,
        source: str = "backpack",
        overwrite_existing_id: Optional[str] = None,
        save_now: bool = True,
    ) -> LibraryMaterial:
        """Persist cropped image and register/update its entry in catalog.json."""
        cat = category if category in LIBRARY_CATEGORIES else infer_category_from_text(raw_name or name)
        t_val = max(0, min(10, int(tier)))
        slug = _safe_slug(name or raw_name)
        item_id = overwrite_existing_id or f"{cat}:{slug}"
        if overwrite_existing_id is None and item_id in self._items:
            existing = self._items[item_id]
            out_path = self.resolve_image_path(existing)
        else:
            subdir = self.library_dir / cat
            subdir.mkdir(parents=True, exist_ok=True)
            out_path = subdir / f"{slug}.png"
        save_image(out_path, crop_bgr)
        entry = LibraryMaterial(
            id=item_id,
            name=(name or raw_name or slug).strip(),
            raw_name=(raw_name or name or slug).strip(),
            category=cat,
            tier=t_val,
            image_path=self._to_stored_path(out_path),
            source=source,
            updated_at=int(time.time()),
        )
        return self.upsert_item(entry, save_now=save_now)

    def import_legacy_materials(self) -> int:
        """Import standalone PNG files from <app_dir>/materials/*.png if not yet cataloged."""
        mat_dir = get_materials_dir()
        added = 0
        for png in sorted(mat_dir.glob("*.png")):
            stem = png.stem
            cat = infer_category_from_text(stem)
            tier = infer_tier_from_text(stem)
            item_id = f"{cat}:{_safe_slug(stem)}"
            if item_id in self._items:
                continue
            try:
                img = load_image(png)
            except Exception:
                continue
            self.save_item_with_image(
                name=stem,
                raw_name=stem,
                category=cat,
                tier=tier,
                crop_bgr=img,
                source="legacy",
                overwrite_existing_id=item_id,
                save_now=False,
            )
            added += 1
        if added > 0:
            self.save()
        return added
