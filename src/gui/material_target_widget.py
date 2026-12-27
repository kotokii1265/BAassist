"""Reusable target material queue widget for both Normal and Hard preset sweep tabs."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional

import cv2
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..config import BASE_DIR, MaterialTargetConfig
from ..vision import load_image


class MaterialTargetListWidget(QWidget):
    """Scrollable visual editor for a list of MaterialTargetConfig items."""

    changed = Signal()

    def __init__(
        self,
        empty_hint: str = "尚未添加目标材料。请点击上方按钮从素材库添加、截屏框选或导入截图。",
        resolve_path: Optional[Callable[[str], Path]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.empty_hint = empty_hint
        self._resolve_path = resolve_path or (lambda raw: Path(raw) if Path(raw).is_absolute() else BASE_DIR / raw)
        self.targets: List[MaterialTargetConfig] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        self.container = QWidget()
        self.rows_layout = QVBoxLayout(self.container)
        self.rows_layout.setContentsMargins(2, 2, 2, 2)
        self.rows_layout.setSpacing(6)
        self.rows_layout.addStretch(1)
        self.scroll.setWidget(self.container)
        outer.addWidget(self.scroll, 1)

    def set_targets(self, items: List[MaterialTargetConfig]) -> None:
        self.targets = [
            MaterialTargetConfig(
                name=t.name,
                image_path=t.image_path,
                enabled=t.enabled,
                stop_mode=t.stop_mode,
                target_count=t.target_count,
                primary_only=t.primary_only,
                preferred_area=t.preferred_area,
                category=t.category,
                tier=t.tier,
            )
            for t in items
        ]
        self.rebuild()

    def get_targets(self) -> List[MaterialTargetConfig]:
        return [
            MaterialTargetConfig(
                name=t.name,
                image_path=t.image_path,
                enabled=t.enabled,
                stop_mode=t.stop_mode,
                target_count=t.target_count,
                primary_only=t.primary_only,
                preferred_area=t.preferred_area,
                category=t.category,
                tier=t.tier,
            )
            for t in self.targets
        ]

    def append_target(self, target: MaterialTargetConfig) -> None:
        self.targets.append(target)
        self.rebuild()
        self.changed.emit()

    def rebuild(self) -> None:
        while self.rows_layout.count():
            item = self.rows_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        if not self.targets:
            empty = QLabel(self.empty_hint)
            empty.setStyleSheet("color: #64748B; padding: 10px;")
            empty.setWordWrap(True)
            self.rows_layout.addWidget(empty)
            self.rows_layout.addStretch(1)
            return

        for idx, tgt in enumerate(self.targets):
            row = QWidget()
            row.setStyleSheet("background: #F8FBFF; border: 1px solid #D5E4F2; border-radius: 6px;")
            rl = QHBoxLayout(row)
            rl.setContentsMargins(6, 4, 6, 4)
            rl.setSpacing(5)

            chk_en = QCheckBox()
            chk_en.setChecked(tgt.enabled)
            chk_en.stateChanged.connect(
                lambda st, i=idx: self._on_field(i, "enabled", st == Qt.CheckState.Checked.value)
            )
            rl.addWidget(chk_en)

            thumb = QLabel()
            thumb.setFixedSize(42, 38)
            thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
            thumb.setStyleSheet("border: 1px solid #CBD5E1; background: #FFFFFF;")
            img_path = self._resolve_path(tgt.image_path)
            if tgt.image_path and img_path.is_file():
                try:
                    bgr = load_image(img_path)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    qimg = QImage(
                        rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format.Format_RGB888
                    ).copy()
                    thumb.setPixmap(
                        QPixmap.fromImage(qimg).scaled(
                            40, 36, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                        )
                    )
                except Exception:
                    thumb.setText("?")
            else:
                thumb.setText("缺失")
            rl.addWidget(thumb)

            edit_name = QLineEdit(tgt.name)
            edit_name.setMinimumWidth(80)
            edit_name.setMaximumWidth(128)
            edit_name.editingFinished.connect(lambda i=idx, e=edit_name: self._on_field(i, "name", e.text().strip()))
            rl.addWidget(edit_name)

            cmb_cat = QComboBox()
            cmb_cat.addItem("自动", "auto")
            cmb_cat.addItem("装备", "equipment")
            cmb_cat.addItem("神名文字", "eleph")
            cmb_cat.addItem("材料", "material")
            cmb_cat.setCurrentIndex(max(0, cmb_cat.findData(tgt.category)))
            cmb_cat.setMaximumWidth(78)

            cmb_tier = QComboBox()
            cmb_tier.addItem("自动T", 0)
            for t in range(10, 0, -1):
                cmb_tier.addItem(f"T{t}", t)
            cmb_tier.setCurrentIndex(max(0, cmb_tier.findData(int(tgt.tier))))
            cmb_tier.setEnabled(tgt.category in ("auto", "equipment"))
            cmb_tier.setMaximumWidth(64)

            cmb_cat.currentIndexChanged.connect(
                lambda _ci, i=idx, c=cmb_cat, ct=cmb_tier: self._on_cat_changed(i, str(c.currentData() or "auto"), ct)
            )
            cmb_tier.currentIndexChanged.connect(
                lambda _ci, i=idx, ct=cmb_tier: self._on_field(i, "tier", int(ct.currentData() or 0))
            )
            rl.addWidget(cmb_cat)
            rl.addWidget(cmb_tier)

            cmb_mode = QComboBox()
            cmb_mode.addItem("扫荡次数", "sweeps")
            cmb_mode.addItem("目标掉落", "drops")
            cmb_mode.addItem("最大值", "max")
            cmb_mode.setCurrentIndex(max(0, cmb_mode.findData(tgt.stop_mode)))
            cmb_mode.setMaximumWidth(82)

            spn_cnt = QSpinBox()
            spn_cnt.setRange(1, 999)
            spn_cnt.setValue(int(tgt.target_count))
            spn_cnt.setEnabled(tgt.stop_mode != "max")
            spn_cnt.setMaximumWidth(58)

            cmb_mode.currentIndexChanged.connect(
                lambda _ci, i=idx, c=cmb_mode, s=spn_cnt: self._on_mode_changed(i, str(c.currentData() or "sweeps"), s)
            )
            spn_cnt.valueChanged.connect(lambda val, i=idx: self._on_field(i, "target_count", int(val)))
            rl.addWidget(cmb_mode)
            rl.addWidget(spn_cnt)

            btn_up = QPushButton("↑")
            btn_up.setMaximumWidth(26)
            btn_up.setEnabled(idx > 0)
            btn_up.clicked.connect(lambda _=False, i=idx: self._move(i, -1))
            btn_dn = QPushButton("↓")
            btn_dn.setMaximumWidth(26)
            btn_dn.setEnabled(idx < len(self.targets) - 1)
            btn_dn.clicked.connect(lambda _=False, i=idx: self._move(i, 1))
            btn_del = QPushButton("删")
            btn_del.setMaximumWidth(32)
            btn_del.clicked.connect(lambda _=False, i=idx: self._delete(i))
            rl.addWidget(btn_up)
            rl.addWidget(btn_dn)
            rl.addWidget(btn_del)

            self.rows_layout.addWidget(row)

        self.rows_layout.addStretch(1)

    def _on_field(self, idx: int, field_name: str, value) -> None:
        if 0 <= idx < len(self.targets):
            setattr(self.targets[idx], field_name, value)
            self.changed.emit()

    def _on_cat_changed(self, idx: int, cat: str, cmb_tier: QComboBox) -> None:
        cmb_tier.setEnabled(cat in ("auto", "equipment"))
        if cat not in ("auto", "equipment") and 0 <= idx < len(self.targets):
            self.targets[idx].tier = 0
            cmb_tier.setCurrentIndex(0)
        self._on_field(idx, "category", cat)

    def _on_mode_changed(self, idx: int, mode: str, spn: QSpinBox) -> None:
        spn.setEnabled(mode != "max")
        self._on_field(idx, "stop_mode", mode)

    def _move(self, idx: int, delta: int) -> None:
        new_idx = idx + delta
        if 0 <= idx < len(self.targets) and 0 <= new_idx < len(self.targets):
            self.targets[idx], self.targets[new_idx] = self.targets[new_idx], self.targets[idx]
            self.rebuild()
            self.changed.emit()

    def _delete(self, idx: int) -> None:
        if 0 <= idx < len(self.targets):
            self.targets.pop(idx)
            self.rebuild()
            self.changed.emit()
