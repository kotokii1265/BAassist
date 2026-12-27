"""Modal dialog to browse and pick items from the local BAassist MaterialLibrary."""

from __future__ import annotations

from typing import List, Optional

import cv2
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..material_library import LibraryMaterial, MaterialLibrary
from ..vision import load_image

_CAT_LABELS = {
    "all": "全部分类",
    "equipment": "装备设计图",
    "eleph": "神名文字",
    "material": "材料/其他",
}


def _bgr_to_thumb(path_obj, size: int = 52) -> Optional[QPixmap]:
    if not path_obj.is_file():
        return None
    try:
        bgr = load_image(path_obj)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        return QPixmap.fromImage(qimg).scaled(
            size,
            size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
    except Exception:
        return None


class MaterialLibraryDialog(QDialog):
    """Picker dialog displaying MaterialLibrary entries with category, tier, and text filters."""

    def __init__(
        self,
        library: Optional[MaterialLibrary] = None,
        default_category: str = "all",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.library = library if library is not None else MaterialLibrary()
        self.selected_items: List[LibraryMaterial] = []

        self.setWindowTitle("从本地素材库选择目标材料")
        self.resize(760, 560)

        root = QVBoxLayout(self)
        bar = QHBoxLayout()

        bar.addWidget(QLabel("分类:"))
        self.cmb_cat = QComboBox()
        for key in ("all", "equipment", "eleph", "material"):
            self.cmb_cat.addItem(_CAT_LABELS[key], key)
        idx = max(0, self.cmb_cat.findData(default_category))
        self.cmb_cat.setCurrentIndex(idx)
        self.cmb_cat.currentIndexChanged.connect(self._refresh_list)
        bar.addWidget(self.cmb_cat)

        bar.addWidget(QLabel("阶数:"))
        self.cmb_tier = QComboBox()
        self.cmb_tier.addItem("全部阶数", 0)
        for t in range(10, 0, -1):
            self.cmb_tier.addItem(f"T{t}", t)
        self.cmb_tier.currentIndexChanged.connect(self._refresh_list)
        bar.addWidget(self.cmb_tier)

        self.edit_query = QLineEdit()
        self.edit_query.setPlaceholderText("搜索名称，例如: 手表 / 爱露 / T10")
        self.edit_query.textChanged.connect(self._refresh_list)
        bar.addWidget(self.edit_query, 1)

        btn_import_legacy = QPushButton("导入旧截图")
        btn_import_legacy.clicked.connect(self._import_legacy)
        bar.addWidget(btn_import_legacy)
        root.addLayout(bar)

        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list_widget.setIconSize(self.list_widget.iconSize().expandedTo(self.sizeHint()) if False else self.list_widget.iconSize())
        from PySide6.QtCore import QSize

        self.list_widget.setIconSize(QSize(52, 48))
        self.list_widget.setSpacing(3)
        self.list_widget.itemDoubleClicked.connect(lambda _item: self._accept_selected())
        root.addWidget(self.list_widget, 1)

        self.lbl_count = QLabel("共 0 项")
        self.lbl_count.setStyleSheet("color: #475569;")

        footer = QHBoxLayout()
        footer.addWidget(self.lbl_count)
        footer.addStretch(1)
        btn_ok = QPushButton("添加到目标列表")
        btn_ok.setObjectName("PrimaryBtn")
        btn_ok.clicked.connect(self._accept_selected)
        btn_cancel = QPushButton("取消")
        btn_cancel.clicked.connect(self.reject)
        footer.addWidget(btn_ok)
        footer.addWidget(btn_cancel)
        root.addLayout(footer)

        self._refresh_list()

    def _import_legacy(self) -> None:
        self.library.import_legacy_materials()
        self._refresh_list()

    def _refresh_list(self) -> None:
        cat = str(self.cmb_cat.currentData() or "all")
        tier = int(self.cmb_tier.currentData() or 0)
        query = self.edit_query.text().strip()
        items = self.library.list_items(
            category=None if cat == "all" else cat,
            tier=tier if tier > 0 else None,
            query=query,
        )
        self.list_widget.clear()
        for entry in items:
            cat_name = _CAT_LABELS.get(entry.category, entry.category)
            tier_tag = f"T{entry.tier}" if entry.tier > 0 else "-"
            label = f"{entry.name}   [{cat_name} | 阶数: {tier_tag}]"
            li = QListWidgetItem(label)
            li.setData(Qt.ItemDataRole.UserRole, entry.id)
            pix = _bgr_to_thumb(self.library.resolve_image_path(entry), size=48)
            if pix is not None:
                from PySide6.QtGui import QIcon

                li.setIcon(QIcon(pix))
            self.list_widget.addItem(li)
        self.lbl_count.setText(f"共 {len(items)} 项（素材库总计 {self.library.count()} 项）")

    def _accept_selected(self) -> None:
        picked: List[LibraryMaterial] = []
        for li in self.list_widget.selectedItems():
            item_id = str(li.data(Qt.ItemDataRole.UserRole) or "")
            entry = self.library.get_item(item_id)
            if entry is not None:
                picked.append(entry)
        self.selected_items = picked
        if picked:
            self.accept()
