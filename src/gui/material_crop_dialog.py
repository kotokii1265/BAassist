"""Interactive dialog to crop a material template from a 1080p emulator screenshot."""

from __future__ import annotations

import datetime
import re
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..material_matcher import (
    DropSlot,
    extract_register_target_grid_slots,
    extract_stage_info_drop_slots,
)
from ..normal_drop_cache import get_materials_dir
from ..vision import is_register_target_open, is_stage_info_open, save_image


def _bgr_to_qpixmap(img: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\s]+', "_", (name or "").strip()).strip("_.")
    if not cleaned:
        cleaned = f"material_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    return cleaned


class _CropCanvas(QWidget):
    """Scaled screenshot canvas supporting both click-to-pick drop slots and free rectangle drag."""

    rect_selected = Signal(int, int, int, int)

    def __init__(self, image_bgr: np.ndarray, slots: List[DropSlot], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.img_h, self.img_w = image_bgr.shape[:2]
        self.base_pixmap = _bgr_to_qpixmap(image_bgr)
        self.slots = slots
        self.selected_rect: Optional[tuple[int, int, int, int]] = None
        self._dragging = False
        self._drag_start = QPoint()
        self._drag_cur = QPoint()
        self.setMinimumSize(760, 428)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def _display_rect(self) -> QRect:
        ww, wh = max(1, self.width()), max(1, self.height())
        scale = min(ww / float(self.img_w), wh / float(self.img_h))
        dw = max(1, int(round(self.img_w * scale)))
        dh = max(1, int(round(self.img_h * scale)))
        ox = (ww - dw) // 2
        oy = (wh - dh) // 2
        return QRect(ox, oy, dw, dh)

    def _widget_to_img(self, pt: QPoint) -> tuple[int, int]:
        dr = self._display_rect()
        nx = (pt.x() - dr.x()) / max(1.0, float(dr.width()))
        ny = (pt.y() - dr.y()) / max(1.0, float(dr.height()))
        ix = max(0, min(self.img_w - 1, int(round(nx * self.img_w))))
        iy = max(0, min(self.img_h - 1, int(round(ny * self.img_h))))
        return ix, iy

    def _img_to_widget_rect(self, x: int, y: int, w: int, h: int) -> QRect:
        dr = self._display_rect()
        sx = dr.width() / float(self.img_w)
        sy = dr.height() / float(self.img_h)
        return QRect(
            dr.x() + int(round(x * sx)),
            dr.y() + int(round(y * sy)),
            max(1, int(round(w * sx))),
            max(1, int(round(h * sy))),
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._dragging = True
        self._drag_start = event.position().toPoint()
        self._drag_cur = self._drag_start
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._dragging:
            return
        self._drag_cur = event.position().toPoint()
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self._dragging:
            return
        self._dragging = False
        end_pt = event.position().toPoint()
        dx = abs(end_pt.x() - self._drag_start.x())
        dy = abs(end_pt.y() - self._drag_start.y())

        # Single click inside an auto-detected drop slot picks that slot cleanly
        if dx < 8 and dy < 8 and self.slots:
            ix, iy = self._widget_to_img(end_pt)
            for s in self.slots:
                if s.x <= ix <= s.x + s.w and s.y <= iy <= s.y + s.h:
                    self.selected_rect = (s.x, s.y, s.w, s.h)
                    self.rect_selected.emit(s.x, s.y, s.w, s.h)
                    self.update()
                    return

        x1, y1 = self._widget_to_img(self._drag_start)
        x2, y2 = self._widget_to_img(end_pt)
        rx, ry = min(x1, x2), min(y1, y2)
        rw, rh = abs(x2 - x1), abs(y2 - y1)
        if rw >= 16 and rh >= 16:
            self.selected_rect = (rx, ry, rw, rh)
            self.rect_selected.emit(rx, ry, rw, rh)
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0F172A"))
        dr = self._display_rect()
        painter.drawPixmap(dr, self.base_pixmap)

        # Highlight auto-detected stage_info drop slots
        for s in self.slots:
            r = self._img_to_widget_rect(s.x, s.y, s.w, s.h)
            pen_color = QColor("#10B981") if s.is_primary else QColor("#3B82F6")
            painter.setPen(QPen(pen_color, 2, Qt.PenStyle.DashLine))
            painter.drawRect(r)
            tag = f"主{s.index}" if s.is_primary else f"副{s.index}"
            painter.fillRect(QRect(r.x(), max(0, r.y() - 18), 34, 18), pen_color)
            painter.setPen(QColor("#FFFFFF"))
            painter.drawText(QRect(r.x(), max(0, r.y() - 18), 34, 18), Qt.AlignmentFlag.AlignCenter, tag)

        # Current selection rectangle
        if self._dragging:
            x1, y1 = self._widget_to_img(self._drag_start)
            x2, y2 = self._widget_to_img(self._drag_cur)
            r = self._img_to_widget_rect(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
            painter.setPen(QPen(QColor("#F59E0B"), 2))
            painter.drawRect(r)
        elif self.selected_rect is not None:
            sx, sy, sw, sh = self.selected_rect
            r = self._img_to_widget_rect(sx, sy, sw, sh)
            painter.setPen(QPen(QColor("#EF4444"), 3))
            painter.drawRect(r)


class MaterialCropDialog(QDialog):
    """Modal dialog for picking a drop slot or cropping a custom region as a material PNG."""

    def __init__(
        self,
        screen_bgr: np.ndarray,
        output_dir: Optional[Path] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.screen_bgr = screen_bgr
        self.output_dir = Path(output_dir) if output_dir is not None else get_materials_dir()
        if is_register_target_open(screen_bgr):
            self.slots = extract_register_target_grid_slots(screen_bgr)
            slot_tip = "已检测到『目标选择』材料网格：可直接单击虚线框快速选中，或按住鼠标左键自由框选。"
        elif is_stage_info_open(screen_bgr):
            self.slots = extract_stage_info_drop_slots(screen_bgr)
            slot_tip = "已检测到『任务信息』掉落槽位：可直接单击绿色/蓝色虚线框快速选中，或按住鼠标左键自由框选。"
        else:
            self.slots = []
            slot_tip = "请按住鼠标左键在下方截图中拖拽框选目标材料图标。"
        self._selected_crop: Optional[np.ndarray] = None
        self.saved_path: Optional[Path] = None
        self.saved_name: str = ""

        self.setWindowTitle("框选/点选目标材料截图")
        self.resize(960, 640)

        root = QVBoxLayout(self)
        lbl_tip = QLabel(slot_tip)
        lbl_tip.setStyleSheet("color: #1E3A5F; font-weight: 600;")
        root.addWidget(lbl_tip)

        self.canvas = _CropCanvas(screen_bgr, self.slots, self)
        self.canvas.rect_selected.connect(self._on_rect_selected)
        root.addWidget(self.canvas, 1)

        bottom = QHBoxLayout()
        self.lbl_preview = QLabel("未选择")
        self.lbl_preview.setFixedSize(96, 84)
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setStyleSheet("border: 1px solid #CBD5E1; background: #F8FAFC;")
        bottom.addWidget(self.lbl_preview)

        form = QVBoxLayout()
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("材料名称:"))
        self.edit_name = QLineEdit()
        self.edit_name.setPlaceholderText("例如: T10发圈设计图")
        name_row.addWidget(self.edit_name, 1)
        form.addLayout(name_row)

        self.lbl_rect_info = QLabel("选区: 无")
        self.lbl_rect_info.setStyleSheet("color: #475569; font-weight: normal;")
        form.addWidget(self.lbl_rect_info)
        bottom.addLayout(form, 1)

        self.btn_save = QPushButton("保存并添加到列表")
        self.btn_save.setObjectName("PrimaryBtn")
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self._save_and_accept)
        btn_cancel = QPushButton("取消")
        btn_cancel.clicked.connect(self.reject)
        bottom.addWidget(self.btn_save)
        bottom.addWidget(btn_cancel)
        root.addLayout(bottom)

    def _on_rect_selected(self, x: int, y: int, w: int, h: int) -> None:
        crop = self.screen_bgr[y : y + h, x : x + w].copy()
        self._selected_crop = crop
        pix = _bgr_to_qpixmap(crop).scaled(
            88, 76, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.lbl_preview.setPixmap(pix)
        self.lbl_rect_info.setText(f"选区: x={x}, y={y}, w={w}, h={h}")
        self.btn_save.setEnabled(True)

    def _save_and_accept(self) -> None:
        if self._selected_crop is None:
            return
        name = self.edit_name.text().strip()
        if not name:
            name = f"材料_{datetime.datetime.now().strftime('%H%M%S')}"
        safe = _safe_filename(name)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.output_dir / f"{safe}.png"
        idx = 2
        while out_path.exists():
            out_path = self.output_dir / f"{safe}_{idx}.png"
            idx += 1
        try:
            save_image(out_path, self._selected_crop)
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", f"无法保存材料截图: {exc}")
            return
        self.saved_path = out_path
        self.saved_name = name
        self.accept()
