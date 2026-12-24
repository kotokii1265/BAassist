"""PySide6 Desktop GUI for BAassist (Schale light-blue/white theme)."""

from __future__ import annotations

import datetime
import html
import os
from pathlib import Path
from typing import Dict

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..adb_client import AdbClient, discover_adb, discover_mumu_devices
from ..config import (
    BASE_DIR,
    BOUNTY_LOCATIONS,
    COMMISSION_TYPES,
    DEFAULT_CONFIG_PATH,
    DEFAULT_DISABLED_TASKS,
    SCRIMMAGE_ACADEMIES,
    TASK_ORDER,
    AppConfig,
)
from ..ocr import format_ocr_summary, ocr_recognize
from ..state_machine import detect_global_popup
from ..vision import (
    analyze_schedule_grid,
    detect_cafe_head_symbols,
    detect_current_screen,
    match_template,
    save_image,
)
from .worker import DailyWorker

SCHALE_QSS = """
QMainWindow, QWidget {
    background-color: #F2F7FC;
    color: #1E293B;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QGroupBox {
    background-color: #FFFFFF;
    border: 1px solid #D5E4F2;
    border-radius: 8px;
    margin-top: 12px;
    padding: 10px 10px 8px 10px;
    font-weight: 600;
    color: #1D4ED8;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 6px;
    background-color: #FFFFFF;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #F8FBFF;
    border: 1px solid #CBD5E1;
    border-radius: 5px;
    padding: 4px 8px;
    min-height: 24px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #2B7DE9;
    background-color: #FFFFFF;
}
QPushButton {
    background-color: #E2EEF9;
    color: #1E3A5F;
    border: 1px solid #BDD6F2;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #CFE4F7;
}
QPushButton#PrimaryBtn {
    background-color: #2B7DE9;
    color: #FFFFFF;
    border: none;
    padding: 9px 16px;
    font-size: 14px;
}
QPushButton#PrimaryBtn:hover {
    background-color: #1D68CE;
}
QPushButton#PrimaryBtn:disabled {
    background-color: #93C5FD;
}
QPushButton#DangerBtn {
    background-color: #EF4444;
    color: #FFFFFF;
    border: none;
    padding: 9px 16px;
    font-size: 14px;
}
QPushButton#DangerBtn:hover {
    background-color: #DC2626;
}
QPushButton#DangerBtn:disabled {
    background-color: #FCA5A5;
}
QTabWidget::pane {
    background-color: #FFFFFF;
    border: 1px solid #D5E4F2;
    border-radius: 8px;
    padding: 6px;
}
QTabBar::tab {
    background-color: #E6EFF8;
    color: #334155;
    padding: 7px 14px;
    margin-right: 4px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #FFFFFF;
    color: #2B7DE9;
    border: 1px solid #D5E4F2;
    border-bottom: none;
}
QTextEdit {
    background-color: #0F172A;
    color: #E2E8F0;
    border: 1px solid #1E293B;
    border-radius: 6px;
    font-family: "Consolas", "Microsoft YaHei Mono", monospace;
    font-size: 12px;
    padding: 6px;
}
"""

LETTER_SUFFIXES = "ABCDEFGHIJKLMN"


def _stage_label(idx: int) -> str:
    letter = LETTER_SUFFIXES[idx - 1] if 1 <= idx <= len(LETTER_SUFFIXES) else str(idx)
    return f"{idx:02d} ({letter})"


class MainWindow(QMainWindow):
    """Main desktop GUI window for Blue Archive CN Official daily automation."""

    def __init__(self, config_path: Path = DEFAULT_CONFIG_PATH) -> None:
        super().__init__()
        self.config_path = config_path
        self.config = AppConfig.load(config_path)
        if not self.config.adb.adb_path or not Path(self.config.adb.adb_path).is_file():
            detected = discover_adb()
            if detected and detected != self.config.adb.adb_path:
                self.config.adb.adb_path = detected
                self.config.save(config_path)

        self.worker: DailyWorker | None = None
        self.task_checks: Dict[str, QCheckBox] = {}
        self.task_badges: Dict[str, QLabel] = {}
        self.hard_tab_checks: Dict[int, QCheckBox] = {}
        self.normal_tab_checks: Dict[int, QCheckBox] = {}
        self._loading_ui = False

        self.setWindowTitle("BAassist - 碧蓝档案国服官服日常助手 (MuMu 12 · 1080p)")
        self.resize(1060, 740)
        self.setStyleSheet(SCHALE_QSS)

        self._build_ui()
        self._load_config_to_ui()
        self.append_log("INFO", f"配置已加载: {self.config_path}")

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(12, 10, 12, 10)
        main_layout.setSpacing(8)

        # --- Top Bar: MuMu ADB Connection ---
        conn_box = QGroupBox("MuMu 12 连接配置")
        conn_layout = QHBoxLayout(conn_box)
        conn_layout.setSpacing(8)

        conn_layout.addWidget(QLabel("ADB 路径:"))
        self.edit_adb_path = QLineEdit()
        self.edit_adb_path.setMinimumWidth(260)
        self.edit_adb_path.editingFinished.connect(self._save_ui_to_config)
        conn_layout.addWidget(self.edit_adb_path, 2)

        btn_browse = QPushButton("浏览")
        btn_browse.clicked.connect(self._browse_adb)
        conn_layout.addWidget(btn_browse)

        btn_auto_adb = QPushButton("自动查找")
        btn_auto_adb.clicked.connect(self._auto_find_adb)
        conn_layout.addWidget(btn_auto_adb)

        conn_layout.addWidget(QLabel("设备地址:"))
        self.edit_serial = QLineEdit()
        self.edit_serial.setMaximumWidth(150)
        self.edit_serial.editingFinished.connect(self._save_ui_to_config)
        conn_layout.addWidget(self.edit_serial)

        self.btn_scan_ports = QPushButton("扫描端口")
        self.btn_scan_ports.clicked.connect(self._scan_mumu_devices)
        conn_layout.addWidget(self.btn_scan_ports)

        btn_test_conn = QPushButton("测试连接")
        btn_test_conn.clicked.connect(self._test_connection)
        conn_layout.addWidget(btn_test_conn)

        self.lbl_conn_status = QLabel("● 未测试")
        self.lbl_conn_status.setStyleSheet("color: #64748B; font-weight: 600;")
        conn_layout.addWidget(self.lbl_conn_status)
        main_layout.addWidget(conn_box)

        # --- Middle Splitter: Top (Tasks + Tabs) & Bottom (Log Console) ---
        v_splitter = QSplitter(Qt.Orientation.Vertical)
        top_container = QWidget()
        top_layout = QHBoxLayout(top_container)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(10)

        # Left Panel: Task Checklist & Controls
        left_box = QGroupBox("日常任务队列")
        left_layout = QVBoxLayout(left_box)
        left_layout.setSpacing(6)

        sel_row = QHBoxLayout()
        btn_all = QPushButton("全选")
        btn_all.clicked.connect(lambda: self._set_all_tasks(True))
        btn_none = QPushButton("全不选")
        btn_none.clicked.connect(lambda: self._set_all_tasks(False))
        sel_row.addWidget(btn_all)
        sel_row.addWidget(btn_none)
        left_layout.addLayout(sel_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        task_list_widget = QWidget()
        task_grid = QGridLayout(task_list_widget)
        task_grid.setContentsMargins(2, 2, 6, 2)
        task_grid.setVerticalSpacing(5)

        for row_idx, (task_id, task_name) in enumerate(TASK_ORDER):
            chk = QCheckBox(task_name)
            chk.stateChanged.connect(self._save_ui_to_config)
            badge = QLabel("待命")
            badge.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            badge.setStyleSheet("color: #64748B; font-size: 12px;")
            self.task_checks[task_id] = chk
            self.task_badges[task_id] = badge
            task_grid.addWidget(chk, row_idx, 0)
            task_grid.addWidget(badge, row_idx, 1)

        task_grid.setColumnStretch(0, 1)
        scroll.setWidget(task_list_widget)
        left_layout.addWidget(scroll, 1)

        ctrl_row = QHBoxLayout()
        self.btn_start = QPushButton("开始执行日常")
        self.btn_start.setObjectName("PrimaryBtn")
        self.btn_start.clicked.connect(lambda: self._start_tasks(False))

        self.btn_stop = QPushButton("停止")
        self.btn_stop.setObjectName("DangerBtn")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_tasks)

        ctrl_row.addWidget(self.btn_start, 2)
        ctrl_row.addWidget(self.btn_stop, 1)
        left_layout.addLayout(ctrl_row)

        self.btn_resume_current = QPushButton("检测并继续当前界面")
        self.btn_resume_current.clicked.connect(lambda: self._start_tasks(True))
        left_layout.addWidget(self.btn_resume_current)

        self.btn_diag = QPushButton("截取当前画面并识别测试")
        self.btn_diag.clicked.connect(self._capture_and_diagnose)
        left_layout.addWidget(self.btn_diag)

        top_layout.addWidget(left_box, 4)

        # Right Panel: Settings Tabs
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_tab_sweeps(), "悬赏 / 学院 / 委托")
        self.tabs.addTab(self._build_tab_hard_craft_pvp(), "扫荡 / 制造 / 竞技场")
        self.tabs.addTab(self._build_tab_schedule_cafe(), "日程 / 咖啡厅")
        self.tabs.addTab(self._build_tab_momotalk_story(), "桃信 / 剧情")
        self.tabs.addTab(self._build_tab_advanced(), "高级设置")
        top_layout.addWidget(self.tabs, 6)

        v_splitter.addWidget(top_container)

        # Bottom Panel: Live Log Console
        log_box = QGroupBox("运行日志")
        log_layout = QVBoxLayout(log_box)
        log_layout.setSpacing(6)

        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        log_layout.addWidget(self.log_view, 1)

        log_btn_row = QHBoxLayout()
        btn_clear_log = QPushButton("清空日志")
        btn_clear_log.clicked.connect(self.log_view.clear)
        btn_open_dir = QPushButton("打开项目目录")
        btn_open_dir.clicked.connect(self._open_base_dir)
        log_btn_row.addWidget(btn_clear_log)
        log_btn_row.addWidget(btn_open_dir)
        log_btn_row.addStretch(1)
        log_layout.addLayout(log_btn_row)

        v_splitter.addWidget(log_box)
        v_splitter.setStretchFactor(0, 3)
        v_splitter.setStretchFactor(1, 2)
        main_layout.addWidget(v_splitter, 1)

    def _build_tab_sweeps(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        # Bounty
        bounty_box = QGroupBox("悬赏通缉")
        bf = QGridLayout(bounty_box)
        self.cmb_bounty_loc = QComboBox()
        self.cmb_bounty_loc.addItems(BOUNTY_LOCATIONS)
        self.cmb_bounty_loc.currentIndexChanged.connect(self._save_ui_to_config)

        self.cmb_bounty_stage = QComboBox()
        for i in range(1, 11):
            self.cmb_bounty_stage.addItem(_stage_label(i), i)
        self.cmb_bounty_stage.currentIndexChanged.connect(self._save_ui_to_config)

        self.chk_bounty_max = QCheckBox("使用最大值 (全部票券)")
        self.chk_bounty_max.stateChanged.connect(self._on_max_toggled)
        self.spn_bounty_cnt = QSpinBox()
        self.spn_bounty_cnt.setRange(1, 30)
        self.spn_bounty_cnt.valueChanged.connect(self._save_ui_to_config)

        bf.addWidget(QLabel("地区:"), 0, 0)
        bf.addWidget(self.cmb_bounty_loc, 0, 1)
        bf.addWidget(QLabel("关卡:"), 0, 2)
        bf.addWidget(self.cmb_bounty_stage, 0, 3)
        bf.addWidget(self.chk_bounty_max, 1, 0, 1, 2)
        bf.addWidget(QLabel("指定次数:"), 1, 2)
        bf.addWidget(self.spn_bounty_cnt, 1, 3)
        layout.addWidget(bounty_box)

        # Scrimmage
        scr_box = QGroupBox("学院交流会")
        sf = QGridLayout(scr_box)
        self.cmb_scr_aca = QComboBox()
        self.cmb_scr_aca.addItems(SCRIMMAGE_ACADEMIES)
        self.cmb_scr_aca.currentIndexChanged.connect(self._save_ui_to_config)

        self.cmb_scr_stage = QComboBox()
        for i in range(1, 5):
            self.cmb_scr_stage.addItem(_stage_label(i), i)
        self.cmb_scr_stage.currentIndexChanged.connect(self._save_ui_to_config)

        self.chk_scr_max = QCheckBox("使用最大值 (全部票券)")
        self.chk_scr_max.stateChanged.connect(self._on_max_toggled)
        self.spn_scr_cnt = QSpinBox()
        self.spn_scr_cnt.setRange(1, 30)
        self.spn_scr_cnt.valueChanged.connect(self._save_ui_to_config)

        sf.addWidget(QLabel("学院:"), 0, 0)
        sf.addWidget(self.cmb_scr_aca, 0, 1)
        sf.addWidget(QLabel("关卡:"), 0, 2)
        sf.addWidget(self.cmb_scr_stage, 0, 3)
        sf.addWidget(self.chk_scr_max, 1, 0, 1, 2)
        sf.addWidget(QLabel("指定次数:"), 1, 2)
        sf.addWidget(self.spn_scr_cnt, 1, 3)
        layout.addWidget(scr_box)

        # Commission
        com_box = QGroupBox("特殊委托")
        cf = QGridLayout(com_box)
        self.cmb_com_type = QComboBox()
        self.cmb_com_type.addItems(COMMISSION_TYPES)
        self.cmb_com_type.currentIndexChanged.connect(self._save_ui_to_config)

        self.cmb_com_stage = QComboBox()
        for i in range(1, 15):
            self.cmb_com_stage.addItem(_stage_label(i), i)
        self.cmb_com_stage.currentIndexChanged.connect(self._save_ui_to_config)

        self.chk_com_max = QCheckBox("使用最大值")
        self.chk_com_max.stateChanged.connect(self._on_max_toggled)
        self.spn_com_cnt = QSpinBox()
        self.spn_com_cnt.setRange(1, 99)
        self.spn_com_cnt.valueChanged.connect(self._save_ui_to_config)

        cf.addWidget(QLabel("类型:"), 0, 0)
        cf.addWidget(self.cmb_com_type, 0, 1)
        cf.addWidget(QLabel("关卡:"), 0, 2)
        cf.addWidget(self.cmb_com_stage, 0, 3)
        cf.addWidget(self.chk_com_max, 1, 0, 1, 2)
        cf.addWidget(QLabel("指定次数:"), 1, 2)
        cf.addWidget(self.spn_com_cnt, 1, 3)
        layout.addWidget(com_box)

        layout.addStretch(1)
        return page

    def _build_tab_hard_craft_pvp(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        # Hard Quick Sweep
        hard_box = QGroupBox("困难一键快速战斗 (不含活动关扫荡)")
        hl = QVBoxLayout(hard_box)
        tab_row = QHBoxLayout()
        tab_row.addWidget(QLabel("勾选预设组:"))
        for i in range(1, 8):
            chk = QCheckBox(str(i))
            chk.stateChanged.connect(self._save_ui_to_config)
            self.hard_tab_checks[i] = chk
            tab_row.addWidget(chk)
        tab_row.addStretch(1)
        hl.addLayout(tab_row)

        self.chk_hard_max = QCheckBox("点击『最大值』(扫荡各关卡剩余全部次数)")
        self.chk_hard_max.stateChanged.connect(self._save_ui_to_config)
        hl.addWidget(self.chk_hard_max)
        layout.addWidget(hard_box)

        # Normal Quick Sweep
        norm_box = QGroupBox("普通一键快速战斗 (默认不勾选，与困难复用同一预设弹窗)")
        nl = QVBoxLayout(norm_box)
        ntab_row = QHBoxLayout()
        ntab_row.addWidget(QLabel("勾选预设组:"))
        for i in range(1, 8):
            chk = QCheckBox(str(i))
            chk.stateChanged.connect(self._save_ui_to_config)
            self.normal_tab_checks[i] = chk
            ntab_row.addWidget(chk)
        ntab_row.addStretch(1)
        nl.addLayout(ntab_row)

        ncnt_row = QHBoxLayout()
        self.chk_normal_max = QCheckBox("点击『最大值』(耗尽当前体力或上限)")
        self.chk_normal_max.stateChanged.connect(self._on_max_toggled)
        self.spn_normal_cnt = QSpinBox()
        self.spn_normal_cnt.setRange(1, 99)
        self.spn_normal_cnt.valueChanged.connect(self._save_ui_to_config)
        ncnt_row.addWidget(self.chk_normal_max)
        ncnt_row.addWidget(QLabel("指定次数:"))
        ncnt_row.addWidget(self.spn_normal_cnt)
        ncnt_row.addStretch(1)
        nl.addLayout(ncnt_row)
        layout.addWidget(norm_box)

        # Crafting
        craft_box = QGroupBox("制造工坊")
        crf = QGridLayout(craft_box)
        self.cmb_craft_preset = QComboBox()
        for i in range(1, 4):
            self.cmb_craft_preset.addItem(f"快速制造预设 {i}", i)
        self.cmb_craft_preset.currentIndexChanged.connect(self._save_ui_to_config)

        self.chk_craft_max = QCheckBox("使用最大值 (最多3个槽位)")
        self.chk_craft_max.stateChanged.connect(self._on_max_toggled)
        self.spn_craft_cnt = QSpinBox()
        self.spn_craft_cnt.setRange(1, 3)
        self.spn_craft_cnt.valueChanged.connect(self._save_ui_to_config)

        crf.addWidget(QLabel("预设标签页:"), 0, 0)
        crf.addWidget(self.cmb_craft_preset, 0, 1)
        crf.addWidget(self.chk_craft_max, 1, 0)
        crf.addWidget(QLabel("制造数量:"), 1, 1)
        crf.addWidget(self.spn_craft_cnt, 1, 2)
        layout.addWidget(craft_box)

        # PvP
        pvp_box = QGroupBox("战术对抗赛")
        pf = QGridLayout(pvp_box)
        self.spn_pvp_battles = QSpinBox()
        self.spn_pvp_battles.setRange(0, 5)
        self.spn_pvp_battles.valueChanged.connect(self._save_ui_to_config)

        self.cmb_pvp_slot = QComboBox()
        self.cmb_pvp_slot.addItem("第 1 个对手 (最靠上)", 1)
        self.cmb_pvp_slot.addItem("第 2 个对手", 2)
        self.cmb_pvp_slot.addItem("第 3 个对手", 3)
        self.cmb_pvp_slot.currentIndexChanged.connect(self._save_ui_to_config)

        self.chk_pvp_skip = QCheckBox("自动勾选『跳过对抗赛』")
        self.chk_pvp_skip.stateChanged.connect(self._save_ui_to_config)
        self.chk_pvp_claim = QCheckBox("自动领取时间奖励与每日奖励")
        self.chk_pvp_claim.stateChanged.connect(self._save_ui_to_config)

        pf.addWidget(QLabel("每日战斗次数 (0=只领奖):"), 0, 0)
        pf.addWidget(self.spn_pvp_battles, 0, 1)
        pf.addWidget(QLabel("目标顺位:"), 1, 0)
        pf.addWidget(self.cmb_pvp_slot, 1, 1)
        pf.addWidget(self.chk_pvp_skip, 2, 0, 1, 2)
        pf.addWidget(self.chk_pvp_claim, 3, 0, 1, 2)
        layout.addWidget(pvp_box)

        layout.addStretch(1)
        return page

    def _build_tab_schedule_cafe(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        sched_box = QGroupBox("日程表策略")
        sf = QFormLayout(sched_box)
        self.spn_sched_top_n = QSpinBox()
        self.spn_sched_top_n.setRange(1, 11)
        self.spn_sched_top_n.valueChanged.connect(self._save_ui_to_config)

        self.chk_sched_fallback = QCheckBox("优先地区票券未用完时，顺延后续地区继续执行")
        self.chk_sched_fallback.stateChanged.connect(self._save_ui_to_config)

        sched_note = QLabel("说明：在『全部日程』3×3 网格中自动识别粉色好感爱心并排除未拥有学生，按好感人数最多优先。")
        sched_note.setWordWrap(True)
        sched_note.setStyleSheet("color: #475569; font-weight: normal;")

        sf.addRow("优先最上面地区数量:", self.spn_sched_top_n)
        sf.addRow(self.chk_sched_fallback)
        sf.addRow(sched_note)
        layout.addWidget(sched_box)

        cafe_box = QGroupBox("咖啡厅策略")
        cf = QFormLayout(cafe_box)
        self.chk_cafe_visit2 = QCheckBox("访问 2号店并摸头 / 邀请")
        self.chk_cafe_visit2.stateChanged.connect(self._save_ui_to_config)

        self.chk_cafe_earnings = QCheckBox("自动领取咖啡厅收益 (体力/信用点)")
        self.chk_cafe_earnings.stateChanged.connect(self._save_ui_to_config)

        self.chk_cafe_invite = QCheckBox("冷却就绪时使用邀请券，并在学生到达后补摸头")
        self.chk_cafe_invite.stateChanged.connect(self._save_ui_to_config)

        self.spn_cafe1_slot = QSpinBox()
        self.spn_cafe1_slot.setRange(1, 5)
        self.spn_cafe1_slot.valueChanged.connect(self._save_ui_to_config)

        self.spn_cafe2_slot = QSpinBox()
        self.spn_cafe2_slot.setRange(1, 5)
        self.spn_cafe2_slot.valueChanged.connect(self._save_ui_to_config)

        cafe_note = QLabel("说明：仅点击头顶出现黄色三射线符号的学生，不盲点家具或无符号学生。")
        cafe_note.setWordWrap(True)
        cafe_note.setStyleSheet("color: #475569; font-weight: normal;")

        cf.addRow(self.chk_cafe_visit2)
        cf.addRow(self.chk_cafe_earnings)
        cf.addRow(self.chk_cafe_invite)
        cf.addRow("1号店邀请顺位 (第几行):", self.spn_cafe1_slot)
        cf.addRow("2号店邀请顺位 (第几行):", self.spn_cafe2_slot)
        cf.addRow(cafe_note)
        layout.addWidget(cafe_box)

        layout.addStretch(1)
        return page

    def _build_tab_momotalk_story(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        momo_box = QGroupBox("桃信清理 (默认不勾选)")
        mf = QFormLayout(momo_box)
        self.spn_momo_max = QSpinBox()
        self.spn_momo_max.setRange(0, 500)
        self.spn_momo_max.setSpecialValueText("0 (不限)")
        self.spn_momo_max.valueChanged.connect(self._save_ui_to_config)

        self.chk_momo_skip_story = QCheckBox("自动进入并跳过解锁的好感故事（领取青辉石）")
        self.chk_momo_skip_story.stateChanged.connect(self._save_ui_to_config)

        momo_note = QLabel("说明：按『未读』排序依次回复学生消息，若开启跳过好感故事会自动点击菜单→跳过→确认。")
        momo_note.setWordWrap(True)
        momo_note.setStyleSheet("color: #475569; font-weight: normal;")

        mf.addRow("单次最多推进段数:", self.spn_momo_max)
        mf.addRow(self.chk_momo_skip_story)
        mf.addRow(momo_note)
        layout.addWidget(momo_box)

        story_box = QGroupBox("剧情清理 (默认不勾选)")
        stf = QFormLayout(story_box)
        self.chk_story_mini = QCheckBox("清理『小故事』未读剧情")
        self.chk_story_mini.stateChanged.connect(self._save_ui_to_config)
        self.chk_story_group = QCheckBox("清理『社团故事』未读剧情")
        self.chk_story_group.stateChanged.connect(self._save_ui_to_config)
        self.chk_story_main = QCheckBox("清理『主线故事』未读剧情（自动跳过战斗关）")
        self.chk_story_main.stateChanged.connect(self._save_ui_to_config)

        self.spn_story_max = QSpinBox()
        self.spn_story_max.setRange(0, 500)
        self.spn_story_max.setSpecialValueText("0 (不限)")
        self.spn_story_max.valueChanged.connect(self._save_ui_to_config)

        story_note = QLabel("说明：仅处理带『新』标记的未读纯剧情关卡；遇到需要手动战斗的章节会自动跳过。")
        story_note.setWordWrap(True)
        story_note.setStyleSheet("color: #475569; font-weight: normal;")

        stf.addRow(self.chk_story_mini)
        stf.addRow(self.chk_story_group)
        stf.addRow(self.chk_story_main)
        stf.addRow("单次最多跳过话数:", self.spn_story_max)
        stf.addRow(story_note)
        layout.addWidget(story_box)

        layout.addStretch(1)
        return page

    def _build_tab_advanced(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        adv_box = QGroupBox("高级与超时设置")
        af = QFormLayout(adv_box)

        self.edit_pkg = QLineEdit()
        self.edit_pkg.editingFinished.connect(self._save_ui_to_config)

        self.spn_delay = QDoubleSpinBox()
        self.spn_delay.setRange(0.2, 5.0)
        self.spn_delay.setSingleStep(0.1)
        self.spn_delay.valueChanged.connect(self._save_ui_to_config)

        self.spn_timeout = QDoubleSpinBox()
        self.spn_timeout.setRange(5.0, 120.0)
        self.spn_timeout.setSingleStep(1.0)
        self.spn_timeout.valueChanged.connect(self._save_ui_to_config)

        af.addRow("官服包名:", self.edit_pkg)
        af.addRow("操作后默认等待 (秒):", self.spn_delay)
        af.addRow("单步界面等待超时 (秒):", self.spn_timeout)

        btn_save = QPushButton("立即保存配置到 config.json")
        btn_save.clicked.connect(self._manual_save)
        af.addRow(btn_save)

        layout.addWidget(adv_box)
        layout.addStretch(1)
        return page

    def _load_config_to_ui(self) -> None:
        self._loading_ui = True
        try:
            c = self.config
            self.edit_adb_path.setText(c.adb.adb_path)
            self.edit_serial.setText(c.adb.device_serial)
            self.edit_pkg.setText(c.adb.package_name)
            self.spn_delay.setValue(float(c.adb.action_delay))
            self.spn_timeout.setValue(float(c.adb.wait_timeout))

            for tid, chk in self.task_checks.items():
                chk.setChecked(c.enabled_tasks.get(tid, tid not in DEFAULT_DISABLED_TASKS))

            self.cmb_bounty_loc.setCurrentText(c.bounty.location)
            self.cmb_bounty_stage.setCurrentIndex(max(0, min(9, c.bounty.stage - 1)))
            self.chk_bounty_max.setChecked(c.bounty.use_max)
            self.spn_bounty_cnt.setValue(int(c.bounty.count))

            self.cmb_scr_aca.setCurrentText(c.scrimmage.academy)
            self.cmb_scr_stage.setCurrentIndex(max(0, min(3, c.scrimmage.stage - 1)))
            self.chk_scr_max.setChecked(c.scrimmage.use_max)
            self.spn_scr_cnt.setValue(int(c.scrimmage.count))

            self.cmb_com_type.setCurrentText(c.commission.req_type)
            self.cmb_com_stage.setCurrentIndex(max(0, min(13, c.commission.stage - 1)))
            self.chk_com_max.setChecked(c.commission.use_max)
            self.spn_com_cnt.setValue(int(c.commission.count))

            for idx, chk in self.hard_tab_checks.items():
                chk.setChecked(idx in c.hard_sweep.preset_tabs)
            self.chk_hard_max.setChecked(c.hard_sweep.use_max)

            for idx, chk in self.normal_tab_checks.items():
                chk.setChecked(idx in c.normal_sweep.preset_tabs)
            self.chk_normal_max.setChecked(c.normal_sweep.use_max)
            self.spn_normal_cnt.setValue(int(c.normal_sweep.count))

            self.cmb_craft_preset.setCurrentIndex(max(0, min(2, c.crafting.preset_tab - 1)))
            self.chk_craft_max.setChecked(c.crafting.use_max)
            self.spn_craft_cnt.setValue(int(c.crafting.count))

            self.spn_pvp_battles.setValue(int(c.pvp.battles))
            self.cmb_pvp_slot.setCurrentIndex(max(0, min(2, c.pvp.opponent_slot - 1)))
            self.chk_pvp_skip.setChecked(c.pvp.skip_battle)
            self.chk_pvp_claim.setChecked(c.pvp.claim_rewards)

            self.spn_sched_top_n.setValue(int(c.schedule.priority_top_regions))
            self.chk_sched_fallback.setChecked(c.schedule.fallback_other_regions)

            self.chk_cafe_visit2.setChecked(c.cafe.visit_cafe2)
            self.chk_cafe_earnings.setChecked(c.cafe.claim_earnings)
            self.chk_cafe_invite.setChecked(c.cafe.use_invite)
            self.spn_cafe1_slot.setValue(int(c.cafe.cafe1_invite_slot))
            self.spn_cafe2_slot.setValue(int(c.cafe.cafe2_invite_slot))

            self.spn_momo_max.setValue(int(c.momotalk.max_chats))
            self.chk_momo_skip_story.setChecked(c.momotalk.skip_story)
            self.chk_story_mini.setChecked(c.story.include_mini)
            self.chk_story_group.setChecked(c.story.include_group)
            self.chk_story_main.setChecked(c.story.include_main)
            self.spn_story_max.setValue(int(c.story.max_episodes))
        finally:
            self._loading_ui = False
        self._sync_spin_enabled_states()

    def _sync_spin_enabled_states(self) -> None:
        self.spn_bounty_cnt.setEnabled(not self.chk_bounty_max.isChecked())
        self.spn_scr_cnt.setEnabled(not self.chk_scr_max.isChecked())
        self.spn_com_cnt.setEnabled(not self.chk_com_max.isChecked())
        self.spn_normal_cnt.setEnabled(not self.chk_normal_max.isChecked())
        self.spn_craft_cnt.setEnabled(not self.chk_craft_max.isChecked())

    def _on_max_toggled(self) -> None:
        self._sync_spin_enabled_states()
        self._save_ui_to_config()

    def _save_ui_to_config(self) -> None:
        if self._loading_ui:
            return
        c = self.config
        c.adb.adb_path = self.edit_adb_path.text().strip()
        c.adb.device_serial = self.edit_serial.text().strip() or "127.0.0.1:16384"
        c.adb.package_name = self.edit_pkg.text().strip() or "com.RoamingStar.BlueArchive"
        c.adb.action_delay = float(self.spn_delay.value())
        c.adb.wait_timeout = float(self.spn_timeout.value())

        for tid, chk in self.task_checks.items():
            c.enabled_tasks[tid] = chk.isChecked()

        c.bounty.location = self.cmb_bounty_loc.currentText()
        c.bounty.stage = int(self.cmb_bounty_stage.currentData() or 10)
        c.bounty.use_max = self.chk_bounty_max.isChecked()
        c.bounty.count = int(self.spn_bounty_cnt.value())

        c.scrimmage.academy = self.cmb_scr_aca.currentText()
        c.scrimmage.stage = int(self.cmb_scr_stage.currentData() or 4)
        c.scrimmage.use_max = self.chk_scr_max.isChecked()
        c.scrimmage.count = int(self.spn_scr_cnt.value())

        c.commission.req_type = self.cmb_com_type.currentText()
        c.commission.stage = int(self.cmb_com_stage.currentData() or 14)
        c.commission.use_max = self.chk_com_max.isChecked()
        c.commission.count = int(self.spn_com_cnt.value())

        tabs = [idx for idx, chk in self.hard_tab_checks.items() if chk.isChecked()]
        c.hard_sweep.preset_tabs = tabs or [2]
        c.hard_sweep.use_max = self.chk_hard_max.isChecked()

        ntabs = [idx for idx, chk in self.normal_tab_checks.items() if chk.isChecked()]
        c.normal_sweep.preset_tabs = ntabs or [1]
        c.normal_sweep.use_max = self.chk_normal_max.isChecked()
        c.normal_sweep.count = int(self.spn_normal_cnt.value())

        c.crafting.preset_tab = int(self.cmb_craft_preset.currentData() or 1)
        c.crafting.use_max = self.chk_craft_max.isChecked()
        c.crafting.count = int(self.spn_craft_cnt.value())

        c.pvp.battles = int(self.spn_pvp_battles.value())
        c.pvp.opponent_slot = int(self.cmb_pvp_slot.currentData() or 1)
        c.pvp.skip_battle = self.chk_pvp_skip.isChecked()
        c.pvp.claim_rewards = self.chk_pvp_claim.isChecked()

        c.schedule.priority_top_regions = int(self.spn_sched_top_n.value())
        c.schedule.fallback_other_regions = self.chk_sched_fallback.isChecked()

        c.cafe.visit_cafe2 = self.chk_cafe_visit2.isChecked()
        c.cafe.claim_earnings = self.chk_cafe_earnings.isChecked()
        c.cafe.use_invite = self.chk_cafe_invite.isChecked()
        c.cafe.cafe1_invite_slot = int(self.spn_cafe1_slot.value())
        c.cafe.cafe2_invite_slot = int(self.spn_cafe2_slot.value())

        c.momotalk.max_chats = int(self.spn_momo_max.value())
        c.momotalk.skip_story = self.chk_momo_skip_story.isChecked()
        c.story.include_mini = self.chk_story_mini.isChecked()
        c.story.include_group = self.chk_story_group.isChecked()
        c.story.include_main = self.chk_story_main.isChecked()
        c.story.max_episodes = int(self.spn_story_max.value())

        c.save(self.config_path)

    def _manual_save(self) -> None:
        self._save_ui_to_config()
        self.append_log("OK", f"配置已保存至 {self.config_path}")

    def _set_all_tasks(self, checked: bool) -> None:
        self._loading_ui = True
        try:
            for chk in self.task_checks.values():
                chk.setChecked(checked)
        finally:
            self._loading_ui = False
        self._save_ui_to_config()

    def _browse_adb(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 MuMu adb.exe",
            self.edit_adb_path.text() or r"D:\MuMu Player 12\shell",
            "可执行文件 (*.exe);;所有文件 (*.*)",
        )
        if path:
            self.edit_adb_path.setText(path)
            self._save_ui_to_config()

    def _auto_find_adb(self) -> None:
        found = discover_adb("")
        self.edit_adb_path.setText(found)
        self._save_ui_to_config()
        self.append_log("INFO", f"ADB 路径设为: {found}")

    def _scan_mumu_devices(self) -> None:
        self._save_ui_to_config()
        self.append_log("INFO", "正在扫描 MuMu 12 运行实例与 ADB 端口...")
        serials, notes = discover_mumu_devices(self.config.adb.adb_path)
        for note in notes:
            self.append_log("INFO", note)
        if serials:
            self.edit_serial.setText(serials[0])
            self._save_ui_to_config()
            self.append_log("OK", f"扫描到可用设备: {', '.join(serials)}（已填入 {serials[0]}）")
            self._test_connection()
        else:
            self.lbl_conn_status.setText("● 未发现设备")
            self.lbl_conn_status.setStyleSheet("color: #DC2626; font-weight: 600;")
            self.append_log(
                "WARN",
                "未扫描到在线的 MuMu 12 设备。请确认 MuMu 12 已启动到桌面，并在『设置中心 -> 其他』开启『ADB 调试』。",
            )

    def _sync_discovered_serial(self, adb: AdbClient) -> None:
        if adb.serial and adb.serial != self.edit_serial.text().strip():
            self.edit_serial.setText(adb.serial)
            self._save_ui_to_config()

    def _test_connection(self) -> None:
        self._save_ui_to_config()
        adb = AdbClient(self.config.adb.adb_path, self.config.adb.device_serial)
        ok, msg = adb.connect()
        if ok:
            self._sync_discovered_serial(adb)
            self.lbl_conn_status.setText("● 已连接")
            self.lbl_conn_status.setStyleSheet("color: #16A34A; font-weight: 600;")
            self.append_log("OK", msg)
        else:
            self.lbl_conn_status.setText("● 未连接")
            self.lbl_conn_status.setStyleSheet("color: #DC2626; font-weight: 600;")
            self.append_log("ERROR", msg)

    def _capture_and_diagnose(self) -> None:
        self._save_ui_to_config()
        adb = AdbClient(self.config.adb.adb_path, self.config.adb.device_serial)
        ok, msg = adb.connect()
        if not ok:
            self.append_log("ERROR", msg)
            return
        self._sync_discovered_serial(adb)
        try:
            screen = adb.screencap()
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = BASE_DIR / "logs" / "captures" / f"capture_{ts}.png"
            save_image(out_path, screen)
            scr_name = detect_current_screen(screen)
            self.append_log("OK", f"已截图保存: {out_path} | 识别界面: {scr_name}")
            ocr_boxes = ocr_recognize(screen, min_score=0.50)
            self.append_log("INFO", f"OCR文字识别: {format_ocr_summary(ocr_boxes, limit=14)}")
            popup_act = detect_global_popup(screen, cur_screen=scr_name)
            if popup_act is not None:
                self.append_log("INFO", f"弹窗拦截建议: {popup_act.detail} -> ({popup_act.tap_x}, {popup_act.tap_y})")

            if scr_name in ("cafe", "cafe_1", "cafe_2"):
                syms = detect_cafe_head_symbols(screen)
                desc = ", ".join(f"({s.x},{s.y})[{s.score:.2f}]" for s in syms)
                self.append_log("INFO", f"咖啡厅检测到头顶符号 {len(syms)} 个: {desc or '无'}")
            elif scr_name == "schedule_all" or match_template(screen, "modal_all_schedules", roi=(800, 100, 320, 110), threshold=0.78).found:
                cards = analyze_schedule_grid(screen)
                open_info = ", ".join(
                    f"({c.row + 1},{c.col + 1})={c.hearts}人" for c in cards if c.available
                )
                self.append_log("INFO", f"全部日程可用教室: {open_info or '无'}")
        except Exception as exc:
            self.append_log("ERROR", f"截图识别失败: {exc}")

    def _start_tasks(self, resume_current_only: bool = False) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        self._save_ui_to_config()
        for tid, badge in self.task_badges.items():
            badge.setText("待命" if (resume_current_only or self.config.enabled_tasks.get(tid, True)) else "跳过")
            badge.setStyleSheet("color: #64748B; font-size: 12px;")

        self.btn_start.setEnabled(False)
        self.btn_resume_current.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_diag.setEnabled(False)

        self.worker = DailyWorker(self.config, resume_current_only=resume_current_only, parent=self)
        self.worker.log_signal.connect(self.append_log)
        self.worker.status_signal.connect(self._update_task_badge)
        self.worker.finished_signal.connect(self._on_worker_finished)
        self.worker.start()

    def _stop_tasks(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.request_stop()
            self.append_log("WARN", "正在请求停止当前任务，请稍候...")
            self.btn_stop.setEnabled(False)

    def _on_worker_finished(self, ok: bool) -> None:
        self.btn_start.setEnabled(True)
        self.btn_resume_current.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_diag.setEnabled(True)
        self.worker = None

    def _update_task_badge(self, task_id: str, status: str) -> None:
        badge = self.task_badges.get(task_id)
        if badge is None:
            return
        color_map = {
            "运行中": "#2563EB",
            "已完成": "#16A34A",
            "失败": "#DC2626",
            "异常跳过": "#D97706",
            "已停止": "#D97706",
            "跳过": "#94A3B8",
        }
        color = color_map.get(status, "#64748B")
        badge.setText(status)
        badge.setStyleSheet(f"color: {color}; font-weight: 600; font-size: 12px;")

    def append_log(self, level: str, message: str) -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        color_map = {
            "INFO": "#93C5FD",
            "OK": "#4ADE80",
            "WARN": "#FBBF24",
            "ERROR": "#F87171",
        }
        color = color_map.get(level, "#E2E8F0")
        safe_msg = html.escape(message)
        self.log_view.append(
            f'<span style="color:#64748B;">[{ts}]</span> '
            f'<span style="color:{color};font-weight:600;">[{level}]</span> '
            f'<span style="color:#E2E8F0;">{safe_msg}</span>'
        )

    def _open_base_dir(self) -> None:
        os.startfile(str(BASE_DIR))

    def closeEvent(self, event) -> None:
        if self.worker is not None and self.worker.isRunning():
            reply = QMessageBox.question(
                self,
                "确认退出",
                "日常任务仍在执行中，确定要停止并退出吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.worker.request_stop()
            self.worker.wait(3000)
        self._save_ui_to_config()
        event.accept()
