"""Configuration persistence and headless PySide6 GUI smoke tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.adb_client import _decode_output, parse_mumu_manager_info  # noqa: E402
from src.config import AppConfig, default_enabled_tasks  # noqa: E402
from src.gui.main_window import MainWindow  # noqa: E402
from src.runner import plan_task_queue  # noqa: E402


def test_decode_output_utf8_and_gbk() -> None:
    msg = "由于目标计算机积极拒绝，无法连接。 (10061)"
    assert _decode_output(msg.encode("utf-8")) == msg
    assert _decode_output(msg.encode("gbk")) == msg


def test_parse_mumu_manager_info_single_and_multi() -> None:
    single = '{"adb_host_ip": "127.0.0.1", "adb_port": 16416, "is_android_started": true, "name": "MuMu模拟器12"}'
    res_single = parse_mumu_manager_info(single)
    assert len(res_single) == 1
    assert res_single[0]["serial"] == "127.0.0.1:16416"
    assert res_single[0]["started"] is True

    multi = (
        '{"0": {"adb_host_ip": "127.0.0.1", "adb_port": 16384, "is_android_started": false, "name": "主"}, '
        '"1": {"adb_host_ip": "127.0.0.1", "adb_port": 16416, "is_android_started": true, "name": "副"}}'
    )
    res_multi = parse_mumu_manager_info(multi)
    assert len(res_multi) == 2
    assert res_multi[0]["started"] is False
    assert res_multi[1]["serial"] == "127.0.0.1:16416"
    assert res_multi[1]["started"] is True


def test_config_roundtrip(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    cfg = AppConfig()
    cfg.bounty.location = "高架公路"
    cfg.bounty.stage = 7
    cfg.bounty.use_max = False
    cfg.bounty.count = 3
    cfg.scrimmage.academy = "歌赫娜"
    cfg.scrimmage.stage = 2
    cfg.hard_sweep.preset_tabs = [1, 2, 5]
    cfg.hard_sweep.use_target_mode = True
    cfg.hard_sweep.target_preset_tab = 4
    cfg.hard_sweep.pick_stage_index = 0
    cfg.hard_sweep.match_threshold = 0.82
    cfg.hard_sweep.batch_sweeps = 2
    from src.config import MaterialTargetConfig
    cfg.hard_sweep.targets = [
        MaterialTargetConfig(
            name="星野的神名文字",
            image_path="materials/library/eleph/hoshino.png",
            enabled=True,
            stop_mode="sweeps",
            target_count=3,
            category="eleph",
            tier=0,
        )
    ]
    cfg.normal_sweep.preset_tabs = [3, 4]
    cfg.normal_sweep.use_max = False
    cfg.normal_sweep.count = 5
    cfg.normal_material.preset_tab = 3
    cfg.normal_material.pick_stage_index = 2
    cfg.normal_material.match_threshold = 0.84
    cfg.normal_material.batch_sweeps = 4
    cfg.normal_material.targets = [
        MaterialTargetConfig(
            name="测试发卡",
            image_path="materials/test_pin.png",
            enabled=True,
            stop_mode="drops",
            target_count=10,
            primary_only=False,
            preferred_area=29,
            category="equipment",
            tier=10,
        )
    ]
    cfg.momotalk.max_chats = 12
    cfg.momotalk.skip_story = False
    cfg.story.include_mini = True
    cfg.story.include_group = False
    cfg.story.include_main = True
    cfg.story.max_episodes = 8
    cfg.schedule.priority_top_regions = 3
    cfg.cafe.visit_cafe2 = False
    cfg.save(cfg_file)

    loaded = AppConfig.load(cfg_file)
    assert loaded.adb.wait_timeout == 60.0
    assert loaded.bounty.location == "高架公路"
    assert loaded.bounty.stage == 7
    assert loaded.bounty.use_max is False
    assert loaded.bounty.count == 3
    assert loaded.scrimmage.academy == "歌赫娜"
    assert loaded.scrimmage.stage == 2
    assert loaded.hard_sweep.preset_tabs == [1, 2, 5]
    assert loaded.hard_sweep.use_target_mode is True
    assert loaded.hard_sweep.target_preset_tab == 4
    assert loaded.hard_sweep.pick_stage_index == 0
    assert loaded.hard_sweep.match_threshold == 0.82
    assert loaded.hard_sweep.batch_sweeps == 2
    assert len(loaded.hard_sweep.targets) == 1
    assert loaded.hard_sweep.targets[0].category == "eleph"
    assert loaded.hard_sweep.targets[0].tier == 0
    assert loaded.normal_sweep.preset_tabs == [3, 4]
    assert loaded.normal_sweep.use_max is False
    assert loaded.normal_sweep.count == 5
    assert loaded.normal_material.preset_tab == 3
    assert loaded.normal_material.pick_stage_index == 2
    assert loaded.normal_material.match_threshold == 0.84
    assert loaded.normal_material.batch_sweeps == 4
    assert len(loaded.normal_material.targets) == 1
    assert loaded.normal_material.targets[0].name == "测试发卡"
    assert loaded.normal_material.targets[0].stop_mode == "drops"
    assert loaded.normal_material.targets[0].target_count == 10
    assert loaded.normal_material.targets[0].primary_only is False
    assert loaded.normal_material.targets[0].preferred_area == 29
    assert loaded.normal_material.targets[0].category == "equipment"
    assert loaded.normal_material.targets[0].tier == 10
    assert loaded.momotalk.max_chats == 12
    assert loaded.momotalk.skip_story is False
    assert loaded.story.include_mini is True
    assert loaded.story.include_group is False
    assert loaded.story.include_main is True
    assert loaded.story.max_episodes == 8
    assert loaded.schedule.priority_top_regions == 3
    assert loaded.cafe.visit_cafe2 is False


def test_gui_main_window_offscreen(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    cfg_file = tmp_path / "gui_config.json"

    win = MainWindow(config_path=cfg_file)
    assert win.btn_scan_ports.text() == "扫描端口"
    assert win.btn_resume_current.text() == "检测并继续当前界面"
    assert win.cmb_bounty_loc.currentText() == "讲堂"
    assert win.cmb_scr_aca.currentText() == "千禧年"
    assert win.spn_sched_top_n.value() == 2
    assert win.hard_tab_checks[2].isChecked()
    assert not win.hard_tab_checks[1].isChecked()
    assert not win.chk_hard_target_mode.isChecked()
    assert win.cmb_hard_target_tab.currentData() == 3
    assert win.cmb_hard_pick_idx.currentData() == 1
    assert not win.task_checks["normal_sweep"].isChecked()
    assert not win.task_checks["normal_material"].isChecked()
    assert not win.task_checks["momotalk"].isChecked()
    assert not win.task_checks["story"].isChecked()
    assert "0.3.0" in win.windowTitle()
    assert win.cmb_mat_preset_tab.currentData() == 1
    assert win.cmb_mat_pick_idx.currentData() == 1
    assert win.task_checks["free_pack"].isChecked()
    assert win.normal_tab_checks[1].isChecked()
    assert win.spn_timeout.value() == 60.0

    # Modify UI controls and verify persistence to config.json
    win.cmb_bounty_loc.setCurrentText("沙漠铁路")
    win.cmb_bounty_stage.setCurrentIndex(4)  # stage 5
    win.spn_sched_top_n.setValue(4)
    win.hard_tab_checks[3].setChecked(True)
    win.chk_hard_target_mode.setChecked(True)
    win.cmb_hard_target_tab.setCurrentIndex(4)  # preset tab 5
    win.cmb_hard_pick_idx.setCurrentIndex(3)    # all available hard rows (0)
    win.normal_tab_checks[4].setChecked(True)
    win.chk_normal_max.setChecked(False)
    win.spn_normal_cnt.setValue(7)
    win.spn_momo_max.setValue(15)
    win.chk_story_group.setChecked(False)
    win.spn_story_max.setValue(9)
    win.cmb_mat_preset_tab.setCurrentIndex(3)  # preset tab 4
    win.cmb_mat_pick_idx.setCurrentIndex(1)    # pick 2nd stage
    win.spn_mat_threshold.setValue(0.85)
    win.spn_mat_batch.setValue(5)
    app.processEvents()

    reloaded = AppConfig.load(cfg_file)
    assert reloaded.bounty.location == "沙漠铁路"
    assert reloaded.bounty.stage == 5
    assert reloaded.schedule.priority_top_regions == 4
    assert reloaded.hard_sweep.preset_tabs == [2, 3]
    assert reloaded.hard_sweep.use_target_mode is True
    assert reloaded.hard_sweep.target_preset_tab == 5
    assert reloaded.hard_sweep.pick_stage_index == 0
    assert reloaded.normal_sweep.preset_tabs == [1, 4]
    assert reloaded.normal_sweep.use_max is False
    assert reloaded.normal_sweep.count == 7
    assert reloaded.normal_material.preset_tab == 4
    assert reloaded.normal_material.pick_stage_index == 2
    assert reloaded.normal_material.match_threshold == 0.85
    assert reloaded.normal_material.batch_sweeps == 5
    assert reloaded.momotalk.max_chats == 15
    assert reloaded.story.include_group is False
    assert reloaded.story.max_episodes == 9

    win.close()


def test_material_crop_dialog_offscreen(tmp_path: Path) -> None:
    import numpy as np
    from src.gui.material_crop_dialog import MaterialCropDialog

    _app = QApplication.instance() or QApplication([])
    dummy = np.full((1080, 1920, 3), 235, dtype=np.uint8)
    dlg = MaterialCropDialog(dummy, output_dir=tmp_path)
    dlg._on_rect_selected(210, 821, 110, 96)
    dlg.edit_name.setText("测试装备图纸")
    dlg._save_and_accept()
    assert dlg.saved_path is not None and dlg.saved_path.is_file()
    assert dlg.saved_name == "测试装备图纸"


def test_material_library_dialog_offscreen(tmp_path: Path) -> None:
    import numpy as np
    from src.gui.material_library_dialog import MaterialLibraryDialog
    from src.material_library import MaterialLibrary

    _app = QApplication.instance() or QApplication([])
    lib = MaterialLibrary(library_dir=tmp_path / "lib")
    dummy_card = np.full((148, 162, 3), 200, dtype=np.uint8)
    lib.save_item_with_image("T10_测试手表设计图", "测试手表设计图", "equipment", 10, dummy_card)
    lib.save_item_with_image("爱露的神名文字", "爱露的神名文字", "eleph", 0, dummy_card)

    dlg = MaterialLibraryDialog(library=lib, default_category="equipment")
    assert dlg.list_widget.count() == 1
    dlg.cmb_cat.setCurrentIndex(dlg.cmb_cat.findData("eleph"))
    assert dlg.list_widget.count() == 1
    dlg.close()


def test_plan_task_queue_state_aware() -> None:
    enabled = default_enabled_tasks()

    # Full run starting from PvP formation -> skips startup, puts pvp first
    q_pvp, det_pvp = plan_task_queue(enabled, "pvp_formation", resume_current_only=False)
    assert det_pvp == "pvp"
    assert q_pvp[0][0] == "pvp"
    assert all(tid != "startup" for tid, _ in q_pvp)

    # Resume current only from Cafe 2 -> runs ONLY cafe even if all tasks checked
    q_cafe_only, det_cafe = plan_task_queue(enabled, "cafe_2", resume_current_only=True)
    assert det_cafe == "cafe"
    assert [tid for tid, _ in q_cafe_only] == ["cafe"]

    # Starting on Campaign hub -> skips startup and runs campaign tasks before Lobby tasks
    q_camp, det_camp = plan_task_queue(enabled, "campaign", resume_current_only=False)
    assert det_camp is None
    assert q_camp[0][0] == "pvp"
    assert all(tid != "startup" for tid, _ in q_camp)

    # Unknown screen -> keeps startup first
    q_unk, det_unk = plan_task_queue(enabled, "unknown", resume_current_only=False)
    assert det_unk is None
    assert q_unk[0][0] == "startup"


def test_runtime_paths_source_mode() -> None:
    from src.paths import get_app_dir, get_resource_dir, is_frozen
    from src.vision import TEMPLATES_DIR

    assert not is_frozen()
    assert get_app_dir() == BASE_DIR
    assert get_resource_dir() == BASE_DIR
    assert TEMPLATES_DIR.is_dir()
    assert (TEMPLATES_DIR / "lobby_campaign.png").is_file()
