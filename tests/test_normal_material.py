"""Unit and offline FSM tests for BAassist v0.3.0 normal_material (Quick Sweep preset mode)."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import List

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import AppConfig, MaterialTargetConfig  # noqa: E402
from src.material_matcher import (  # noqa: E402
    DropSlot,
    REGISTER_GRID_SLOT_H,
    REGISTER_GRID_SLOT_W,
    REGISTER_GRID_START_X,
    REGISTER_GRID_START_Y,
    REGISTER_GRID_STEP_X,
    REGISTER_GRID_STEP_Y,
    STAGE_INFO_SLOT_H,
    STAGE_INFO_SLOT_START_X,
    STAGE_INFO_SLOT_STEP_X,
    STAGE_INFO_SLOT_W,
    STAGE_INFO_SLOT_Y,
    SWEEP_DONE_GRID_START_X,
    SWEEP_DONE_GRID_START_Y,
    SWEEP_DONE_SLOT_H,
    SWEEP_DONE_SLOT_W,
    count_material_in_sweep_done,
    extract_register_target_grid_slots,
    extract_stage_info_drop_slots,
    find_selected_register_cells,
    match_material_in_register_grid,
    match_material_in_slot,
    match_material_in_stage_info,
    prepare_material_template,
)
from src.navigator import Navigator  # noqa: E402
from src.normal_drop_cache import NormalDropCache  # noqa: E402
from src.ocr import TextBox, set_ocr_backend  # noqa: E402
from src.tasks.normal_material import (  # noqa: E402
    DISP_CONFIRM_BTN_XY,
    DISP_EQUIP_CHK_XY,
    DISP_RESET_BTN_XY,
    QS_CLEAR_SELECT_XY,
    QS_MINUS_BTN_XY,
    QS_PLUS_BTN_XY,
    QS_REGISTER_TARGET_XY,
    QS_START_BTN_XY,
    REG_CONFIRM_BTN_XY,
    REG_FILTER_BTN_XY,
    REG_SORT_BTN_XY,
    run_normal_material,
)
from src.vision import (  # noqa: E402
    HARD_SWEEP_ROW_YS,
    detect_quick_sweep_available_rows,
    is_stage_info_open,
    save_image,
)


def _make_blueprint_card(
    item_bgr: tuple[int, int, int],
    shape: str = "circle",
    badge_text: str = "x1",
    size: tuple[int, int] = (STAGE_INFO_SLOT_H, STAGE_INFO_SLOT_W),
    selected: bool = False,
) -> np.ndarray:
    """Synthesize a realistic blueprint card (scalable between 110x96 and 150x134)."""
    card = np.full((STAGE_INFO_SLOT_H, STAGE_INFO_SLOT_W, 3), 248, dtype=np.uint8)
    cv2.rectangle(card, (2, 2), (107, 93), (150, 155, 160), 2)
    cv2.rectangle(card, (16, 14), (92, 72), (185, 110, 35), -1)
    cv2.rectangle(card, (20, 10), (86, 62), (244, 245, 247), -1)
    cv2.rectangle(card, (20, 10), (86, 62), (200, 200, 200), 1)
    if shape == "circle":
        cv2.circle(card, (53, 36), 15, item_bgr, -1)
        cv2.rectangle(card, (42, 48), (64, 54), (40, 40, 40), -1)
    elif shape == "bag":
        cv2.rectangle(card, (38, 22), (68, 52), item_bgr, -1)
        cv2.rectangle(card, (43, 18), (63, 24), (35, 35, 35), 2)
    elif shape == "watch":
        cv2.ellipse(card, (53, 36), (12, 16), 25, 0, 360, (45, 45, 45), -1)
        cv2.rectangle(card, (46, 28), (60, 44), item_bgr, -1)
    if badge_text:
        cv2.putText(card, badge_text, (62, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (45, 55, 70), 2)
    if size != (STAGE_INFO_SLOT_H, STAGE_INFO_SLOT_W):
        card = cv2.resize(card, (size[1], size[0]), interpolation=cv2.INTER_CUBIC)
    if selected:
        # Bright green checkmark badge in top-right corner
        cv2.circle(card, (card.shape[1] - 20, 20), 13, (60, 215, 95), -1)
    return card


def _make_register_screen(cards: List[np.ndarray]) -> np.ndarray:
    """Create a synthetic 1080p '目标选择' screen with cards placed in the 6x3 grid."""
    screen = np.full((1080, 1920, 3), 248, dtype=np.uint8)
    for idx, card in enumerate(cards[:18]):
        r = idx // 6
        c = idx % 6
        x = REGISTER_GRID_START_X + c * REGISTER_GRID_STEP_X
        y = REGISTER_GRID_START_Y + r * REGISTER_GRID_STEP_Y
        resized = cv2.resize(card, (REGISTER_GRID_SLOT_W, REGISTER_GRID_SLOT_H))
        screen[y : y + REGISTER_GRID_SLOT_H, x : x + REGISTER_GRID_SLOT_W] = resized
    return screen


def _make_quick_sweep_screen(
    available_count: int = 3,
    checked_indices: set[int] | None = None,
    start_yellow: bool = True,
) -> np.ndarray:
    """Create a synthetic 1080p '一键快速战斗' screen with row brightness & checkboxes."""
    checked = checked_indices or set()
    screen = np.full((1080, 1920, 3), 242, dtype=np.uint8)
    for idx, y in enumerate(HARD_SWEEP_ROW_YS):
        if idx < available_count:
            # Bright unlocked row with varied left text texture
            screen[y - 40 : y + 40, 90:450] = (232, 232, 232)
            cv2.putText(screen, f"29-{idx + 1}", (110, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 50, 70), 2)
            if idx in checked:
                screen[y - 18 : y + 18, 1756:1798] = (235, 180, 60)  # blue checked box
            else:
                screen[y - 18 : y + 18, 1756:1798] = (254, 254, 254)
        else:
            # Dimmed locked row
            screen[y - 40 : y + 40, 90:450] = (70, 70, 70)
            cv2.putText(screen, f"19-{idx + 1}", (110, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (120, 120, 120), 2)
            screen[y - 18 : y + 18, 1756:1798] = (74, 74, 74)
    if start_yellow:
        screen[855:945, 1490:1850] = (80, 225, 250)  # active BA yellow button in BGR
    else:
        screen[855:945, 1490:1850] = (180, 180, 180)
    return screen


def test_material_matcher_same_badge_invariant_and_tier_color_rejection() -> None:
    pink_pin = _make_blueprint_card((200, 70, 230), shape="circle", badge_text="x1")
    pink_pin_x5 = _make_blueprint_card((200, 70, 230), shape="circle", badge_text="x5")
    gold_pin = _make_blueprint_card((30, 210, 245), shape="circle", badge_text="x1")
    blue_bag = _make_blueprint_card((220, 130, 40), shape="bag", badge_text="x1")

    ok_same, sc_same, bgr_same, hsv_same = match_material_in_slot(pink_pin_x5, pink_pin, threshold=0.80)
    assert ok_same is True and sc_same >= 0.94 and bgr_same >= 0.95 and hsv_same >= 0.95

    ok_tier, sc_tier, _bgr_t, _hsv_t = match_material_in_slot(gold_pin, pink_pin, threshold=0.80)
    assert ok_tier is False and sc_tier < 0.80

    ok_diff, sc_diff, _bgr_d, _hsv_d = match_material_in_slot(blue_bag, pink_pin, threshold=0.80)
    assert ok_diff is False and sc_diff < 0.78


def test_register_grid_extraction_checkmark_and_cross_size_match() -> None:
    old_sel = _make_blueprint_card((220, 130, 40), shape="bag", size=(REGISTER_GRID_SLOT_H, REGISTER_GRID_SLOT_W), selected=True)
    gold_watch = _make_blueprint_card((30, 210, 245), shape="watch", size=(REGISTER_GRID_SLOT_H, REGISTER_GRID_SLOT_W))
    pink_watch = _make_blueprint_card((200, 70, 230), shape="watch", size=(REGISTER_GRID_SLOT_H, REGISTER_GRID_SLOT_W))
    reg_screen = _make_register_screen([old_sel, gold_watch, pink_watch])

    slots = extract_register_target_grid_slots(reg_screen)
    assert len(slots) == 3

    selected = find_selected_register_cells(reg_screen)
    assert len(selected) == 1 and selected[0].index == 0

    # Template taken from 110x96 '任务信息' card MUST match 150x134 '目标选择' pink watch (slot 2), not gold watch (slot 1)
    tmpl_from_stage_info = _make_blueprint_card((200, 70, 230), shape="watch")
    m = match_material_in_register_grid(reg_screen, tmpl_from_stage_info, threshold=0.78)
    assert m.found is True
    assert m.slot_index == 2
    assert m.score >= 0.82


def test_material_matcher_primary_only_and_free_crop() -> None:
    card0 = _make_blueprint_card((220, 130, 40), shape="bag")
    card1 = _make_blueprint_card((200, 70, 230), shape="circle")
    card2 = _make_blueprint_card((40, 200, 90), shape="watch")
    screen = np.full((1080, 1920, 3), 245, dtype=np.uint8)
    for i, card in enumerate([card0, card1, card2]):
        sx = STAGE_INFO_SLOT_START_X + i * STAGE_INFO_SLOT_STEP_X
        screen[STAGE_INFO_SLOT_Y : STAGE_INFO_SLOT_Y + STAGE_INFO_SLOT_H, sx : sx + STAGE_INFO_SLOT_W] = card

    slots = extract_stage_info_drop_slots(screen)
    assert len(slots) == 3 and slots[0].is_primary is True and slots[1].is_primary is False

    assert match_material_in_stage_info(screen, card1, threshold=0.80, primary_only=True).found is False
    m_any = match_material_in_stage_info(screen, card1, threshold=0.80, primary_only=False)
    assert m_any.found is True and m_any.slot_index == 1

    tight_crop = prepare_material_template(card2[14:60, 26:80])
    m_crop = match_material_in_stage_info(screen, tight_crop, threshold=0.80, primary_only=False)
    assert m_crop.found is True and m_crop.slot_index == 2


def test_count_material_in_sweep_done_with_ocr() -> None:
    target = _make_blueprint_card((200, 70, 230), shape="circle")
    screen = np.full((1080, 1920, 3), 245, dtype=np.uint8)
    screen[
        SWEEP_DONE_GRID_START_Y : SWEEP_DONE_GRID_START_Y + SWEEP_DONE_SLOT_H,
        SWEEP_DONE_GRID_START_X : SWEEP_DONE_GRID_START_X + SWEEP_DONE_SLOT_W,
    ] = cv2.resize(target, (SWEEP_DONE_SLOT_W, SWEEP_DONE_SLOT_H))
    set_ocr_backend(lambda _img: [TextBox("X3", "x3", 0.98, 10, 10, 20, 20)])
    try:
        assert count_material_in_sweep_done(screen, target, threshold=0.75) == 3
    finally:
        set_ocr_backend(None)


def test_detect_quick_sweep_available_rows() -> None:
    scr = _make_quick_sweep_screen(available_count=2, checked_indices={1})
    assert detect_quick_sweep_available_rows(scr) == [(460, False), (583, True)]


def test_read_quick_sweep_count_dark_box_real_ocr() -> None:
    from src.vision import read_quick_sweep_count

    scr = np.full((1080, 1920, 3), 240, dtype=np.uint8)
    # Dark slate box with crisp white digit '2' (matching live Quick Sweep counter box)
    cv2.rectangle(scr, (945, 855), (1075, 920), (89, 77, 66), -1)
    cv2.putText(scr, "2", (992, 905), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (250, 250, 250), 3)
    assert read_quick_sweep_count(scr) == 2


def test_normal_drop_cache_roundtrip_rank_invalidate_clear(tmp_path: Path) -> None:
    cache = NormalDropCache(cache_dir=tmp_path / "stage_cache")
    target = _make_blueprint_card((200, 70, 230), shape="circle")
    other = _make_blueprint_card((220, 130, 40), shape="bag")
    cache.record_stage(28, 3, [DropSlot(0, 210, 821, 110, 96, True, other), DropSlot(1, 315, 821, 110, 96, False, target)])
    cache.record_stage(29, 2, [DropSlot(0, 210, 821, 110, 96, True, target), DropSlot(1, 315, 821, 110, 96, False, other)])
    assert cache.stage_count() == 2
    reloaded = NormalDropCache(cache_dir=tmp_path / "stage_cache")
    hits = reloaded.find_matching_stages(target, threshold=0.80, primary_only=True)
    assert len(hits) == 1 and (hits[0].area, hits[0].stage) == (29, 2)
    reloaded.invalidate_stage(29, 2)
    assert reloaded.stage_count() == 1
    reloaded.clear()
    assert reloaded.stage_count() == 0


def test_is_stage_info_open_matches_high_normal_header() -> None:
    from src.vision import get_template

    tmpl = get_template("modal_stage_info")
    th, tw = tmpl.shape[:2]
    normal_screen = np.full((1080, 1920, 3), 240, dtype=np.uint8)
    normal_screen[119 : 119 + th, 845 : 845 + tw] = tmpl
    assert is_stage_info_open(normal_screen) is True

    bounty_screen = np.full((1080, 1920, 3), 240, dtype=np.uint8)
    bounty_screen[175 : 175 + th, 845 : 845 + tw] = tmpl
    assert is_stage_info_open(bounty_screen) is True


class _FakeAdb:
    def __init__(self, handler) -> None:
        self.handler = handler
        self.taps: List[tuple[int, int]] = []
        self.swipes: List[tuple[int, int, int, int]] = []

    def screencap(self) -> np.ndarray:
        return self.handler(self)

    def tap(self, x: int, y: int, jitter: int = 0) -> None:
        self.taps.append((x, y))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        self.swipes.append((x1, y1, x2, y2))


def _make_nav(adb: _FakeAdb, cfg: AppConfig, tmp_path: Path) -> tuple[Navigator, List[str]]:
    logs: List[str] = []
    nav = Navigator(
        adb=adb,  # type: ignore[arg-type]
        config=cfg,
        stop_event=threading.Event(),
        log=lambda lvl, msg: logs.append(f"[{lvl}] {msg}"),
        debug_unknown_dir=tmp_path / "dbg",
    )
    return nav, logs


def test_preset_fsm_registers_target_picks_first_and_fixes_overshoot(tmp_path: Path, monkeypatch) -> None:
    target_tmpl = _make_blueprint_card((200, 70, 230), shape="watch")
    old_sel = _make_blueprint_card((220, 130, 40), shape="bag", size=(REGISTER_GRID_SLOT_H, REGISTER_GRID_SLOT_W), selected=True)
    target_cell = _make_blueprint_card((200, 70, 230), shape="watch", size=(REGISTER_GRID_SLOT_H, REGISTER_GRID_SLOT_W))
    mat_path = tmp_path / "watch.png"
    save_image(mat_path, target_tmpl)

    cfg = AppConfig()
    cfg.adb.action_delay = 0.0
    cfg.normal_material.preset_tab = 1
    cfg.normal_material.pick_stage_index = 1
    cfg.normal_material.targets = [
        MaterialTargetConfig(name="T10手表", image_path=str(mat_path), enabled=True, stop_mode="sweeps", target_count=3)
    ]

    state = {
        "scr": "hard_sweep_modal",
        "old_cleared": False,
        "checked": {0, 1},
        "cnt": 1,
        "overshot_once": False,
        "swept_cnt": 0,
    }

    def fake_detect(_img):
        return state["scr"]

    def fake_ocr(_img, roi=None, min_score=0.5):
        if state["scr"] == "hard_sweep_modal":
            return [
                TextBox("200/240", "200/240", 0.99, 820, 20, 100, 30),
                TextBox(str(state["cnt"]), str(state["cnt"]), 0.99, 1000, 875, 25, 25),
            ]
        if state["scr"] == "notice_target":
            return [
                TextBox("改变对象将重置所选关卡列表。", "改变对象将重置所选关卡列表。", 0.99, 680, 460, 500, 40),
                TextBox("确认", "确认", 0.99, 1110, 740, 80, 40),
            ]
        if state["scr"] == "notice_sweep":
            return [
                TextBox("消耗总计30行动点", "消耗总计30行动点", 0.99, 700, 450, 400, 40),
                TextBox("确认", "确认", 0.99, 1110, 870, 80, 40),
            ]
        if state["scr"] == "sweep_done":
            return [TextBox("确认", "确认", 0.99, 920, 740, 80, 40)]
        return []

    def next_screen(adb_obj: _FakeAdb) -> np.ndarray:
        if adb_obj.taps:
            tx, ty = adb_obj.taps[-1]
            s = state["scr"]
            if s == "hard_sweep_modal":
                if (tx, ty) == QS_REGISTER_TARGET_XY:
                    state["scr"] = "register_target_modal"
                elif (tx, ty) == QS_CLEAR_SELECT_XY:
                    state["checked"] = set()
                elif tx == 1777 and ty == 460:
                    state["checked"].add(0)
                elif (tx, ty) == QS_PLUS_BTN_XY:
                    # Simulate game overshoot: first '+' burst jumps from 1 -> 5 instead of 3!
                    if not state["overshot_once"] and state["cnt"] == 2:
                        state["cnt"] = 5
                        state["overshot_once"] = True
                    else:
                        state["cnt"] += 1
                elif (tx, ty) == QS_MINUS_BTN_XY:
                    state["cnt"] = max(1, state["cnt"] - 1)
                elif (tx, ty) == QS_START_BTN_XY:
                    state["swept_cnt"] = state["cnt"]
                    state["scr"] = "notice_sweep"
            elif s == "register_target_modal":
                if (tx, ty) == REG_FILTER_BTN_XY:
                    state["scr"] = "display_settings_modal"
                elif tx < 1030 and ty < 470:
                    state["old_cleared"] = True
                elif (tx, ty) == REG_CONFIRM_BTN_XY:
                    state["scr"] = "notice_target"
            elif s == "display_settings_modal":
                if (tx, ty) == DISP_CONFIRM_BTN_XY:
                    state["scr"] = "register_target_modal"
            elif s == "notice_target":
                state["scr"] = "hard_sweep_modal"
            elif s == "notice_sweep":
                state["scr"] = "sweep_done"
            elif s == "sweep_done":
                state["scr"] = "lobby"

        if state["scr"] == "register_target_modal":
            cards = [target_cell] if state["old_cleared"] else [old_sel, target_cell]
            return _make_register_screen(cards)
        if state["scr"] == "hard_sweep_modal":
            return _make_quick_sweep_screen(available_count=3, checked_indices=state["checked"], start_yellow=True)
        return np.full((1080, 1920, 3), 245, dtype=np.uint8)

    import src.tasks.quick_sweep_target as qst
    import src.state_machine as sm
    import src.vision as vis

    monkeypatch.setattr(sm, "detect_current_screen", lambda img: "notice" if state["scr"].startswith("notice_") else fake_detect(img))
    monkeypatch.setattr(sm, "intercept_global_popup", lambda *a, **k: sm.PopupInterceptResult(False, None))
    monkeypatch.setattr(qst, "ocr_recognize", fake_ocr)
    monkeypatch.setattr(qst, "is_register_target_open", lambda _s: state["scr"] == "register_target_modal")
    monkeypatch.setattr(qst, "is_display_settings_open", lambda _s: state["scr"] == "display_settings_modal")
    monkeypatch.setattr(qst, "match_template", lambda _s, name, **kw: vis.MatchResult(found=(name == "modal_sweep_done" and state["scr"] == "sweep_done"), score=0.95))
    monkeypatch.setattr(qst, "find_sweep_done_confirm_xy", lambda _s: (960, 757))
    monkeypatch.setattr(vis, "ocr_recognize", fake_ocr)

    adb = _FakeAdb(next_screen)
    nav, logs = _make_nav(adb, cfg, tmp_path)
    run_normal_material(nav, timeout=15.0, max_steps=60)

    # MUST have hit exact target 3 sweeps via '-' rollback after simulated overshoot to 5!
    assert state["swept_cnt"] == 3
    assert state["checked"] == {0}  # ONLY 1st available row checked!
    assert QS_MINUS_BTN_XY in adb.taps
    assert (177, 247) in adb.taps   # switched to preset tab 1 (NOT tab 2!)
    assert (415, 247) not in adb.taps
    assert DISP_RESET_BTN_XY in adb.taps and DISP_EQUIP_CHK_XY in adb.taps
    assert any("回拨次数" in line for line in logs)
    assert any("达成目标" in line for line in logs)


def test_preset_fsm_high_risk_notice_cancels_and_aborts(tmp_path: Path, monkeypatch) -> None:
    target_tmpl = _make_blueprint_card((200, 70, 230), shape="watch")
    target_cell = _make_blueprint_card((200, 70, 230), shape="watch", size=(REGISTER_GRID_SLOT_H, REGISTER_GRID_SLOT_W))
    mat_path = tmp_path / "watch.png"
    save_image(mat_path, target_tmpl)

    cfg = AppConfig()
    cfg.adb.action_delay = 0.0
    cfg.normal_material.targets = [
        MaterialTargetConfig(name="T10手表", image_path=str(mat_path), enabled=True, stop_mode="sweeps", target_count=1)
    ]

    state = {"scr": "hard_sweep_modal", "cancelled": False}

    def fake_ocr(_img, roi=None, min_score=0.5):
        if state["scr"] == "hard_sweep_modal":
            return [
                TextBox("200/240", "200/240", 0.99, 820, 20, 100, 30),
                TextBox("1", "1", 0.99, 1000, 875, 25, 25),
            ]
        if state["scr"] == "notice":
            return [
                TextBox("消耗青辉石购买体力", "消耗青辉石购买体力", 0.99, 760, 480, 300, 40),
                TextBox("取消", "取消", 0.99, 720, 740, 80, 40),
                TextBox("确认", "确认", 0.99, 1110, 740, 80, 40),
            ]
        return []

    def next_screen(adb_obj: _FakeAdb) -> np.ndarray:
        if adb_obj.taps:
            tx, ty = adb_obj.taps[-1]
            if state["scr"] == "hard_sweep_modal" and (tx, ty) == QS_REGISTER_TARGET_XY:
                state["scr"] = "register_target_modal"
            elif state["scr"] == "register_target_modal" and (tx, ty) == REG_FILTER_BTN_XY:
                state["scr"] = "display_settings_modal"
            elif state["scr"] == "display_settings_modal" and (tx, ty) == DISP_CONFIRM_BTN_XY:
                state["scr"] = "register_target_modal"
            elif state["scr"] == "register_target_modal" and (tx, ty) == REG_CONFIRM_BTN_XY:
                state["scr"] = "hard_sweep_modal"
            elif state["scr"] == "hard_sweep_modal" and (tx, ty) == QS_START_BTN_XY:
                state["scr"] = "notice"
            elif state["scr"] == "notice" and tx < 900:
                state["cancelled"] = True
                state["scr"] = "lobby"
        if state["scr"] == "register_target_modal":
            return _make_register_screen([target_cell])
        if state["scr"] == "hard_sweep_modal":
            return _make_quick_sweep_screen(available_count=2, checked_indices=set(), start_yellow=True)
        return np.full((1080, 1920, 3), 245, dtype=np.uint8)

    import src.tasks.quick_sweep_target as qst
    import src.state_machine as sm
    import src.vision as vis

    monkeypatch.setattr(sm, "detect_current_screen", lambda _i: state["scr"])
    monkeypatch.setattr(sm, "intercept_global_popup", lambda *a, **k: sm.PopupInterceptResult(False, None))
    monkeypatch.setattr(qst, "ocr_recognize", fake_ocr)
    monkeypatch.setattr(qst, "is_register_target_open", lambda _s: state["scr"] == "register_target_modal")
    monkeypatch.setattr(qst, "is_display_settings_open", lambda _s: state["scr"] == "display_settings_modal")
    monkeypatch.setattr(qst, "match_template", lambda _s, name, **kw: vis.MatchResult(found=False, score=0.0))
    monkeypatch.setattr(vis, "ocr_recognize", fake_ocr)

    adb = _FakeAdb(next_screen)
    nav, logs = _make_nav(adb, cfg, tmp_path)
    run_normal_material(nav, timeout=15.0, max_steps=50)
    assert state["cancelled"] is True
    assert state["scr"] == "lobby"
    assert any("高危消费" in line for line in logs)


def _make_eleph_card(
    hair_bgr: tuple[int, int, int],
    skin_bgr: tuple[int, int, int] = (210, 222, 248),
    size: tuple[int, int] = (148, 162),
) -> np.ndarray:
    """Synthesize a hexagonal purple-framed '神名文字' portrait card."""
    card = np.full((size[0], size[1], 3), 245, dtype=np.uint8)
    # Realistic outer card frame so prepare_material_template preserves full card dimensions
    cv2.rectangle(card, (2, 2), (size[1] - 3, size[0] - 3), (185, 190, 195), 2)
    cx, cy = size[1] // 2, int(size[0] * 0.48)
    pts = np.array(
        [
            [cx, cy - 52],
            [cx + 46, cy - 26],
            [cx + 46, cy + 26],
            [cx, cy + 52],
            [cx - 46, cy + 26],
            [cx - 46, cy - 26],
        ],
        np.int32,
    )
    cv2.fillPoly(card, [pts], (208, 160, 212))
    inner = np.array(
        [
            [cx, cy - 41],
            [cx + 36, cy - 20],
            [cx + 36, cy + 20],
            [cx, cy + 41],
            [cx - 36, cy + 20],
            [cx - 36, cy - 20],
        ],
        np.int32,
    )
    cv2.fillPoly(card, [inner], (235, 225, 242))
    cv2.circle(card, (cx, cy - 6), 24, hair_bgr, -1)
    cv2.circle(card, (cx, cy + 2), 16, skin_bgr, -1)
    cv2.circle(card, (cx - 6, cy + 1), 3, (35, 35, 45), -1)
    cv2.circle(card, (cx + 6, cy + 1), 3, (35, 35, 45), -1)
    return card


def test_read_quick_sweep_count_slanted_digits_and_ap_preview() -> None:
    from src.vision import read_quick_sweep_ap_preview, read_quick_sweep_count

    for d in (0, 1, 2, 3, 5, 10):
        scr = np.full((1080, 1920, 3), 240, dtype=np.uint8)
        pts = np.array([[952, 858], [1084, 858], [1072, 921], [940, 921]], np.int32)
        cv2.fillPoly(scr, [pts], (89, 77, 66))
        tx = 995 if d < 10 else 978
        cv2.putText(scr, str(d), (tx, 905), cv2.FONT_HERSHEY_SIMPLEX, 1.45, (250, 250, 250), 3)
        assert read_quick_sweep_count(scr) == d

    ap_scr = np.full((1080, 1920, 3), 245, dtype=np.uint8)
    set_ocr_backend(lambda _img: [TextBox("227→217", "227→217", 0.99, 1660, 798, 170, 48)])
    try:
        assert read_quick_sweep_ap_preview(ap_scr) == (227, 217)
    finally:
        set_ocr_backend(None)


def test_detect_quick_sweep_rows_difficulty_badge_filter() -> None:
    scr = _make_quick_sweep_screen(available_count=2, checked_indices=set())
    # Row 0 (y=460): crimson Hard badge; Row 1 (y=583): dark navy Normal badge
    scr[470:502, 260:390] = (55, 50, 200)   # crimson in BGR
    scr[593:625, 260:390] = (120, 75, 45)   # dark navy in BGR
    assert detect_quick_sweep_available_rows(scr, difficulty="any") == [(460, False), (583, False)]
    assert detect_quick_sweep_available_rows(scr, difficulty="hard") == [(460, False)]
    assert detect_quick_sweep_available_rows(scr, difficulty="normal") == [(583, False)]


def test_blueprint_vs_eleph_matching() -> None:
    from src.material_matcher import is_blueprint_card

    bp = _make_blueprint_card((200, 70, 230), shape="watch")
    el_pink = _make_eleph_card((195, 135, 245))
    el_dark = _make_eleph_card((45, 35, 40), skin_bgr=(115, 130, 165))
    assert is_blueprint_card(bp) is True
    assert is_blueprint_card(el_pink) is False

    ok_self, sc_self, _b1, _h1 = match_material_in_slot(
        cv2.resize(el_pink, (REGISTER_GRID_SLOT_W, REGISTER_GRID_SLOT_H)),
        el_pink,
        threshold=0.78,
    )
    assert ok_self is True and sc_self >= 0.85

    ok_cross, sc_cross, _b2, _h2 = match_material_in_slot(
        cv2.resize(el_dark, (REGISTER_GRID_SLOT_W, REGISTER_GRID_SLOT_H)),
        el_pink,
        threshold=0.78,
    )
    assert ok_cross is False and sc_cross < 0.78

    ok_mix, _sc_m, _b3, _h3 = match_material_in_slot(bp, el_pink, threshold=0.78)
    assert ok_mix is False


def test_material_library_crud_and_lookup(tmp_path: Path) -> None:
    from src.material_library import MaterialLibrary, infer_category_from_text, infer_tier_from_text

    assert infer_tier_from_text("T10_触屏手表设计图") == 10
    assert infer_tier_from_text("T8手表") == 8
    assert infer_tier_from_text("爱露的神名文字") == 0
    assert infer_category_from_text("爱露的神名文字") == "eleph"
    assert infer_category_from_text("触屏手表设计图") == "equipment"
    assert infer_category_from_text("神秘古物") == "material"

    lib = MaterialLibrary(library_dir=tmp_path / "lib")
    bp_watch = _make_blueprint_card((200, 70, 230), shape="watch")
    el_pink = _make_eleph_card((195, 135, 245))
    e1 = lib.save_item_with_image("T10_触屏手表设计图", "触屏手表设计图", "equipment", 10, bp_watch)
    lib.save_item_with_image("爱露的神名文字", "爱露的神名文字", "eleph", 0, el_pink)
    assert lib.count() == 2
    assert len(lib.list_items(category="equipment", tier=10)) == 1
    assert len(lib.list_items(category="eleph", query="爱露")) == 1

    reloaded = MaterialLibrary(library_dir=tmp_path / "lib")
    hit = reloaded.find_best_match(bp_watch, category="equipment", threshold=0.80)
    assert hit is not None and hit[0].id == e1.id
    assert reloaded.delete_item(e1.id, delete_image=True) is True
    assert reloaded.count() == 1


def test_display_settings_scrolls_to_t10(tmp_path: Path, monkeypatch) -> None:
    target_tmpl = _make_blueprint_card((200, 70, 230), shape="watch")
    target_cell = _make_blueprint_card((200, 70, 230), shape="watch", size=(REGISTER_GRID_SLOT_H, REGISTER_GRID_SLOT_W))
    mat_path = tmp_path / "T10手表.png"
    save_image(mat_path, target_tmpl)

    cfg = AppConfig()
    cfg.adb.action_delay = 0.0
    cfg.normal_material.targets = [
        MaterialTargetConfig(
            name="T10手表",
            image_path=str(mat_path),
            enabled=True,
            stop_mode="sweeps",
            target_count=1,
            category="equipment",
            tier=10,
        )
    ]

    state = {"scr": "hard_sweep_modal", "disp_scrolled": False, "t10_checked": False}

    def fake_ocr(_img, roi=None, min_score=0.5):
        if state["scr"] == "display_settings_modal":
            if not state["disp_scrolled"]:
                return [
                    TextBox("装备", "装备", 0.99, 831, 405, 70, 44),
                    TextBox("T7", "T7", 0.99, 1545, 726, 45, 36),
                ]
            return [
                TextBox("装备", "装备", 0.99, 831, 285, 70, 44),
                TextBox("T10", "T10", 0.99, 1186, 692, 60, 40),
            ]
        if state["scr"] == "hard_sweep_modal":
            return [
                TextBox("200/240", "200/240", 0.99, 820, 20, 100, 30),
                TextBox("1", "1", 0.99, 1000, 875, 25, 25),
            ]
        if state["scr"] == "sweep_done":
            return [TextBox("确认", "确认", 0.99, 920, 740, 80, 40)]
        return []

    class _ScrollAdb(_FakeAdb):
        def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
            super().swipe(x1, y1, x2, y2, duration_ms)
            if state["scr"] == "display_settings_modal":
                state["disp_scrolled"] = True

    def next_screen(adb_obj: _FakeAdb) -> np.ndarray:
        if adb_obj.taps:
            tx, ty = adb_obj.taps[-1]
            if state["scr"] == "hard_sweep_modal" and (tx, ty) == QS_REGISTER_TARGET_XY:
                state["scr"] = "register_target_modal"
            elif state["scr"] == "register_target_modal" and (tx, ty) == REG_FILTER_BTN_XY:
                state["scr"] = "display_settings_modal"
            elif state["scr"] == "display_settings_modal":
                if 1160 <= tx <= 1280 and 680 <= ty <= 750:
                    state["t10_checked"] = True
                elif (tx, ty) == DISP_CONFIRM_BTN_XY:
                    state["scr"] = "register_target_modal"
            elif state["scr"] == "register_target_modal" and (tx, ty) == REG_CONFIRM_BTN_XY:
                state["scr"] = "hard_sweep_modal"
            elif state["scr"] == "hard_sweep_modal" and (tx, ty) == QS_START_BTN_XY:
                state["scr"] = "sweep_done"
            elif state["scr"] == "sweep_done":
                state["scr"] = "lobby"
        if state["scr"] == "register_target_modal":
            return _make_register_screen([target_cell])
        if state["scr"] == "hard_sweep_modal":
            return _make_quick_sweep_screen(available_count=2, checked_indices=set(), start_yellow=True)
        return np.full((1080, 1920, 3), 245, dtype=np.uint8)

    import src.tasks.quick_sweep_target as qst
    import src.state_machine as sm
    import src.vision as vis

    monkeypatch.setattr(sm, "detect_current_screen", lambda _i: state["scr"])
    monkeypatch.setattr(sm, "intercept_global_popup", lambda *a, **k: sm.PopupInterceptResult(False, None))
    monkeypatch.setattr(qst, "ocr_recognize", fake_ocr)
    monkeypatch.setattr(qst, "is_register_target_open", lambda _s: state["scr"] == "register_target_modal")
    monkeypatch.setattr(qst, "is_display_settings_open", lambda _s: state["scr"] == "display_settings_modal")
    monkeypatch.setattr(qst, "match_template", lambda _s, name, **kw: vis.MatchResult(found=(name == "modal_sweep_done" and state["scr"] == "sweep_done"), score=0.95))
    monkeypatch.setattr(qst, "find_sweep_done_confirm_xy", lambda _s: (960, 757))
    monkeypatch.setattr(vis, "ocr_recognize", fake_ocr)

    adb = _ScrollAdb(next_screen)
    nav, logs = _make_nav(adb, cfg, tmp_path)
    run_normal_material(nav, timeout=15.0, max_steps=60)
    assert state["disp_scrolled"] is True
    assert state["t10_checked"] is True
    assert any("勾选装备阶数『T10』" in line for line in logs)


def test_hard_sweep_target_mode_cap_stall_and_legacy_fallback(tmp_path: Path, monkeypatch) -> None:
    from src.tasks import hard_sweep as hs

    # 1. Legacy mode (use_target_mode=False) still calls run_quick_sweep on preset_tabs=[2]
    legacy_called = {}
    monkeypatch.setattr(hs, "run_quick_sweep", lambda **kw: legacy_called.update(kw))
    cfg_leg = AppConfig()
    cfg_leg.hard_sweep.use_target_mode = False
    nav_leg, _ = _make_nav(_FakeAdb(lambda _: np.full((1080, 1920, 3), 245, dtype=np.uint8)), cfg_leg, tmp_path)
    hs.run_hard_sweep(nav_leg)
    assert legacy_called.get("preset_tabs") == [2]

    # 2. Target mode (use_target_mode=True) uses Tab 3, filters '神名文字', picks Hard row, stops on 3/3 cap stall
    el_card = _make_eleph_card((195, 135, 245))
    el_path = tmp_path / "爱露的神名文字.png"
    save_image(el_path, el_card)

    cfg = AppConfig()
    cfg.adb.action_delay = 0.0
    cfg.hard_sweep.use_target_mode = True
    cfg.hard_sweep.target_preset_tab = 3
    cfg.hard_sweep.pick_stage_index = 1
    cfg.hard_sweep.targets = [
        MaterialTargetConfig(
            name="爱露的神名文字",
            image_path=str(el_path),
            enabled=True,
            stop_mode="sweeps",
            target_count=5,  # Higher than 3/3 daily cap!
            category="eleph",
        )
    ]

    state = {"scr": "hard_sweep_modal", "cnt": 1, "swept": 0, "eleph_clicked": False}

    def fake_ocr(_img, roi=None, min_score=0.5):
        if state["scr"] == "display_settings_modal":
            return [TextBox("神名文字", "神名文字", 0.99, 478, 407, 124, 41)]
        if state["scr"] == "hard_sweep_modal":
            return [
                TextBox("200/240", "200/240", 0.99, 820, 20, 100, 30),
                TextBox(str(state["cnt"]), str(state["cnt"]), 0.99, 1000, 875, 25, 25),
            ]
        if state["scr"] == "sweep_done":
            return [TextBox("确认", "确认", 0.99, 920, 740, 80, 40)]
        return []

    def next_screen(adb_obj: _FakeAdb) -> np.ndarray:
        if adb_obj.taps:
            tx, ty = adb_obj.taps[-1]
            if state["scr"] == "hard_sweep_modal":
                if (tx, ty) == QS_REGISTER_TARGET_XY:
                    state["scr"] = "register_target_modal"
                elif (tx, ty) == QS_PLUS_BTN_XY:
                    # Simulate Hard stage 3/3 daily cap: '+' stops at 3!
                    state["cnt"] = min(3, state["cnt"] + 1)
                elif (tx, ty) == QS_START_BTN_XY:
                    state["swept"] += state["cnt"]
                    state["scr"] = "sweep_done"
            elif state["scr"] == "register_target_modal":
                if (tx, ty) == REG_FILTER_BTN_XY:
                    state["scr"] = "display_settings_modal"
                elif (tx, ty) == REG_CONFIRM_BTN_XY:
                    state["scr"] = "hard_sweep_modal"
            elif state["scr"] == "display_settings_modal":
                if 460 <= tx <= 620 and 390 <= ty <= 460:
                    state["eleph_clicked"] = True
                elif (tx, ty) == DISP_CONFIRM_BTN_XY:
                    state["scr"] = "register_target_modal"
            elif state["scr"] == "sweep_done":
                state["scr"] = "lobby"
        if state["scr"] == "register_target_modal":
            return _make_register_screen([cv2.resize(el_card, (REGISTER_GRID_SLOT_W, REGISTER_GRID_SLOT_H))])
        if state["scr"] == "hard_sweep_modal":
            s = _make_quick_sweep_screen(available_count=2, checked_indices=set(), start_yellow=True)
            # Row 0 is Normal (navy), Row 1 is Hard (crimson) -> MUST pick Row 1 (y=583)!
            s[470:502, 260:390] = (120, 75, 45)
            s[593:625, 260:390] = (55, 50, 200)
            return s
        return np.full((1080, 1920, 3), 245, dtype=np.uint8)

    import src.tasks.quick_sweep_target as qst
    import src.state_machine as sm
    import src.vision as vis

    monkeypatch.setattr(sm, "detect_current_screen", lambda _i: state["scr"])
    monkeypatch.setattr(sm, "intercept_global_popup", lambda *a, **k: sm.PopupInterceptResult(False, None))
    monkeypatch.setattr(qst, "ocr_recognize", fake_ocr)
    monkeypatch.setattr(qst, "is_register_target_open", lambda _s: state["scr"] == "register_target_modal")
    monkeypatch.setattr(qst, "is_display_settings_open", lambda _s: state["scr"] == "display_settings_modal")
    monkeypatch.setattr(qst, "match_template", lambda _s, name, **kw: vis.MatchResult(found=(name == "modal_sweep_done" and state["scr"] == "sweep_done"), score=0.95))
    monkeypatch.setattr(qst, "find_sweep_done_confirm_xy", lambda _s: (960, 757))
    monkeypatch.setattr(vis, "ocr_recognize", fake_ocr)

    adb = _FakeAdb(next_screen)
    nav, logs = _make_nav(adb, cfg, tmp_path)
    hs.run_hard_sweep(nav, timeout=15.0, max_steps=60)
    assert (653, 247) in adb.taps   # switched to preset tab 3 (NOT tab 2!)
    assert (415, 247) not in adb.taps
    assert state["eleph_clicked"] is True
    assert (1777, 583) in adb.taps  # picked Hard row (y=583), skipped Normal row (y=460)!
    assert (1777, 460) not in adb.taps
    assert state["swept"] == 3
    assert any("已达今日上限" in line for line in logs)
