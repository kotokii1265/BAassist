"""Offline computer-vision verification against real 1080p frames from the user's video."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.vision import (  # noqa: E402
    analyze_schedule_grid,
    detect_cafe_head_symbols,
    detect_current_screen,
    detect_hard_sweep_unchecked_rows,
    find_modal_close_x,
    has_subscreen_topbar,
    is_button_blue,
    is_button_yellow,
    is_lobby,
    is_stage_list_open,
    match_template,
    task_for_screen,
)

VIDEO_PATH = BASE_DIR / "2026-12-09 03-25-06.mp4"
_FRAME_CACHE = {}


def get_video_frame(ts: float):
    if ts not in _FRAME_CACHE:
        cap = cv2.VideoCapture(str(VIDEO_PATH))
        assert cap.isOpened(), f"Failed to open {VIDEO_PATH}"
        fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(ts * fps)))
        ok, frame = cap.read()
        cap.release()
        assert ok and frame is not None, f"Failed to read frame at {ts}s"
        _FRAME_CACHE[ts] = frame
    return _FRAME_CACHE[ts]


@pytest.mark.parametrize(
    "ts,expected_count",
    [
        (315.2, 4),  # Cafe 1 initial 4 pattable students
        (325.2, 1),  # Cafe 1 after inviting 1 student
        (331.2, 4),  # Cafe 2 initial 4 pattable students
        (337.2, 1),  # Cafe 2 after inviting 1 student
    ],
)
def test_cafe_head_symbol_detection(ts: float, expected_count: int) -> None:
    frame = get_video_frame(ts)
    symbols = detect_cafe_head_symbols(frame)
    assert len(symbols) == expected_count
    for sym in symbols:
        assert sym.score >= 0.58
        assert 165 <= sym.tap_x <= 1880
        assert 145 <= sym.tap_y <= 880


def test_schedule_grid_heart_counts_and_done_flags() -> None:
    c262 = analyze_schedule_grid(get_video_frame(262.0))
    assert [(c.exists, c.done, c.hearts) for c in c262] == [
        (True, False, 1), (True, False, 2), (True, False, 2),
        (True, False, 3), (True, False, 1), (True, False, 3),
        (True, False, 2), (True, False, 3), (False, False, 0),
    ]

    c268 = analyze_schedule_grid(get_video_frame(268.0))
    assert {(c.row, c.col) for c in c268 if c.done} == {(2, 0), (2, 1)}

    c281 = analyze_schedule_grid(get_video_frame(281.0))
    assert {(c.row, c.col) for c in c281 if c.done} == {(1, 0), (1, 2), (2, 0), (2, 1)}

    c285 = analyze_schedule_grid(get_video_frame(285.0))
    assert [(c.exists, c.done, c.hearts) for c in c285] == [
        (True, False, 1), (True, False, 1), (True, False, 3),
        (True, False, 2), (True, False, 1), (True, False, 2),
        (True, False, 1), (True, False, 2), (False, False, 0),
    ]


@pytest.mark.parametrize(
    "ts,expected_screen,expected_task",
    [
        (26.5, "lobby", None),
        (348.5, "lobby", None),
        (29.0, "social", "club"),
        (37.0, "campaign", None),
        (38.5, "pvp", "pvp"),
        (40.5, "pvp_opp", "pvp"),
        (189.5, "pvp_formation", "pvp"),
        (191.0, "pvp_formation", "pvp"),
        (193.0, "pvp_result", "pvp"),
        (200.0, "bounty", "bounty"),
        (212.0, "scrimmage", "scrimmage"),
        (223.0, "commission", "commission"),
        (234.0, "mission", "hard_sweep"),
        (236.5, "hard_sweep_modal", "hard_sweep"),
        (249.0, "crafting", "crafting"),
        (252.0, "quick_craft_modal", "crafting"),
        (258.9, "schedule", "schedule"),
        (261.0, "schedule_map", "schedule"),
        (262.0, "schedule_all", "schedule"),
        (277.0, "schedule_info", "schedule"),
        (289.0, "schedule_report", "schedule"),
        (313.9, "cafe_intro", "cafe"),
        (315.2, "cafe_1", "cafe"),
        (320.0, "cafe_earnings", "cafe"),
        (323.0, "cafe_invite", "cafe"),
        (331.2, "cafe_2", "cafe"),
        (342.0, "free_pack_modal", "free_pack"),
        (343.2, "free_pack_modal", "free_pack"),
        (351.0, "mail", "mail"),
        (371.0, "tasks", "tasks_claim"),
    ],
)
def test_screen_state_recognition(ts: float, expected_screen: str, expected_task) -> None:
    scr = detect_current_screen(get_video_frame(ts))
    assert scr == expected_screen
    assert task_for_screen(scr) == expected_task


def test_stage_list_open_detection() -> None:
    assert is_stage_list_open(get_video_frame(208.0))
    assert is_stage_list_open(get_video_frame(213.0))
    assert is_stage_list_open(get_video_frame(224.0))
    assert not is_stage_list_open(get_video_frame(200.0))
    assert not is_stage_list_open(get_video_frame(212.0))
    assert not is_stage_list_open(get_video_frame(223.0))


def test_lobby_and_subscreen_topbar_across_frames() -> None:
    assert is_lobby(get_video_frame(26.5))
    assert is_lobby(get_video_frame(348.5))
    assert not is_lobby(get_video_frame(29.0))
    assert not is_lobby(get_video_frame(37.0))

    assert not has_subscreen_topbar(get_video_frame(26.5))
    for ts in (37.0, 38.5, 200.0, 249.0, 315.2, 351.0, 371.0):
        assert has_subscreen_topbar(get_video_frame(ts)), f"topbar missing at {ts}s"


@pytest.mark.parametrize("ts", [202.0, 236.5, 252.0, 262.0, 313.9, 320.0, 342.0])
def test_find_modal_close_x_across_modals(ts: float) -> None:
    res = find_modal_close_x(get_video_frame(ts), threshold=0.80)
    assert res.found, f"modal close X not found at {ts}s (score={res.score:.3f})"


@pytest.mark.parametrize(
    "ts,template_name,roi",
    [
        (37.0, "btn_campaign_mission", (1020, 190, 380, 280)),
        (37.0, "btn_campaign_bounty", (930, 520, 320, 150)),
        (37.0, "btn_campaign_commission", (910, 670, 320, 130)),
        (37.0, "btn_campaign_scrimmage", (890, 800, 320, 140)),
        (37.0, "btn_campaign_pvp", (1160, 800, 300, 140)),
        (40.5, "modal_pvp_opp", (790, 90, 340, 110)),
        (189.5, "pvp_skip_unchecked", (1620, 860, 290, 100)),
        (191.0, "pvp_skip_checked", (1620, 860, 290, 100)),
        (193.0, "pvp_result_confirm", (780, 730, 360, 150)),
        (202.0, "modal_stage_info", (790, 150, 340, 110)),
        (236.5, "modal_quick_sweep", (760, 90, 400, 100)),
        (252.0, "modal_quick_craft", (800, 90, 320, 100)),
        (262.0, "modal_all_schedules", (800, 100, 320, 110)),
        (277.0, "modal_schedule_info", (800, 100, 320, 110)),
        (289.0, "modal_schedule_report", (800, 130, 320, 120)),
        (313.9, "modal_cafe_intro", (830, 220, 260, 110)),
        (315.2, "cafe_invite_ready", (1240, 855, 190, 85)),
        (320.0, "modal_cafe_earnings", (700, 160, 520, 120)),
        (323.0, "modal_cafe_invite", (550, 100, 300, 100)),
        (331.2, "cafe_goto_1", (175, 115, 145, 80)),
        (342.0, "modal_pyroxene", (760, 100, 400, 110)),
        (343.2, "free_pack_tag", (440, 330, 280, 95)),
    ],
)
def test_modal_and_button_templates(ts: float, template_name: str, roi) -> None:
    res = match_template(get_video_frame(ts), template_name, roi=roi, threshold=0.82)
    assert res.found, f"{template_name} failed on {ts}s (score={res.score:.3f})"


def test_cross_frame_positive_and_negative_banners() -> None:
    # banner_reward
    assert match_template(get_video_frame(139.5), "banner_reward", roi=(680, 165, 560, 160), threshold=0.78).found
    assert not match_template(get_video_frame(371.0), "banner_reward", roi=(680, 165, 560, 160), threshold=0.78).found
    assert not match_template(get_video_frame(26.5), "banner_reward", roi=(680, 165, 560, 160), threshold=0.78).found

    # banner_bond_up (two different characters vs negative frames)
    assert match_template(get_video_frame(272.0), "banner_bond_up", roi=(660, 850, 600, 150), threshold=0.75).found
    assert match_template(get_video_frame(340.0), "banner_bond_up", roi=(660, 850, 600, 150), threshold=0.75).found
    assert not match_template(get_video_frame(26.5), "banner_bond_up", roi=(660, 850, 600, 150), threshold=0.75).found
    assert not match_template(get_video_frame(315.2), "banner_bond_up", roi=(660, 850, 600, 150), threshold=0.75).found

    # cafe_invite_ready (ready on Cafe 1 & Cafe 2, cooldown after inviting)
    assert match_template(get_video_frame(315.2), "cafe_invite_ready", roi=(1240, 855, 190, 85), threshold=0.75).found
    assert match_template(get_video_frame(331.2), "cafe_invite_ready", roi=(1240, 855, 190, 85), threshold=0.75).found
    assert not match_template(get_video_frame(325.2), "cafe_invite_ready", roi=(1240, 855, 190, 85), threshold=0.75).found
    assert not match_template(get_video_frame(337.2), "cafe_invite_ready", roi=(1240, 855, 190, 85), threshold=0.75).found

    # free_pack_tag & modal_cafe_intro negatives
    assert not match_template(get_video_frame(342.0), "free_pack_tag", roi=(440, 330, 280, 95), threshold=0.75).found
    assert not match_template(get_video_frame(315.2), "modal_cafe_intro", roi=(830, 220, 260, 110), threshold=0.78).found


def test_button_color_states() -> None:
    pvp_before = get_video_frame(38.5)
    pvp_after = get_video_frame(194.2)
    assert is_button_yellow(pvp_before, (430, 540, 195, 95))
    assert is_button_yellow(pvp_before, (430, 655, 195, 95))
    assert not is_button_yellow(pvp_after, (430, 655, 195, 95))

    assert not is_button_yellow(get_video_frame(236.5), (1490, 855, 360, 90))
    assert is_button_yellow(get_video_frame(237.5), (1490, 855, 360, 90))

    assert is_button_blue(get_video_frame(277.0), (720, 770, 480, 120))
    assert is_button_blue(get_video_frame(343.2), (440, 700, 270, 90))


def test_schedule_all_without_toast_and_hard_sweep_checkboxes() -> None:
    # Regression: toast-free '全部日程' frames must stay 'schedule_all' (never 'schedule_map')
    for ts in (281.0, 284.5, 285.0):
        assert detect_current_screen(get_video_frame(ts)) == "schedule_all"

    # Hard sweep right-side checkboxes: t=235.5 (row2,row3 unchecked), t=236.5 (row1 unchecked), t=237.0 (none)
    assert detect_hard_sweep_unchecked_rows(get_video_frame(235.5)) == [583, 706]
    assert detect_hard_sweep_unchecked_rows(get_video_frame(236.5)) == [460]
    assert detect_hard_sweep_unchecked_rows(get_video_frame(237.0)) == []


def test_cafe_bottom_center_symbol_allowed_and_bottom_right_masked() -> None:
    import numpy as np
    from src.vision import TEMPLATES_DIR, load_image

    mask = load_image(TEMPLATES_DIR / "cafe_symbol_mask.png", cv2.IMREAD_GRAYSCALE)
    mh, mw = mask.shape[:2]
    screen = np.zeros((1080, 1920, 3), dtype=np.uint8)
    yellow_bgr = (0, 230, 255)

    # Bottom-center symbol at (x=520, y=880) above left/center toolbar -> MUST be detected
    region_ok = screen[880 : 880 + mh, 520 : 520 + mw]
    region_ok[mask > 127] = yellow_bgr

    # Bottom-right HUD zone at (x=1300, y=880) -> MUST be masked out
    region_hud = screen[880 : 880 + mh, 1300 : 1300 + mw]
    region_hud[mask > 127] = yellow_bgr

    syms = detect_cafe_head_symbols(screen)
    assert len(syms) == 1
    assert abs(syms[0].x - 520) <= 5 and abs(syms[0].y - 880) <= 5
    assert syms[0].tap_y <= 915
