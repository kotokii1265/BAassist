"""Offline Mock tests for TaskStateMachine, global popup interception, snapshots, and timeout handling."""

from __future__ import annotations

import re
import sys
import threading
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import AppConfig  # noqa: E402
from src.navigator import Navigator  # noqa: E402
from src.runner import DailyRunner  # noqa: E402
from src.state_machine import (  # noqa: E402
    FSMContext,
    StepOutcome,
    TaskFailedError,
    TaskSkippedError,
    TaskStateMachine,
    TaskTimeoutError,
    detect_global_popup,
    intercept_global_popup,
    step_continue,
    step_done,
    step_skip,
    step_unexpected,
)
from src.tasks import bounty, club, free_pack, hard_sweep, mail, pvp, schedule, startup, tasks_claim  # noqa: E402
from src.vision import SCHEDULE_CARD_H, SCHEDULE_CARD_W, SCHEDULE_GRID_XS, SCHEDULE_GRID_YS, TEMPLATES_DIR, detect_current_screen, load_image  # noqa: E402

YELLOW_BGR = (40, 220, 250)
BLUE_BGR = (235, 180, 60)
GRAY_BGR = (160, 160, 160)


def _blank_screen(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(30, 50, size=(1080, 1920, 3), dtype=np.uint8)


def _paste_template(img: np.ndarray, tmpl_name: str, x: int, y: int) -> np.ndarray:
    tmpl = load_image(TEMPLATES_DIR / f"{tmpl_name}.png", cv2.IMREAD_COLOR)
    h, w = tmpl.shape[:2]
    img[y : y + h, x : x + w] = tmpl
    return img


def _fill_rect(img: np.ndarray, roi: Tuple[int, int, int, int], bgr: Tuple[int, int, int]) -> np.ndarray:
    x, y, w, h = roi
    img[y : y + h, x : x + w] = bgr
    return img


def make_mock_screen(kind: str, **opts) -> np.ndarray:
    img = _blank_screen(seed=abs(hash(kind)) % 1000)
    if kind == "lobby":
        _paste_template(img, "lobby_campaign", 1735, 892)
        _paste_template(img, "lobby_nav_cafe", 85, 955)
    elif kind == "social":
        _paste_template(img, "social_club_card", 295, 470)
    elif kind == "club":
        _paste_template(img, "header_club", 125, 22)
        _paste_template(img, "btn_settings", 1716, 16)
        _paste_template(img, "btn_back", 44, 16)
    elif kind == "mail":
        _paste_template(img, "header_mail", 125, 22)
        _paste_template(img, "btn_settings", 1716, 16)
        _fill_rect(img, (1540, 945, 320, 85), YELLOW_BGR if opts.get("claimable", True) else GRAY_BGR)
    elif kind == "tasks":
        _paste_template(img, "header_tasks", 125, 22)
        _paste_template(img, "btn_settings", 1716, 16)
        _fill_rect(img, (1570, 945, 310, 85), YELLOW_BGR if opts.get("right_yellow", False) else GRAY_BGR)
        _fill_rect(img, (1375, 945, 155, 85), YELLOW_BGR if opts.get("prog_yellow", False) else GRAY_BGR)
    elif kind == "campaign":
        _paste_template(img, "header_campaign", 125, 22)
        _paste_template(img, "btn_settings", 1716, 16)
        _paste_template(img, "btn_campaign_bounty", 1000, 568)
        _paste_template(img, "btn_campaign_pvp", 1210, 845)
    elif kind == "bounty":
        _paste_template(img, "header_bounty", 125, 22)
        _paste_template(img, "btn_settings", 1716, 16)
        if opts.get("stage_list"):
            _paste_template(img, "header_stage_list", 1320, 148)
        if opts.get("stage_info"):
            _paste_template(img, "modal_stage_info", 845, 175)
            _paste_template(img, "modal_close_x", 1668, 188)
            _fill_rect(img, (1150, 560, 510, 110), BLUE_BGR if opts.get("can_sweep", True) else GRAY_BGR)
    elif kind == "pvp":
        _paste_template(img, "header_pvp", 125, 22)
        _paste_template(img, "btn_settings", 1716, 16)
        _fill_rect(img, (430, 540, 195, 95), YELLOW_BGR if opts.get("time_reward", False) else GRAY_BGR)
        _fill_rect(img, (430, 655, 195, 95), YELLOW_BGR if opts.get("daily_reward", False) else GRAY_BGR)
    elif kind == "pvp_opp":
        _paste_template(img, "modal_pvp_opp", 845, 115)
        _paste_template(img, "modal_close_x", 1668, 188)
    elif kind == "pvp_formation":
        _paste_template(img, "pvp_skip_checked" if opts.get("skip_checked") else "pvp_skip_unchecked", 1655, 882)
        _paste_template(img, "btn_back", 44, 16)
    elif kind == "pvp_result":
        _paste_template(img, "pvp_result_confirm", 820, 770)
    elif kind == "free_pack_modal":
        _paste_template(img, "modal_pyroxene", 810, 130)
        _paste_template(img, "modal_close_x", 1500, 160)
        if opts.get("has_free"):
            _paste_template(img, "free_pack_tag", 480, 355)
            _fill_rect(img, (440, 700, 270, 90), BLUE_BGR)
    elif kind == "popup_reward":
        _paste_template(img, "banner_reward", 730, 195)
    elif kind == "popup_bond_up":
        _paste_template(img, "banner_bond_up", 715, 885)
    elif kind == "popup_skip":
        _paste_template(img, "btn_skip", opts.get("x", 895), opts.get("y", 742))
    elif kind == "popup_sweep_done":
        _paste_template(img, "modal_sweep_done", 810, 120)
        _paste_template(img, "btn_confirm", 885, 775)
    elif kind == "popup_notice":
        _paste_template(img, "modal_notice", 880, 215)
        _paste_template(img, "btn_confirm", opts.get("cx", 1075), 740)
    elif kind == "popup_unknown_confirm":
        _paste_template(img, "btn_confirm", 885, 680)
    elif kind == "popup_unknown_close_x":
        _paste_template(img, "modal_close_x", 1580, 180)
    elif kind == "unknown":
        pass
    return img


class ScriptedMockAdb:
    """Offline mock ADB client driven by screen provider & tap handler."""

    def __init__(
        self,
        screen_fn: Callable[[], np.ndarray],
        on_tap: Optional[Callable[[int, int], None]] = None,
        app_running: bool = True,
    ) -> None:
        self._screen_fn = screen_fn
        self._on_tap = on_tap
        self._app_running = app_running
        self.taps: List[Tuple[int, int]] = []
        self.swipes: List[Tuple[int, int, int, int]] = []
        self.started_packages: List[str] = []

    def connect(self, auto_discover: bool = True):
        return True, "MockADB connected"

    def screencap(self) -> np.ndarray:
        return self._screen_fn().copy()

    def tap(self, x: int, y: int, jitter: int = 2) -> None:
        self.taps.append((x, y))
        if self._on_tap is not None:
            self._on_tap(x, y)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 320) -> None:
        self.swipes.append((x1, y1, x2, y2))

    def start_app(self, package_name: str) -> None:
        self.started_packages.append(package_name)
        self._app_running = True

    def is_app_running(self, package_name: str) -> bool:
        return self._app_running


def _fast_config() -> AppConfig:
    cfg = AppConfig()
    cfg.adb.action_delay = 0.0
    cfg.adb.wait_timeout = 1.5
    return cfg


def test_global_popup_interceptor_priority_and_passthrough(tmp_path: Path) -> None:
    # 1. Reward, bond_up, skip, unknown confirm, unknown close X
    cases = [
        ("popup_reward", "reward", (960, 930)),
        ("popup_bond_up", "bond_up", (960, 540)),
        ("popup_skip", "skip", (960, 771)),
        ("popup_unknown_confirm", "confirm", (960, 712)),
        ("popup_unknown_close_x", "close_x", (1603, 203)),
    ]
    for kind, expected_kind, expected_xy in cases:
        img = make_mock_screen(kind)
        action = detect_global_popup(img)
        assert action is not None, f"{kind} should be intercepted"
        assert action.kind == expected_kind
        assert abs(action.tap_x - expected_xy[0]) <= 5
        assert abs(action.tap_y - expected_xy[1]) <= 5

    # 2. Passthrough protection: stage_info modal on bounty must NOT trigger close_x
    bounty_modal = make_mock_screen("bounty", stage_list=True, stage_info=True)
    assert detect_current_screen(bounty_modal) == "bounty"
    assert detect_global_popup(bounty_modal, cur_screen="bounty", passthrough={"stage_info"}) is None

    # 3. PvP formation must NOT mis-trigger skip
    pvp_form = make_mock_screen("pvp_formation", skip_checked=False)
    assert detect_current_screen(pvp_form) == "pvp_formation"
    assert detect_global_popup(pvp_form, cur_screen="pvp_formation") is None


def test_unknown_snapshot_after_3_misses_and_skip(tmp_path: Path) -> None:
    logs: List[Tuple[str, str]] = []
    frames = [
        make_mock_screen("unknown"),
        make_mock_screen("unknown"),
        make_mock_screen("unknown"),
        make_mock_screen("lobby"),
    ]
    idx = {"i": 0}

    def next_frame() -> np.ndarray:
        i = min(idx["i"], len(frames) - 1)
        idx["i"] += 1
        return frames[i]

    adb = ScriptedMockAdb(next_frame)
    nav = Navigator(
        adb=adb,  # type: ignore[arg-type]
        config=_fast_config(),
        stop_event=threading.Event(),
        log=lambda lvl, msg: logs.append((lvl, msg)),
        debug_unknown_dir=tmp_path,
    )

    def step(ctx: FSMContext, screen: np.ndarray, cur: str) -> StepOutcome:
        if cur == "lobby":
            return step_done("恢复成功")
        ctx.phase = "waiting_lobby"
        return step_unexpected("未找到预期大厅")

    res = TaskStateMachine(
        task_id="demo_task",
        nav=nav,
        step_fn=step,
        timeout=10.0,
        max_steps=10,
        unknown_snapshot_threshold=3,
        max_unknown_before_fail=5,
        unknown_retry_delay=0.0,
    ).run()
    assert res == "恢复成功"

    snaps = list(tmp_path.glob("*.png"))
    assert len(snaps) == 1
    assert re.match(r"^\d{8}_\d{6}_\d{3}_demo_task\.png$", snaps[0].name)
    loaded = cv2.imdecode(np.fromfile(str(snaps[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert loaded is not None and loaded.shape == (1080, 1920, 3)
    assert any("未知画面快照" in msg and "demo_task" in msg for _, msg in logs)

    # Abnormal SKIP must also save snapshot and raise TaskSkippedError
    skip_dir = tmp_path / "skip"
    adb_skip = ScriptedMockAdb(lambda: make_mock_screen("lobby"))
    nav_skip = Navigator(
        adb=adb_skip,  # type: ignore[arg-type]
        config=_fast_config(),
        stop_event=threading.Event(),
        log=lambda lvl, msg: logs.append((lvl, msg)),
        debug_unknown_dir=skip_dir,
    )
    with pytest.raises(TaskSkippedError):
        TaskStateMachine(
            task_id="skip_case",
            nav=nav_skip,
            step_fn=lambda ctx, scr, cur: step_skip("模拟异常跳过"),
            timeout=5.0,
        ).run()
    assert len(list(skip_dir.glob("*_skip_case.png"))) == 1


def test_timeout_triggers_snapshot_and_fails_without_false_complete(tmp_path: Path) -> None:
    adb = ScriptedMockAdb(lambda: make_mock_screen("unknown"))
    nav = Navigator(
        adb=adb,  # type: ignore[arg-type]
        config=_fast_config(),
        stop_event=threading.Event(),
        log=lambda lvl, msg: None,
        debug_unknown_dir=tmp_path,
    )

    with pytest.raises(TaskTimeoutError):
        TaskStateMachine(
            task_id="timeout_case",
            nav=nav,
            step_fn=lambda ctx, scr, cur: step_unexpected("一直卡死"),
            timeout=0.15,
            max_steps=100,
            unknown_snapshot_threshold=3,
            max_unknown_before_fail=None,
            unknown_retry_delay=0.02,
        ).run()

    snaps = list(tmp_path.glob("*_timeout_case.png"))
    assert len(snaps) == 1


def test_mail_and_club_survive_popup_interruptions(tmp_path: Path) -> None:
    # Mail flow interrupted mid-way by unknown close_x, skip, and reward banner
    state = {"scr": "lobby", "claimable": True, "injected": []}

    def get_screen() -> np.ndarray:
        if state["injected"]:
            return make_mock_screen(state["injected"][0])
        if state["scr"] == "mail":
            return make_mock_screen("mail", claimable=state["claimable"])
        return make_mock_screen(state["scr"])

    def on_tap(x: int, y: int) -> None:
        if state["injected"]:
            state["injected"].pop(0)
            return
        if state["scr"] == "lobby" and x > 1600 and y < 120:
            state["scr"] = "mail"
            # Inject an unexpected announcement popup (close X) upon entering Mail!
            state["injected"].append("popup_unknown_close_x")
        elif state["scr"] == "mail" and x > 1500 and y > 900:
            state["claimable"] = False
            # Inject reward banner + skip overlay after claiming
            state["injected"].extend(["popup_skip", "popup_reward"])
        elif state["scr"] == "mail" and y < 100:
            state["scr"] = "lobby"

    adb = ScriptedMockAdb(get_screen, on_tap=on_tap)
    nav = Navigator(
        adb=adb,  # type: ignore[arg-type]
        config=_fast_config(),
        stop_event=threading.Event(),
        log=lambda lvl, msg: None,
        debug_unknown_dir=tmp_path,
    )
    mail.run_mail(nav)
    assert state["scr"] == "lobby"
    assert not state["claimable"]
    assert list(tmp_path.glob("*.png")) == []

    # Club flow interrupted by sign-in confirm popup
    cstate = {"scr": "lobby", "popup": False}

    def c_screen() -> np.ndarray:
        if cstate["popup"]:
            return make_mock_screen("popup_unknown_confirm")
        return make_mock_screen(cstate["scr"])

    def c_tap(x: int, y: int) -> None:
        if cstate["popup"]:
            cstate["popup"] = False
            cstate["scr"] = "club"
            return
        if cstate["scr"] == "lobby":
            cstate["scr"] = "social"
        elif cstate["scr"] == "social":
            cstate["popup"] = True
        elif cstate["scr"] == "club" and y < 100:
            cstate["scr"] = "lobby"

    adb_c = ScriptedMockAdb(c_screen, on_tap=c_tap)
    nav_c = Navigator(
        adb=adb_c,  # type: ignore[arg-type]
        config=_fast_config(),
        stop_event=threading.Event(),
        log=lambda lvl, msg: None,
        debug_unknown_dir=tmp_path,
    )
    club.run_club(nav_c)
    assert cstate["scr"] == "lobby"


def test_bounty_pvp_and_daily_runner_isolation(tmp_path: Path) -> None:
    # Bounty state simulation with sweep animation SKIP + sweep_done + notice popup
    bstate = {"scr": "lobby", "stage_list": False, "stage_info": False, "popup": None, "swept": False}

    def b_screen() -> np.ndarray:
        if bstate["popup"]:
            return make_mock_screen(bstate["popup"])
        return make_mock_screen(
            bstate["scr"],
            stage_list=bstate["stage_list"],
            stage_info=bstate["stage_info"],
            can_sweep=not bstate["swept"],
        )

    def b_tap(x: int, y: int) -> None:
        if bstate["popup"] == "popup_notice":
            bstate["popup"] = "popup_skip"
            return
        if bstate["popup"] == "popup_skip":
            bstate["popup"] = "popup_sweep_done"
            return
        if bstate["popup"] == "popup_sweep_done":
            bstate["popup"] = None
            bstate["swept"] = True
            bstate["stage_info"] = False
            return
        if bstate["scr"] == "lobby":
            bstate["scr"] = "campaign"
        elif bstate["scr"] == "campaign":
            bstate["scr"] = "bounty"
        elif bstate["scr"] == "bounty" and y < 100 and not bstate["stage_info"]:
            bstate["scr"] = "lobby"
        elif bstate["scr"] == "bounty" and not bstate["stage_list"]:
            bstate["stage_list"] = True
        elif bstate["scr"] == "bounty" and bstate["stage_list"] and not bstate["stage_info"]:
            bstate["stage_info"] = True
        elif bstate["scr"] == "bounty" and bstate["stage_info"]:
            if 1150 <= x <= 1660 and 560 <= y <= 670:
                bstate["popup"] = "popup_notice"
            elif x > 1640 and y < 260:
                bstate["stage_info"] = False

    nav_b = Navigator(
        adb=ScriptedMockAdb(b_screen, on_tap=b_tap),  # type: ignore[arg-type]
        config=_fast_config(),
        stop_event=threading.Event(),
        log=lambda lvl, msg: None,
        debug_unknown_dir=tmp_path,
    )
    bounty.run_bounty(nav_b)
    assert bstate["swept"] is True
    assert bstate["scr"] == "lobby"

    # DailyRunner error isolation: task 1 (club) gets stuck on unknown -> fails + snapshot;
    # task 2 (mail) recovers from lobby and succeeds!
    rstate = {"phase": "club_stuck", "mail_claimable": True}

    def r_screen() -> np.ndarray:
        if rstate["phase"] == "club_stuck":
            return make_mock_screen("unknown")
        if rstate["phase"] == "lobby":
            return make_mock_screen("lobby")
        return make_mock_screen("mail", claimable=rstate["mail_claimable"])

    def r_tap(x: int, y: int) -> None:
        if rstate["phase"] == "club_stuck" and (x, y) == (960, 930):
            # ensure_lobby fallback restores lobby after club fails!
            rstate["phase"] = "lobby"
        elif rstate["phase"] == "lobby" and x > 1600 and y < 120:
            rstate["phase"] = "mail"
        elif rstate["phase"] == "mail" and x > 1500 and y > 900:
            rstate["mail_claimable"] = False
        elif rstate["phase"] == "mail" and y < 100:
            rstate["phase"] = "lobby"

    cfg = _fast_config()
    cfg.enabled_tasks = {k: False for k in cfg.enabled_tasks}
    cfg.enabled_tasks["club"] = True
    cfg.enabled_tasks["mail"] = True

    statuses: List[Tuple[str, str]] = []
    snap_dir = tmp_path / "runner_snaps"
    ok = DailyRunner(
        config=cfg,
        on_task_status=lambda tid, st: statuses.append((tid, st)),
        adb=ScriptedMockAdb(r_screen, on_tap=r_tap),  # type: ignore[arg-type]
        debug_unknown_dir=snap_dir,
    ).run()

    assert ok is False
    assert ("club", "失败") in statuses
    assert ("club", "已完成") not in statuses
    assert ("mail", "已完成") in statuses
    assert len(list(snap_dir.glob("*_club.png"))) >= 1


def test_hard_sweep_clicks_right_checkboxes_and_sweeps(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    lobby_img = make_mock_screen("lobby")
    mission_img = _blank_screen(seed=10)
    _paste_template(mission_img, "header_mission", 125, 22)
    _paste_template(mission_img, "btn_settings", 1716, 16)
    _paste_template(mission_img, "btn_quick_sweep_entry", 695, 850)

    def make_hs_modal(checked: bool, has_stamina: bool = True) -> np.ndarray:
        img = _blank_screen(seed=20)
        _paste_template(img, "modal_quick_sweep", 815, 115)
        _paste_template(img, "modal_close_x", 1668, 188)
        # Row 1 left stage info (non-uniform texture so std >= 20)
        img[420:500, 90:450] = rng.integers(60, 210, size=(80, 360, 3), dtype=np.uint8)
        # Row 1 right checkbox at (1750:1805, 438:482)
        if checked:
            _fill_rect(img, (1750, 438, 55, 44), BLUE_BGR)
        else:
            _fill_rect(img, (1750, 438, 55, 44), (240, 240, 240))
            cv2.rectangle(img, (1755, 443), (1800, 477), (70, 70, 70), 3)
        # Rows 2 & 3 locked dark gray
        _fill_rect(img, (1750, 561, 55, 44), (74, 74, 74))
        _fill_rect(img, (1750, 684, 55, 44), (74, 74, 74))
        # Quick sweep button yellow only if checked and has stamina
        _fill_rect(img, (1490, 855, 360, 90), YELLOW_BGR if (checked and has_stamina) else GRAY_BGR)
        return img

    st = {"scr": "mission", "checked": False, "swept": False, "taps": []}

    def hs_screen() -> np.ndarray:
        if st["scr"] == "mission":
            return mission_img
        if st["scr"] == "hard_sweep_modal":
            return make_hs_modal(checked=st["checked"], has_stamina=not st["swept"])
        if st["scr"] == "notice":
            return make_mock_screen("popup_notice", cx=1075)
        if st["scr"] == "sweep_done":
            return make_mock_screen("popup_sweep_done")
        return lobby_img

    def hs_tap(x: int, y: int) -> None:
        st["taps"].append((st["scr"], x, y))
        if st["scr"] == "mission" and 660 <= x <= 950 and 820 <= y <= 940:
            st["scr"] = "hard_sweep_modal"
        elif st["scr"] == "hard_sweep_modal":
            # Must NEVER click (103, 355) anymore!
            assert not (80 <= x <= 130 and 330 <= y <= 380)
            if 1750 <= x <= 1805 and 435 <= y <= 485:
                st["checked"] = True
            elif 1490 <= x <= 1850 and 855 <= y <= 945 and st["checked"]:
                st["scr"] = "notice"
            elif x > 1650 and y < 250:
                st["scr"] = "lobby"
        elif st["scr"] == "notice":
            st["scr"] = "sweep_done"
        elif st["scr"] == "sweep_done":
            st["swept"] = True
            st["scr"] = "hard_sweep_modal"

    cfg = _fast_config()
    cfg.hard_sweep.preset_tabs = [2]
    cfg.hard_sweep.use_max = True
    nav = Navigator(
        adb=ScriptedMockAdb(hs_screen, on_tap=hs_tap),  # type: ignore[arg-type]
        config=cfg,
        stop_event=threading.Event(),
        log=lambda lvl, msg: None,
        debug_unknown_dir=tmp_path,
    )
    hard_sweep.run_hard_sweep(nav)
    assert st["swept"] is True
    assert st["scr"] == "lobby"
    assert any(scr == "hard_sweep_modal" and 1750 <= x <= 1805 and 435 <= y <= 485 for scr, x, y in st["taps"])


def test_schedule_skips_unclickable_card_without_looping(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    lobby_img = make_mock_screen("lobby")
    sched_map_img = _blank_screen(seed=31)
    _paste_template(sched_map_img, "header_schedule_map", 125, 22)
    _paste_template(sched_map_img, "btn_settings", 1716, 16)

    # Construct schedule_all with 7 real cards + 1 unclickable pseudo-card at (2, 0)
    sched_all_img = _blank_screen(seed=32)
    _paste_template(sched_all_img, "header_schedule_map", 125, 22)
    _paste_template(sched_all_img, "modal_all_schedules", 860, 145)
    _paste_template(sched_all_img, "modal_close_x", 1668, 188)
    for r, gy in enumerate(SCHEDULE_GRID_YS):
        for c, gx in enumerate(SCHEDULE_GRID_XS):
            if (r, c) in ((2, 0), (0, 0)):
                card = sched_all_img[gy : gy + SCHEDULE_CARD_H, gx : gx + SCHEDULE_CARD_W]
                card[:] = 180
                card[15:95, 15:95] = rng.integers(80, 220, size=(80, 80, 3), dtype=np.uint8)

    sched_info_empty = _blank_screen(seed=33)
    _paste_template(sched_info_empty, "modal_schedule_info", 860, 146)
    _paste_template(sched_info_empty, "modal_close_x", 1420, 145)
    _fill_rect(sched_info_empty, (720, 770, 480, 120), GRAY_BGR)

    st = {"scr": "schedule_map", "taps": 0}

    def sc_screen() -> np.ndarray:
        return {
            "schedule_map": sched_map_img,
            "schedule_all": sched_all_img,
            "schedule_info": sched_info_empty,
            "lobby": lobby_img,
        }[st["scr"]].copy()

    def sc_tap(x: int, y: int) -> None:
        st["taps"] += 1
        if st["scr"] == "schedule_map":
            if y < 100:
                st["scr"] = "lobby"
            elif x > 1600 and y > 900:
                st["scr"] = "schedule_all"
        elif st["scr"] == "schedule_all":
            # Card (0,0) opens schedule_info (0 tickets -> ends), card (2,0) is unclickable!
            c0x, c0y = SCHEDULE_GRID_XS[0], SCHEDULE_GRID_YS[0]
            if c0x <= x <= c0x + SCHEDULE_CARD_W and c0y <= y <= c0y + SCHEDULE_CARD_H:
                st["scr"] = "schedule_info"
            elif x > 1600 and y < 260:
                st["scr"] = "schedule_map"
        elif st["scr"] == "schedule_info":
            st["scr"] = "schedule_all"

    cfg = _fast_config()
    cfg.schedule.priority_top_regions = 1
    cfg.schedule.fallback_other_regions = False
    nav = Navigator(
        adb=ScriptedMockAdb(sc_screen, on_tap=sc_tap),  # type: ignore[arg-type]
        config=cfg,
        stop_event=threading.Event(),
        log=lambda lvl, msg: None,
        debug_unknown_dir=tmp_path,
    )
    schedule.run_schedule(nav, timeout=15.0, max_steps=30)
    assert st["scr"] == "lobby"
    assert st["taps"] < 15


def test_pvp_stops_immediately_on_zero_tickets_and_cancels_purchase(tmp_path: Path) -> None:
    import time as _time
    from PIL import Image, ImageDraw, ImageFont

    video_path = BASE_DIR / "2026-12-09 03-25-06.mp4"
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(194.2 * fps)))
    ok, pvp_zero_img = cap.read()
    cap.release()
    assert ok and pvp_zero_img is not None

    lobby_img = make_mock_screen("lobby")
    pvp_cur = pvp_zero_img.copy()
    st = {"scr": "pvp", "taps": []}

    def z_screen() -> np.ndarray:
        return pvp_cur.copy() if st["scr"] == "pvp" else lobby_img.copy()

    def z_tap(x: int, y: int) -> None:
        st["taps"].append((st["scr"], x, y))
        if st["scr"] == "pvp":
            if y < 100:
                st["scr"] = "lobby"
            elif 430 <= x <= 625 and 540 <= y <= 635:
                _fill_rect(pvp_cur, (430, 540, 195, 95), GRAY_BGR)

    cfg = _fast_config()
    cfg.pvp.battles = 5
    cfg.pvp.claim_rewards = True
    nav = Navigator(
        adb=ScriptedMockAdb(z_screen, on_tap=z_tap),  # type: ignore[arg-type]
        config=cfg,
        stop_event=threading.Event(),
        log=lambda lvl, msg: None,
        debug_unknown_dir=tmp_path,
    )
    t0 = _time.monotonic()
    pvp.run_pvp(nav, timeout=20.0, cooldown_wait=10.0)
    elapsed = _time.monotonic() - t0
    assert elapsed < 7.0
    assert st["scr"] == "lobby"
    # Must NOT tap any opponent slot (x around 1250)
    assert not any(1150 <= x <= 1350 and 300 <= y <= 820 for _, x, y in st["taps"])

    # Purchase Pyroxene notice -> must click 取消 and finish without sleeping cooldown
    font_path = Path(r"C:\Windows\Fonts\msyh.ttc")
    pil_img = Image.new("RGB", (1920, 1080), (42, 48, 60))
    draw = ImageDraw.Draw(pil_img)
    draw.rounded_rectangle((460, 220, 1460, 860), radius=18, fill=(240, 243, 247))
    f_t = ImageFont.truetype(str(font_path), 40)
    f_b = ImageFont.truetype(str(font_path), 34)
    draw.text((960, 265), "通知", fill=(35, 52, 74), font=f_t, anchor="mm")
    draw.text((960, 480), "挑战券不足，是否消耗青辉石购买？", fill=(45, 60, 80), font=f_b, anchor="mm")
    draw.rounded_rectangle((630, 720, 870, 798), radius=10, fill=(210, 218, 228))
    draw.text((750, 759), "取消", fill=(32, 45, 62), font=f_b, anchor="mm")
    draw.rounded_rectangle((1050, 720, 1290, 798), radius=10, fill=(118, 212, 245))
    draw.text((1170, 759), "确认", fill=(32, 45, 62), font=f_b, anchor="mm")
    notice_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    _paste_template(notice_img, "modal_notice", 880, 215)

    pstate = {"scr": "notice", "taps": []}

    def n_screen() -> np.ndarray:
        return {"notice": notice_img, "pvp": pvp_zero_img, "lobby": lobby_img}[pstate["scr"]].copy()

    def n_tap(x: int, y: int) -> None:
        pstate["taps"].append((pstate["scr"], x, y))
        if pstate["scr"] == "notice":
            pstate["scr"] = "pvp"
        elif pstate["scr"] == "pvp" and y < 100:
            pstate["scr"] = "lobby"

    cfg2 = _fast_config()
    cfg2.pvp.battles = 5
    cfg2.pvp.claim_rewards = False
    nav2 = Navigator(
        adb=ScriptedMockAdb(n_screen, on_tap=n_tap),  # type: ignore[arg-type]
        config=cfg2,
        stop_event=threading.Event(),
        log=lambda lvl, msg: None,
        debug_unknown_dir=tmp_path,
    )
    t1 = _time.monotonic()
    pvp.run_pvp(nav2, timeout=20.0, cooldown_wait=10.0)
    assert (_time.monotonic() - t1) < 7.0
    assert pstate["scr"] == "lobby"
    assert any(scr == "notice" and 630 <= x <= 870 and 720 <= y <= 798 for scr, x, y in pstate["taps"])


def _render_ocr_text_box_screen(title: str, lines: List[Tuple[str, Tuple[int, int]]]) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    font_path = Path(r"C:\Windows\Fonts\msyh.ttc")
    pil_img = Image.new("RGB", (1920, 1080), (42, 48, 60))
    draw = ImageDraw.Draw(pil_img)
    f_b = ImageFont.truetype(str(font_path), 36)
    if title:
        draw.text((960, 160), title, fill=(240, 240, 240), font=f_b, anchor="mm")
    for text, (cx, cy) in lines:
        draw.text((cx, cy), text, fill=(240, 240, 240), font=f_b, anchor="mm")
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def test_free_pack_confirms_free_and_aborts_paid_pack(tmp_path: Path) -> None:
    from src.ocr import TextBox, clear_ocr_cache, set_ocr_backend

    lobby_img = make_mock_screen("lobby")
    pack_list_img = make_mock_screen("free_pack_modal", has_free=True)
    pack_done_img = make_mock_screen("free_pack_modal", has_free=False)
    confirm_img = make_mock_screen("free_pack_modal", has_free=False)
    confirm_img[0, 0] = (1, 2, 3)  # unique fingerprint for OCR cache

    # 1. Free pack -> must click 确认 (1145, 800) and complete
    free_boxes = [
        TextBox("购买青辉石", "购买青辉石", 0.99, 860, 130, 200, 50),
        TextBox("是否购买该商品?", "是否购买该商品?", 0.99, 820, 225, 280, 45),
        TextBox("每日免费礼包", "每日免费礼包", 0.99, 490, 345, 220, 45),
        TextBox("商品内容", "商品内容", 0.99, 1060, 490, 160, 42),
        TextBox("免费", "免费", 0.99, 1240, 680, 88, 42),
        TextBox("取消", "取消", 0.99, 725, 775, 100, 50),
        TextBox("确认", "确认", 0.99, 1095, 775, 100, 50),
    ]
    st = {"scr": "pack_list", "taps": []}

    def fp_screen() -> np.ndarray:
        return {"lobby": lobby_img, "pack_list": pack_list_img, "confirm": confirm_img, "pack_done": pack_done_img}[st["scr"]].copy()

    def fp_tap(x: int, y: int) -> None:
        st["taps"].append((st["scr"], x, y))
        if st["scr"] == "pack_list" and 440 <= x <= 710 and 700 <= y <= 790:
            st["scr"] = "confirm"
        elif st["scr"] == "confirm" and 1050 <= x <= 1250 and 750 <= y <= 840:
            st["scr"] = "pack_done"
        elif st["scr"] == "pack_done" and x > 1450 and y < 220:
            st["scr"] = "lobby"

    set_ocr_backend(lambda img: free_boxes if tuple(img[0, 0]) == (1, 2, 3) else [])
    try:
        clear_ocr_cache()
        nav = Navigator(
            adb=ScriptedMockAdb(fp_screen, on_tap=fp_tap),  # type: ignore[arg-type]
            config=_fast_config(),
            stop_event=threading.Event(),
            log=lambda lvl, msg: None,
            debug_unknown_dir=tmp_path,
        )
        free_pack.run_free_pack(nav)
        assert st["scr"] == "lobby"
        assert any(scr == "confirm" and 1050 <= x <= 1250 for scr, x, y in st["taps"])

        # 2. Paid pack -> MUST click 取消 (775, 800), NEVER 确认
        paid_boxes = [
            TextBox("购买青辉石", "购买青辉石", 0.99, 860, 130, 200, 50),
            TextBox("是否购买该商品?", "是否购买该商品?", 0.99, 820, 225, 280, 45),
            TextBox("欢迎礼包", "欢迎礼包", 0.99, 490, 345, 220, 45),
            TextBox("商品内容", "商品内容", 0.99, 1060, 490, 160, 42),
            TextBox("3", "3", 0.99, 1240, 680, 60, 42),
            TextBox("取消", "取消", 0.99, 725, 775, 100, 50),
            TextBox("确认", "确认", 0.99, 1095, 775, 100, 50),
        ]
        st2 = {"scr": "confirm", "taps": []}

        def paid_tap(x: int, y: int) -> None:
            st2["taps"].append((st2["scr"], x, y))
            if st2["scr"] == "confirm":
                assert 650 <= x <= 850, f"MUST click cancel on paid pack, clicked ({x},{y})"
                st2["scr"] = "pack_done"
            elif st2["scr"] == "pack_done":
                st2["scr"] = "lobby"

        set_ocr_backend(lambda img: paid_boxes if tuple(img[0, 0]) == (1, 2, 3) else [])
        clear_ocr_cache()
        nav2 = Navigator(
            adb=ScriptedMockAdb(lambda: {"confirm": confirm_img, "pack_done": pack_done_img, "lobby": lobby_img}[st2["scr"]].copy(), on_tap=paid_tap),  # type: ignore[arg-type]
            config=_fast_config(),
            stop_event=threading.Event(),
            log=lambda lvl, msg: None,
            debug_unknown_dir=tmp_path,
        )
        free_pack.run_free_pack(nav2)
        assert st2["scr"] == "lobby"
    finally:
        set_ocr_backend(None)


def test_loading_tip_with_recruit_does_not_trigger_risk_guard(tmp_path: Path) -> None:
    from src.ocr import TextBox, clear_ocr_cache, set_ocr_backend

    loading_img = _blank_screen(seed=91)
    lobby_img = make_mock_screen("lobby")
    calls = {"i": 0}
    logs: List[str] = []

    def screen_fn() -> np.ndarray:
        calls["i"] += 1
        return loading_img if calls["i"] <= 2 else lobby_img

    loading_boxes = [
        TextBox("正在加载中...", "正在加载中...", 0.99, 1500, 960, 220, 50),
        TextBox("还未持有的成员可以通过收集神名文字来进行招募", "还未持有的成员可以通过收集神名文字来进行招募", 0.99, 600, 820, 720, 46),
    ]
    set_ocr_backend(lambda img: loading_boxes if img[0, 0, 0] == loading_img[0, 0, 0] else [])
    try:
        clear_ocr_cache()
        adb = ScriptedMockAdb(screen_fn)
        nav = Navigator(
            adb=adb,  # type: ignore[arg-type]
            config=_fast_config(),
            stop_event=threading.Event(),
            log=lambda lvl, msg: logs.append(msg),
            debug_unknown_dir=tmp_path,
        )
        TaskStateMachine(
            task_id="load_guard",
            nav=nav,
            step_fn=lambda ctx, scr, cur: step_done("进入大厅") if cur == "lobby" else step_unexpected("x"),
            timeout=5.0,
        ).run()
        assert not any("安全拦截" in m for m in logs)
        assert len(adb.taps) == 0
    finally:
        set_ocr_backend(None)


def test_crafting_insufficient_material_notice_skips_safely(tmp_path: Path) -> None:
    from src.ocr import TextBox, clear_ocr_cache, set_ocr_backend
    from src.tasks import crafting

    qc_img = _blank_screen(seed=44)
    _paste_template(qc_img, "modal_quick_craft", 850, 115)
    _paste_template(qc_img, "modal_close_x", 1785, 130)
    _fill_rect(qc_img, (1495, 845, 350, 95), YELLOW_BGR)

    notice_img = make_mock_screen("popup_notice", cx=890)
    notice_img[0, 0] = (9, 8, 7)
    lobby_img = make_mock_screen("lobby")

    st = {"scr": "quick_craft_modal", "logs": []}

    def c_screen() -> np.ndarray:
        return {"quick_craft_modal": qc_img, "notice": notice_img, "lobby": lobby_img}[st["scr"]].copy()

    def c_tap(x: int, y: int) -> None:
        if st["scr"] == "quick_craft_modal" and 1495 <= x <= 1845 and 845 <= y <= 940:
            st["scr"] = "notice"
        elif st["scr"] == "notice":
            st["scr"] = "lobby"

    insuff_boxes = [
        TextBox("通知", "通知", 0.99, 910, 220, 100, 46),
        TextBox("启动石不足，无法开始制造", "启动石不足，无法开始制造", 0.99, 760, 480, 400, 46),
        TextBox("确认", "确认", 0.99, 910, 750, 100, 48),
    ]
    set_ocr_backend(lambda img: insuff_boxes if tuple(img[0, 0]) == (9, 8, 7) else [])
    try:
        clear_ocr_cache()
        nav = Navigator(
            adb=ScriptedMockAdb(c_screen, on_tap=c_tap),  # type: ignore[arg-type]
            config=_fast_config(),
            stop_event=threading.Event(),
            log=lambda lvl, msg: st["logs"].append(msg),
            debug_unknown_dir=tmp_path,
        )
        crafting.run_crafting(nav)
        assert st["scr"] == "lobby"
        assert any("材料不足" in m for m in st["logs"])
        assert not any("快速制造已开始" in m for m in st["logs"])
    finally:
        set_ocr_backend(None)


def test_normal_sweep_uses_count_and_max(tmp_path: Path) -> None:
    from src.tasks import normal_sweep

    rng = np.random.default_rng(77)
    lobby_img = make_mock_screen("lobby")

    def make_modal(checked: bool, swept: bool) -> np.ndarray:
        img = _blank_screen(seed=55)
        _paste_template(img, "modal_quick_sweep", 815, 115)
        _paste_template(img, "modal_close_x", 1668, 188)
        img[420:500, 90:450] = rng.integers(60, 210, size=(80, 360, 3), dtype=np.uint8)
        if checked:
            _fill_rect(img, (1750, 438, 55, 44), BLUE_BGR)
        else:
            _fill_rect(img, (1750, 438, 55, 44), (240, 240, 240))
            cv2.rectangle(img, (1755, 443), (1800, 477), (70, 70, 70), 3)
        _fill_rect(img, (1750, 561, 55, 44), (74, 74, 74))
        _fill_rect(img, (1750, 684, 55, 44), (74, 74, 74))
        _fill_rect(img, (1490, 855, 360, 90), YELLOW_BGR if (checked and not swept) else GRAY_BGR)
        return img

    st = {"scr": "hard_sweep_modal", "checked": False, "swept": False, "plus_taps": 0}

    def ns_tap(x: int, y: int) -> None:
        if st["scr"] == "hard_sweep_modal":
            if 1750 <= x <= 1805 and 435 <= y <= 485:
                st["checked"] = True
            elif 1090 <= x <= 1145 and 860 <= y <= 915:
                st["plus_taps"] += 1
            elif 1490 <= x <= 1850 and 855 <= y <= 945 and st["checked"]:
                st["scr"] = "sweep_done"
            elif x > 1650 and y < 250:
                st["scr"] = "lobby"
        elif st["scr"] == "sweep_done":
            st["swept"] = True
            st["scr"] = "hard_sweep_modal"

    cfg = _fast_config()
    cfg.normal_sweep.preset_tabs = [1]
    cfg.normal_sweep.use_max = False
    cfg.normal_sweep.count = 3
    nav = Navigator(
        adb=ScriptedMockAdb(
            lambda: make_modal(st["checked"], st["swept"]) if st["scr"] == "hard_sweep_modal" else (make_mock_screen("popup_sweep_done") if st["scr"] == "sweep_done" else lobby_img),  # type: ignore[arg-type]
            on_tap=ns_tap,
        ),
        config=cfg,
        stop_event=threading.Event(),
        log=lambda lvl, msg: None,
        debug_unknown_dir=tmp_path,
    )
    normal_sweep.run_normal_sweep(nav)
    assert st["swept"] is True
    assert st["plus_taps"] == 2
    assert st["scr"] == "lobby"


def test_momotalk_and_story_fsm_flows_including_combat_skip(tmp_path: Path) -> None:
    from src.ocr import TextBox, clear_ocr_cache, set_ocr_backend
    from src.tasks import momotalk, story

    # Distinct solid-color frames keyed by BGR[0,0]
    def frame_tag(tag: int) -> np.ndarray:
        img = np.full((1080, 1920, 3), 20, dtype=np.uint8)
        img[0, 0] = (tag, tag, 255)
        return img

    f_momo_reply = frame_tag(1)
    f_momo_story_btn = frame_tag(2)
    f_story_play = frame_tag(3)
    f_story_skip = frame_tag(4)
    f_momo_empty = frame_tag(5)
    f_momo_flash = frame_tag(6)
    f_momo_reward = frame_tag(7)
    f_momo_old_story_and_reply = frame_tag(8)
    f_lobby = make_mock_screen("lobby")

    ocr_map = {
        1: [
            TextBox("桃信", "桃信", 0.99, 280, 160, 100, 40),
            TextBox("未读信息(1)", "未读信息(1)", 0.99, 360, 240, 200, 40),
            TextBox("未读", "未读", 0.99, 710, 240, 100, 40),
            TextBox("|回复", "|回复", 0.99, 1170, 640, 86, 46),
            TextBox("进入花子的好感故事", "进入花子的好感故事", 0.99, 1296, 360, 272, 38),
        ],
        2: [
            TextBox("桃信", "桃信", 0.99, 280, 160, 100, 40),
            TextBox("未读信息(1)", "未读信息(1)", 0.99, 360, 240, 200, 40),
            TextBox("未读", "未读", 0.99, 710, 240, 100, 40),
            TextBox("进入好感故事", "进入好感故事", 0.99, 1260, 810, 250, 60),
        ],
        3: [
            TextBox("自动", "自动", 0.99, 1580, 35, 80, 45),
            TextBox("菜单", "菜单", 0.99, 1765, 35, 80, 45),
        ],
        4: [
            TextBox("概要", "概要", 0.99, 910, 185, 100, 45),
            TextBox("是否跳过该故事?", "是否跳过该故事?", 0.99, 820, 640, 280, 45),
            TextBox("取消", "取消", 0.99, 720, 760, 96, 46),
            TextBox("确认", "确认", 0.99, 1100, 760, 96, 46),
        ],
        5: [
            TextBox("桃信", "桃信", 0.99, 280, 160, 100, 40),
            TextBox("未读信息(0)", "未读信息(0)", 0.99, 360, 240, 200, 40),
            TextBox("未读", "未读", 0.99, 710, 240, 100, 40),
        ],
        6: [
            TextBox("未读信息(1)", "未读信息(1)", 0.99, 344, 244, 212, 44),
            TextBox("好感故事奖励", "好感故事奖励", 0.99, 1278, 606, 195, 40),
        ],
        7: [
            TextBox("获得奖励!", "获得奖励!", 0.99, 870, 215, 180, 50),
            TextBox("青辉石", "青辉石", 0.99, 900, 400, 120, 44),
            TextBox("点击继续", "点击继续", 0.99, 880, 925, 160, 44),
        ],
        8: [
            TextBox("桃信", "桃信", 0.99, 280, 160, 100, 40),
            TextBox("未读信息(1)", "未读信息(1)", 0.99, 360, 240, 200, 40),
            TextBox("未读", "未读", 0.99, 710, 240, 100, 40),
            TextBox("进入花子的好感故事", "进入花子的好感故事", 0.99, 1296, 861, 272, 38),
        ],
    }

    mst = {"scr": "reply", "menu": False, "reward_dismissed": False, "momo_logs": []}

    def m_screen() -> np.ndarray:
        return {
            "reply": f_momo_reply,
            "pink_btn": f_momo_old_story_and_reply,
            "story_btn": f_momo_story_btn,
            "play": f_story_play,
            "skip": f_story_skip,
            "flash": f_momo_flash,
            "reward": f_momo_reward,
            "empty": f_momo_empty,
            "lobby": f_lobby,
        }[mst["scr"]].copy()

    def m_tap(x: int, y: int) -> None:
        if mst["scr"] == "reply":
            # MUST tap '|回复' option (y >= 680), NOT the older pink story button above (y ~ 379)
            assert y >= 680, f"Expected reply tap below header, got ({x},{y})"
            mst["scr"] = "pink_btn"
        elif mst["scr"] == "pink_btn":
            assert 830 <= y <= 920
            mst["scr"] = "story_btn"
        elif mst["scr"] == "story_btn" and 1200 <= x <= 1600:
            mst["scr"] = "play"
        elif mst["scr"] == "play":
            if not mst["menu"] and y < 100:
                mst["menu"] = True
            elif mst["menu"] and y >= 130:
                mst["scr"] = "skip"
        elif mst["scr"] == "skip" and x >= 1000:
            mst["scr"] = "flash"
        elif mst["scr"] == "reward":
            mst["reward_dismissed"] = True
            mst["scr"] = "empty"
        elif mst["scr"] == "empty" and x >= 1640 and y < 220:
            mst["scr"] = "lobby"

    # Advance golden flash -> reward popup automatically after first wait
    flash_reads = {"n": 0}
    orig_m_screen = m_screen

    def m_screen_with_flash() -> np.ndarray:
        if mst["scr"] == "flash":
            flash_reads["n"] += 1
            if flash_reads["n"] >= 2:
                mst["scr"] = "reward"
        return orig_m_screen()

    # Put a red unread badge on row 1 for active chat frames
    for fr in (f_momo_reply, f_momo_old_story_and_reply, f_momo_story_btn, f_momo_flash):
        _fill_rect(fr, (940, 345, 62, 62), (0, 60, 255))

    set_ocr_backend(lambda img: ocr_map.get(int(img[0, 0, 0]), []) if img[0, 0, 2] == 255 else [])
    try:
        clear_ocr_cache()
        cfg_m = _fast_config()
        cfg_m.momotalk.max_chats = 1
        cfg_m.momotalk.skip_story = True
        nav_m = Navigator(
            adb=ScriptedMockAdb(m_screen_with_flash, on_tap=m_tap),  # type: ignore[arg-type]
            config=cfg_m,
            stop_event=threading.Event(),
            log=lambda lvl, msg: mst["momo_logs"].append(msg),
            debug_unknown_dir=tmp_path,
        )
        momotalk.run_momotalk(nav_m, timeout=20.0, max_steps=40)
        assert mst["reward_dismissed"] is True
        assert mst["scr"] == "lobby"
        assert any("跳过好感故事 1 篇" in m for m in mst["momo_logs"])

        # Story combat stage guard: '新' + '入场' + '战斗' must tap Back (85, 58), NOT enter combat!
        f_hub = frame_tag(10)
        f_ep_combat = frame_tag(11)
        f_mini_done = frame_tag(12)
        ocr_map.update(
            {
                10: [
                    TextBox("故事", "故事", 0.99, 150, 20, 100, 40),
                    TextBox("小故事", "小故事", 0.99, 1130, 550, 120, 50),
                    TextBox("社团故事", "社团故事", 0.99, 1540, 550, 140, 50),
                ],
                11: [
                    TextBox("选择剧情", "选择剧情", 0.99, 160, 20, 160, 40),
                    TextBox("新", "新", 0.99, 1020, 460, 45, 40),
                    TextBox("战斗", "战斗", 0.99, 1640, 440, 80, 38),
                    TextBox("入场", "入场", 0.99, 1625, 490, 96, 56),
                ],
                12: [
                    TextBox("小故事", "小故事", 0.99, 160, 20, 140, 40),
                ],
            }
        )
        sst = {"scr": "hub", "logs": [], "combat_entered": False}

        def s_screen() -> np.ndarray:
            return {"hub": f_hub, "ep": f_ep_combat, "mini": f_mini_done, "lobby": f_lobby}[sst["scr"]].copy()

        def s_tap(x: int, y: int) -> None:
            if sst["scr"] == "hub":
                sst["scr"] = "ep"
            elif sst["scr"] == "ep":
                if x >= 1500:
                    sst["combat_entered"] = True
                elif x < 150 and y < 100:
                    sst["scr"] = "lobby"

        cfg_s = _fast_config()
        cfg_s.story.include_mini = True
        cfg_s.story.include_group = False
        cfg_s.story.include_main = False
        nav_s = Navigator(
            adb=ScriptedMockAdb(s_screen, on_tap=s_tap),  # type: ignore[arg-type]
            config=cfg_s,
            stop_event=threading.Event(),
            log=lambda lvl, msg: sst["logs"].append(msg),
            debug_unknown_dir=tmp_path,
        )
        # Note: hub -> ep (combat detected -> back -> lobby)
        # Override back tap target so we verify TaskStateMachine stops cleanly once hub finishes
        try:
            story.run_story(nav_s, timeout=5.0, max_steps=10)
        except TaskTimeoutError:
            pass
        assert not sst["combat_entered"]
        assert any("战斗关卡" in m for m in sst["logs"])
    finally:
        set_ocr_backend(None)


def test_momotalk_single_option_reply_at_bottom_taps_without_swipe_loop(tmp_path: Path) -> None:
    from src.ocr import TextBox, clear_ocr_cache, set_ocr_backend
    from src.tasks import momotalk

    def frame_tag(tag: int) -> np.ndarray:
        img = np.full((1080, 1920, 3), 20, dtype=np.uint8)
        img[0, 0] = (tag, tag, 255)
        return img

    f_single_reply = frame_tag(21)
    f_clipped_reply = frame_tag(22)
    f_empty = frame_tag(23)
    f_lobby = make_mock_screen("lobby")
    _fill_rect(f_single_reply, (940, 345, 62, 62), (0, 60, 255))
    _fill_rect(f_clipped_reply, (940, 345, 62, 62), (0, 60, 255))

    ocr_map = {
        21: [
            TextBox("桃信", "桃信", 0.99, 280, 160, 100, 40),
            TextBox("未读信息(1)", "未读信息(1)", 0.99, 360, 240, 200, 40),
            TextBox("未读", "未读", 0.99, 710, 240, 100, 40),
            # Single-option reply card: header sits at cy=778 (< 835) -> must tap directly with 0 swipes
            TextBox("｜回复", "｜回复", 0.99, 1170, 755, 86, 46),
        ],
        22: [
            TextBox("桃信", "桃信", 0.99, 280, 160, 100, 40),
            TextBox("未读信息(1)", "未读信息(1)", 0.99, 360, 240, 200, 40),
            TextBox("未读", "未读", 0.99, 710, 240, 100, 40),
            # Genuinely clipped reply card stuck at cy=850 -> at most 1 swipe then tap (1430, 885)
            TextBox("回复！", "回复！", 0.99, 1170, 827, 86, 46),
        ],
        23: [
            TextBox("桃信", "桃信", 0.99, 280, 160, 100, 40),
            TextBox("未读信息(0)", "未读信息(0)", 0.99, 360, 240, 200, 40),
            TextBox("未读", "未读", 0.99, 710, 240, 100, 40),
        ],
    }

    set_ocr_backend(lambda img: ocr_map.get(int(img[0, 0, 0]), []) if img[0, 0, 2] == 255 else [])
    try:
        # Case A: cy=778 single-option reply -> 0 swipes, taps (1430, 856)
        clear_ocr_cache()
        st_a = {"scr": "reply"}

        def tap_a(x: int, y: int) -> None:
            if st_a["scr"] == "reply":
                assert 840 <= y <= 875, f"Expected direct tap on single-option reply, got ({x},{y})"
                st_a["scr"] = "empty"
            elif st_a["scr"] == "empty" and x >= 1640 and y < 220:
                st_a["scr"] = "lobby"

        adb_a = ScriptedMockAdb(
            lambda: {"reply": f_single_reply, "empty": f_empty, "lobby": f_lobby}[st_a["scr"]],
            on_tap=tap_a,
        )
        cfg_a = _fast_config()
        cfg_a.momotalk.max_chats = 5
        nav_a = Navigator(
            adb=adb_a,  # type: ignore[arg-type]
            config=cfg_a,
            stop_event=threading.Event(),
            log=lambda lvl, msg: None,
            debug_unknown_dir=tmp_path,
        )
        momotalk.run_momotalk(nav_a, timeout=15.0, max_steps=30)
        assert st_a["scr"] == "lobby"
        assert len(adb_a.swipes) == 0

        # Case B: cy=850 stuck clipped reply -> max 1 swipe, then taps (1430, 885)
        clear_ocr_cache()
        st_b = {"scr": "reply", "tapped_reply": False}

        def tap_b(x: int, y: int) -> None:
            if st_b["scr"] == "reply":
                assert y == 885, f"Expected clamped reply tap y=885, got ({x},{y})"
                st_b["tapped_reply"] = True
                st_b["scr"] = "empty"
            elif st_b["scr"] == "empty" and x >= 1640 and y < 220:
                st_b["scr"] = "lobby"

        adb_b = ScriptedMockAdb(
            lambda: {"reply": f_clipped_reply, "empty": f_empty, "lobby": f_lobby}[st_b["scr"]],
            on_tap=tap_b,
        )
        cfg_b = _fast_config()
        cfg_b.momotalk.max_chats = 5
        nav_b = Navigator(
            adb=adb_b,  # type: ignore[arg-type]
            config=cfg_b,
            stop_event=threading.Event(),
            log=lambda lvl, msg: None,
            debug_unknown_dir=tmp_path,
        )
        momotalk.run_momotalk(nav_b, timeout=15.0, max_steps=30)
        assert st_b["tapped_reply"] is True
        assert st_b["scr"] == "lobby"
        assert len(adb_b.swipes) == 1
    finally:
        set_ocr_backend(None)


def test_momotalk_no_right_swipes_after_finish_and_scrolls_left_list(tmp_path: Path) -> None:
    from src.ocr import TextBox, clear_ocr_cache, set_ocr_backend
    from src.tasks import momotalk

    def frame_tag(tag: int) -> np.ndarray:
        img = np.full((1080, 1920, 3), 20, dtype=np.uint8)
        img[0, 0] = (tag, tag, 255)
        return img

    f_select = frame_tag(31)
    f_row0_done = frame_tag(32)
    f_row4_done = frame_tag(33)
    f_scrolled = frame_tag(34)
    f_empty = frame_tag(35)
    f_lobby = make_mock_screen("lobby")

    # Initial viewport: badges at y=376 (row 0) and y=839 (row 4), unselected white rows
    _fill_rect(f_select, (840, 330, 95, 25), (248, 247, 243))
    _fill_rect(f_select, (840, 793, 95, 25), (248, 247, 243))
    _fill_rect(f_select, (945, 355, 50, 42), (0, 60, 255))
    _fill_rect(f_select, (945, 818, 50, 42), (0, 60, 255))
    # Row 0 finished -> red badge STILL visible while selected (blue-gray highlight!)
    _fill_rect(f_row0_done, (840, 330, 95, 25), (233, 229, 218))
    _fill_rect(f_row0_done, (840, 793, 95, 25), (248, 247, 243))
    _fill_rect(f_row0_done, (945, 355, 50, 42), (0, 60, 255))
    _fill_rect(f_row0_done, (945, 818, 50, 42), (0, 60, 255))
    # Row 4 finished -> blue-gray highlight on row 4, badge still visible while selected
    _fill_rect(f_row4_done, (840, 793, 95, 25), (233, 229, 218))
    _fill_rect(f_row4_done, (945, 818, 50, 42), (0, 60, 255))
    # After scrolling left list -> previously selected student scrolled up to y=377 (still blue-gray + badge!),
    # while new unselected student appears at y=493 (white + badge!) -> MUST skip y=377 and tap y=493!
    _fill_rect(f_scrolled, (360, 340, 400, 400), (95, 95, 95))
    _fill_rect(f_scrolled, (840, 330, 95, 25), (233, 229, 218))
    _fill_rect(f_scrolled, (945, 355, 50, 42), (0, 60, 255))
    _fill_rect(f_scrolled, (840, 448, 95, 25), (248, 247, 243))
    _fill_rect(f_scrolled, (945, 472, 50, 42), (0, 60, 255))

    ocr_map = {
        31: [
            TextBox("桃信", "桃信", 0.99, 280, 160, 100, 40),
            TextBox("未读信息(3)", "未读信息(3)", 0.99, 360, 240, 200, 40),
            TextBox("未读", "未读", 0.99, 710, 240, 100, 40),
            TextBox("请选择成员", "请选择成员", 0.99, 1300, 560, 180, 46),
        ],
        32: [
            TextBox("桃信", "桃信", 0.99, 280, 160, 100, 40),
            TextBox("未读信息(2)", "未读信息(2)", 0.99, 360, 240, 200, 40),
            TextBox("未读", "未读", 0.99, 710, 240, 100, 40),
        ],
        33: [
            TextBox("桃信", "桃信", 0.99, 280, 160, 100, 40),
            TextBox("未读信息(1)", "未读信息(1)", 0.99, 360, 240, 200, 40),
            TextBox("未读", "未读", 0.99, 710, 240, 100, 40),
        ],
        34: [
            TextBox("桃信", "桃信", 0.99, 280, 160, 100, 40),
            TextBox("未读信息(1)", "未读信息(1)", 0.99, 360, 240, 200, 40),
            TextBox("未读", "未读", 0.99, 710, 240, 100, 40),
        ],
        35: [
            TextBox("桃信", "桃信", 0.99, 280, 160, 100, 40),
            TextBox("未读信息(0)", "未读信息(0)", 0.99, 360, 240, 200, 40),
            TextBox("未读", "未读", 0.99, 710, 240, 100, 40),
        ],
    }

    st = {"scr": "select", "selected_scrolled": False}

    def on_tap(x: int, y: int) -> None:
        if st["scr"] == "select" and 500 <= x <= 700 and 340 <= y <= 415:
            st["scr"] = "row0"
        elif st["scr"] == "row0" and 500 <= x <= 700 and 800 <= y <= 875:
            st["scr"] = "row4"
        elif st["scr"] == "scrolled" and 500 <= x <= 700:
            assert 460 <= y <= 525, f"Must skip still-selected row at y=377 and tap y=493, got ({x},{y})"
            st["selected_scrolled"] = True
            st["scr"] = "empty"
        elif st["scr"] == "empty" and x >= 1640 and y < 220:
            st["scr"] = "lobby"

    class LeftScrollMockAdb(ScriptedMockAdb):
        def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 320) -> None:
            super().swipe(x1, y1, x2, y2, duration_ms=duration_ms)
            if x1 == 600 and y1 > y2 and st["scr"] == "row4":
                st["scr"] = "scrolled"

    set_ocr_backend(lambda img: ocr_map.get(int(img[0, 0, 0]), []) if img[0, 0, 2] == 255 else [])
    try:
        clear_ocr_cache()
        adb = LeftScrollMockAdb(
            lambda: {
                "select": f_select,
                "row0": f_row0_done,
                "row4": f_row4_done,
                "scrolled": f_scrolled,
                "empty": f_empty,
                "lobby": f_lobby,
            }[st["scr"]],
            on_tap=on_tap,
        )
        cfg = _fast_config()
        cfg.momotalk.max_chats = 10
        nav = Navigator(
            adb=adb,  # type: ignore[arg-type]
            config=cfg,
            stop_event=threading.Event(),
            log=lambda lvl, msg: None,
            debug_unknown_dir=tmp_path,
        )
        momotalk.run_momotalk(nav, timeout=15.0, max_steps=40)
        assert st["selected_scrolled"] is True
        assert st["scr"] == "lobby"
        # ZERO right-pane swipes!
        assert not [s for s in adb.swipes if s[0] >= 1050]
        # Exactly 1 left-list swipe down
        assert [(600, 820, 600, 360)] == adb.swipes
    finally:
        set_ocr_backend(None)


def test_story_grid_template_badge_and_pagination_without_ocr_new(tmp_path: Path) -> None:
    from src.ocr import TextBox, clear_ocr_cache, set_ocr_backend
    from src.tasks import story

    def tagged(tag: int) -> np.ndarray:
        img = np.full((1080, 1920, 3), 240, dtype=np.uint8)
        img[0, 0] = (tag, tag, 255)
        return img

    f_hub = tagged(41)
    _paste_template(f_hub, "btn_settings", 1716, 16)
    f_mini_p1 = tagged(42)
    f_mini_p2 = tagged(43)
    f_mini_p2_done = tagged(44)
    f_ep = tagged(45)
    f_play = tagged(46)
    f_skip = tagged(47)
    f_reward = tagged(48)
    f_lobby = make_mock_screen("lobby")

    # Right chevron '>' on page 1 only (dark-blue pixels inside [500:580, 1845:1900])
    _fill_rect(f_mini_p1, (1855, 515, 25, 50), (140, 100, 60))
    # Paste real badge_story_new.png at canonical slot (0,1) on page 2 ONLY (OCR returns NO '新'!)
    _paste_template(f_mini_p2, "badge_story_new", 1014, 224)

    ocr_map = {
        41: [
            TextBox("故事", "故事", 0.99, 150, 20, 100, 40),
            TextBox("小故事", "小故事", 0.99, 1130, 550, 120, 50),
            TextBox("社团故事", "社团故事", 0.99, 1540, 550, 140, 50),
        ],
        42: [
            TextBox("小故事", "小故事", 0.99, 154, 5, 137, 56),
            TextBox("已读条目", "已读条目", 0.99, 534, 255, 220, 40),
        ],
        43: [
            TextBox("小故事", "小故事", 0.99, 154, 5, 137, 56),
            TextBox("海兰德运行日志", "海兰德运行日志", 0.99, 1396, 252, 268, 47),
        ],
        44: [
            TextBox("小故事", "小故事", 0.99, 154, 5, 137, 56),
            TextBox("海兰德运行日志", "海兰德运行日志", 0.99, 1396, 252, 268, 47),
        ],
        45: [
            TextBox("选择剧情", "选择剧情", 0.99, 148, 3, 185, 60),
            TextBox("新", "新", 0.99, 1024, 442, 40, 38),
            TextBox("入场", "入场", 0.99, 1624, 489, 98, 63),
        ],
        46: [
            TextBox("自动", "自动", 0.99, 1580, 35, 80, 45),
            TextBox("菜单", "菜单", 0.99, 1765, 35, 80, 45),
        ],
        47: [
            TextBox("概要", "概要", 0.99, 910, 185, 100, 45),
            TextBox("是否跳过该故事?", "是否跳过该故事?", 0.99, 820, 640, 280, 45),
            TextBox("取消", "取消", 0.99, 720, 760, 96, 46),
            TextBox("确认", "确认", 0.99, 1100, 760, 96, 46),
        ],
        48: [
            TextBox("获得奖励!", "获得奖励!", 0.99, 870, 215, 180, 50),
        ],
    }

    st = {"scr": "mini_p1", "menu": False, "cleared": False, "page_turns": 0, "entered_p2": False}

    def on_tap(x: int, y: int) -> None:
        if st["scr"] == "mini_p1":
            if x >= 1840:
                st["page_turns"] += 1
                st["scr"] = "mini_p2"
        elif st["scr"] == "mini_p2":
            if 1150 <= x <= 1650 and 220 <= y <= 410:
                st["entered_p2"] = True
                st["scr"] = "ep"
            elif x < 150 and y < 100:
                st["scr"] = "hub"
        elif st["scr"] == "mini_p2_done":
            if x < 150 and y < 100:
                st["scr"] = "hub"
        elif st["scr"] == "ep":
            if x >= 1500:
                st["scr"] = "play"
        elif st["scr"] == "play":
            if not st["menu"] and y < 100:
                st["menu"] = True
            elif st["menu"] and y >= 130:
                st["menu"] = False
                st["scr"] = "skip"
        elif st["scr"] == "skip" and x >= 1000:
            st["cleared"] = True
            st["scr"] = "reward"
        elif st["scr"] == "reward":
            st["scr"] = "mini_p2_done"
        elif st["scr"] == "hub" and x >= 1640 and y < 220:
            st["scr"] = "lobby"

    set_ocr_backend(lambda img: ocr_map.get(int(img[0, 0, 0]), []) if img[0, 0, 2] == 255 else [])
    try:
        clear_ocr_cache()
        cfg = _fast_config()
        cfg.story.include_mini = True
        cfg.story.include_group = False
        cfg.story.include_main = False
        cfg.story.max_episodes = 5
        nav = Navigator(
            adb=ScriptedMockAdb(
                lambda: {
                    "hub": f_hub,
                    "mini_p1": f_mini_p1,
                    "mini_p2": f_mini_p2,
                    "mini_p2_done": f_mini_p2_done,
                    "ep": f_ep,
                    "play": f_play,
                    "skip": f_skip,
                    "reward": f_reward,
                    "lobby": f_lobby,
                }[st["scr"]].copy(),
                on_tap=on_tap,
            ),  # type: ignore[arg-type]
            config=cfg,
            stop_event=threading.Event(),
            log=lambda lvl, msg: None,
            debug_unknown_dir=tmp_path,
        )
        story.run_story(nav, timeout=20.0, max_steps=60)
        assert st["page_turns"] == 1
        assert st["entered_p2"] is True
        assert st["cleared"] is True
        assert st["scr"] == "lobby"
    finally:
        set_ocr_backend(None)


def test_story_episodes_unlock_wait_slanted_new_and_multi_clear(tmp_path: Path) -> None:
    from src.ocr import TextBox, clear_ocr_cache, set_ocr_backend
    from src.tasks import story

    def tagged(tag: int) -> np.ndarray:
        img = np.full((1080, 1920, 3), 240, dtype=np.uint8)
        img[0, 0] = (tag, tag, 255)
        return img

    f_ep_anim = tagged(51)
    f_ep_slanted = tagged(52)
    f_ep_combat = tagged(53)
    f_mini_done = tagged(57)
    _paste_template(f_mini_done, "btn_settings", 1716, 16)
    f_hub_done = tagged(58)
    _paste_template(f_hub_done, "btn_settings", 1716, 16)
    f_play = tagged(54)
    f_skip = tagged(55)
    f_reward = tagged(56)
    f_lobby = make_mock_screen("lobby")

    ocr_map = {
        57: [TextBox("小故事", "小故事", 0.99, 154, 5, 137, 56)],
        58: [
            TextBox("故事", "故事", 0.99, 150, 20, 100, 40),
            TextBox("小故事", "小故事", 0.99, 1130, 550, 120, 50),
            TextBox("社团故事", "社团故事", 0.99, 1540, 550, 140, 50),
        ],
        51: [
            TextBox("选择剧情", "选择剧情", 0.99, 148, 3, 185, 60),
            TextBox("???", "???", 0.99, 1130, 354, 67, 51),
        ],
        52: [
            TextBox("选择剧情", "选择剧情", 0.99, 148, 3, 185, 60),
            # Slanted lower row: x=820 (< old ROI 960!)
            TextBox("新", "新", 0.99, 820, 660, 40, 38),
            TextBox("入场", "入场", 0.99, 1520, 710, 96, 56),
        ],
        53: [
            TextBox("选择剧情", "选择剧情", 0.99, 148, 3, 185, 60),
            TextBox("新", "新", 0.99, 950, 450, 40, 38),
            TextBox("战斗", "战斗", 0.99, 1640, 430, 80, 38),
            TextBox("入场", "入场", 0.99, 1620, 490, 96, 56),
        ],
        54: [
            TextBox("自动", "自动", 0.99, 1580, 35, 80, 45),
            TextBox("菜单", "菜单", 0.99, 1765, 35, 80, 45),
        ],
        55: [
            TextBox("概要", "概要", 0.99, 910, 185, 100, 45),
            TextBox("是否跳过该故事?", "是否跳过该故事?", 0.99, 820, 640, 280, 45),
            TextBox("取消", "取消", 0.99, 720, 760, 96, 46),
            TextBox("确认", "确认", 0.99, 1100, 760, 96, 46),
        ],
        56: [
            TextBox("获得奖励!", "获得奖励!", 0.99, 870, 215, 180, 50),
        ],
    }

    st = {"scr": "anim", "anim_reads": 0, "cleared": 0, "menu": False, "combat_entered": False}

    def screen_fn() -> np.ndarray:
        if st["scr"] == "anim":
            st["anim_reads"] += 1
            if st["anim_reads"] >= 3:
                st["scr"] = "slanted"
        return {
            "anim": f_ep_anim,
            "slanted": f_ep_slanted,
            "combat": f_ep_combat,
            "mini_done": f_mini_done,
            "hub_done": f_hub_done,
            "play": f_play,
            "skip": f_skip,
            "reward": f_reward,
            "lobby": f_lobby,
        }[st["scr"]].copy()

    def on_tap(x: int, y: int) -> None:
        if st["scr"] == "slanted" and 1480 <= x <= 1650:
            st["scr"] = "play"
        elif st["scr"] == "combat":
            if x >= 1450:
                st["combat_entered"] = True
            elif x < 150 and y < 100:
                st["scr"] = "mini_done"
        elif st["scr"] == "mini_done" and x < 150 and y < 100:
            st["scr"] = "hub_done"
        elif st["scr"] == "hub_done" and x >= 1640 and y < 220:
            st["scr"] = "lobby"
        elif st["scr"] == "play":
            if not st["menu"] and y < 100:
                st["menu"] = True
            elif st["menu"] and y >= 130:
                st["menu"] = False
                st["scr"] = "skip"
        elif st["scr"] == "skip" and x >= 1000:
            st["cleared"] += 1
            st["scr"] = "reward"
        elif st["scr"] == "reward":
            st["scr"] = "slanted" if st["cleared"] < 2 else "combat"

    set_ocr_backend(lambda img: ocr_map.get(int(img[0, 0, 0]), []) if img[0, 0, 2] == 255 else [])
    try:
        clear_ocr_cache()
        cfg = _fast_config()
        cfg.story.include_mini = True
        cfg.story.include_group = False
        cfg.story.include_main = False
        cfg.story.max_episodes = 5
        nav = Navigator(
            adb=ScriptedMockAdb(screen_fn, on_tap=on_tap),  # type: ignore[arg-type]
            config=cfg,
            stop_event=threading.Event(),
            log=lambda lvl, msg: None,
            debug_unknown_dir=tmp_path,
        )
        story.run_story(nav, timeout=20.0, max_steps=60)
        assert st["cleared"] == 2
        assert st["combat_entered"] is False
        assert st["scr"] == "lobby"
    finally:
        set_ocr_backend(None)


def test_story_main_switches_from_final_confirms_notice_and_skips_combat(tmp_path: Path) -> None:
    from src.ocr import TextBox, clear_ocr_cache, set_ocr_backend
    from src.tasks import story

    def tagged(tag: int) -> np.ndarray:
        img = np.full((1080, 1920, 3), 240, dtype=np.uint8)
        img[0, 0] = (tag, tag, 255)
        return img

    f_hub = tagged(61)
    _paste_template(f_hub, "btn_settings", 1716, 16)
    f_final = tagged(62)
    f_main_v5 = tagged(63)
    f_main_v6 = tagged(64)
    f_notice = tagged(65)
    f_ep_combat = tagged(66)
    f_main_done = tagged(67)
    f_lobby = make_mock_screen("lobby")

    # Orange dot on right panel for Vol.6 Ch.1 at (1460, 465)
    cv2.circle(f_main_v6, (1460, 465), 8, (20, 165, 255), -1)
    # After Ch.1 combat is skipped, keep the dot on f_main_done so we prove it is NOT re-entered!
    cv2.circle(f_main_done, (1460, 465), 8, (20, 165, 255), -1)

    ocr_map = {
        61: [
            TextBox("故事", "故事", 0.99, 150, 20, 100, 40),
            TextBox("小故事", "小故事", 0.99, 1130, 550, 120, 50),
            TextBox("社团故事", "社团故事", 0.99, 1540, 550, 140, 50),
        ],
        62: [
            TextBox("故事", "故事", 0.99, 148, 0, 106, 66),
            TextBox("前往主线故事", "前往主线故事", 0.99, 126, 129, 195, 44),
        ],
        63: [
            TextBox("故事", "故事", 0.99, 147, 0, 107, 66),
            TextBox("6.逝水年华的清唱剧篇", "6.逝水年华的清唱剧篇", 0.99, 1482, 374, 402, 45),
            TextBox("新", "新", 0.99, 267, 560, 39, 40),
            TextBox("6.逝水年华的清唱剧篇", "6.逝水年华的清唱剧篇", 0.99, 267, 782, 429, 53),
        ],
        64: [
            TextBox("故事", "故事", 0.99, 147, 0, 107, 66),
            TextBox("6.逝水年华的清唱剧篇", "6.逝水年华的清唱剧篇", 0.99, 1482, 374, 402, 45),
            TextBox("第1章边境之外的风景", "第1章边境之外的风景", 0.99, 1466, 460, 318, 40),
        ],
        65: [
            TextBox("注意", "注意", 0.99, 902, 127, 114, 66),
            TextBox("本内容包含", "本内容包含", 0.99, 520, 244, 185, 44),
            TextBox("故事剧情。", "故事剧情。", 0.99, 518, 341, 169, 49),
            TextBox("取消", "取消", 0.99, 711, 793, 115, 72),
            TextBox("确认", "确认", 0.99, 1092, 793, 117, 72),
        ],
        66: [
            TextBox("选择剧情", "选择剧情", 0.99, 148, 3, 185, 60),
            TextBox("新", "新", 0.99, 950, 450, 40, 38),
            TextBox("战斗", "战斗", 0.99, 1640, 430, 80, 38),
            TextBox("入场", "入场", 0.99, 1620, 490, 96, 56),
        ],
        67: [
            TextBox("故事", "故事", 0.99, 147, 0, 107, 66),
            TextBox("6.逝水年华的清唱剧篇", "6.逝水年华的清唱剧篇", 0.99, 1482, 374, 402, 45),
            TextBox("第1章边境之外的风景", "第1章边境之外的风景", 0.99, 1466, 460, 318, 40),
        ],
    }

    st = {"scr": "final", "notice_confirmed": False, "ch1_enters": 0, "combat_entered": False}

    def on_tap(x: int, y: int) -> None:
        if st["scr"] == "final" and x < 400 and y < 220:
            st["scr"] = "v5"
        elif st["scr"] == "v6" and x >= 1400 and 430 <= y <= 550:
            st["ch1_enters"] += 1
            st["scr"] = "notice"
        elif st["scr"] == "notice" and x >= 1000 and y >= 740:
            st["notice_confirmed"] = True
            st["scr"] = "ep_combat"
        elif st["scr"] == "ep_combat":
            if x >= 1450:
                st["combat_entered"] = True
            elif x < 150 and y < 100:
                st["scr"] = "done"
        elif st["scr"] == "done":
            if x >= 1400 and 430 <= y <= 550:
                st["ch1_enters"] += 1
            elif x < 150 and y < 100:
                st["scr"] = "hub"
        elif st["scr"] == "hub" and x >= 1640 and y < 220:
            st["scr"] = "lobby"

    class MainSwipeAdb(ScriptedMockAdb):
        def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 320) -> None:
            super().swipe(x1, y1, x2, y2, duration_ms=duration_ms)
            if st["scr"] == "v5":
                st["scr"] = "v6"

    set_ocr_backend(lambda img: ocr_map.get(int(img[0, 0, 0]), []) if img[0, 0, 2] == 255 else [])
    try:
        clear_ocr_cache()
        cfg = _fast_config()
        cfg.story.include_mini = False
        cfg.story.include_group = False
        cfg.story.include_main = True
        cfg.story.max_episodes = 5
        nav = Navigator(
            adb=MainSwipeAdb(
                lambda: {
                    "hub": f_hub,
                    "final": f_final,
                    "v5": f_main_v5,
                    "v6": f_main_v6,
                    "notice": f_notice,
                    "ep_combat": f_ep_combat,
                    "done": f_main_done,
                    "lobby": f_lobby,
                }[st["scr"]].copy(),
                on_tap=on_tap,
            ),  # type: ignore[arg-type]
            config=cfg,
            stop_event=threading.Event(),
            log=lambda lvl, msg: None,
            debug_unknown_dir=tmp_path,
        )
        story.run_story(nav, timeout=20.0, max_steps=60)
        assert st["notice_confirmed"] is True
        assert st["ch1_enters"] == 1
        assert st["combat_entered"] is False
        assert st["scr"] == "lobby"
    finally:
        set_ocr_backend(None)


def test_momotalk_budget_scaling_and_return_lobby_recovery(tmp_path: Path) -> None:
    from src.ocr import TextBox, clear_ocr_cache, set_ocr_backend
    from src.tasks import momotalk, story

    # 1. Budget scaling
    t300_skip, s300_skip = momotalk._compute_momotalk_budget(300, True)
    t300_noskip, s300_noskip = momotalk._compute_momotalk_budget(300, False)
    assert t300_skip == 13800.0 and s300_skip == 9300
    assert t300_noskip == 6300.0 and s300_noskip == 4800
    assert momotalk._compute_momotalk_budget(0, True) == (14400.0, 20000)
    assert momotalk._compute_momotalk_budget(10, True) == (750.0, 600)

    def tagged(tag: int) -> np.ndarray:
        img = np.full((1080, 1920, 3), 240, dtype=np.uint8)
        img[0, 0] = (tag, tag, 255)
        return img

    f_momo = tagged(71)
    f_lobby = make_mock_screen("lobby")
    ocr_map = {
        71: [
            TextBox("桃信", "桃信", 0.99, 280, 160, 100, 40),
            TextBox("未读信息(5)", "未读信息(5)", 0.99, 360, 240, 200, 40),
        ]
    }
    set_ocr_backend(lambda img: ocr_map.get(int(img[0, 0, 0]), []) if img[0, 0, 2] == 255 else [])
    try:
        clear_ocr_cache()

        # 2. ensure_lobby() closes momotalk cleanly via (1681, 176)
        st_e = {"scr": "momo"}

        def on_tap_e(x: int, y: int) -> None:
            if st_e["scr"] == "momo" and 1640 <= x <= 1720 and 140 <= y <= 215:
                st_e["scr"] = "lobby"

        adb_e = ScriptedMockAdb(lambda: f_momo if st_e["scr"] == "momo" else f_lobby, on_tap=on_tap_e)
        nav_e = Navigator(
            adb=adb_e,  # type: ignore[arg-type]
            config=_fast_config(),
            stop_event=threading.Event(),
            log=lambda lvl, msg: None,
            debug_unknown_dir=tmp_path,
        )
        assert nav_e.ensure_lobby(timeout=5.0) is True
        assert st_e["scr"] == "lobby"
        assert any(1640 <= x <= 1720 and 140 <= y <= 215 for x, y in adb_e.taps)

        # 3. story.run_story() starting with momotalk open closes it instead of failing
        st_s = {"scr": "momo"}

        def on_tap_s(x: int, y: int) -> None:
            if st_s["scr"] == "momo" and 1640 <= x <= 1720 and 140 <= y <= 215:
                st_s["scr"] = "lobby"

        cfg_s = _fast_config()
        cfg_s.story.include_mini = False
        cfg_s.story.include_group = False
        cfg_s.story.include_main = False
        adb_s = ScriptedMockAdb(lambda: f_momo if st_s["scr"] == "momo" else f_lobby, on_tap=on_tap_s)
        nav_s = Navigator(
            adb=adb_s,  # type: ignore[arg-type]
            config=cfg_s,
            stop_event=threading.Event(),
            log=lambda lvl, msg: None,
            debug_unknown_dir=tmp_path,
        )
        story.run_story(nav_s, timeout=10.0, max_steps=20)
        assert st_s["scr"] == "lobby"
    finally:
        set_ocr_backend(None)


def test_momotalk_wakes_idle_live2d_once(tmp_path: Path) -> None:
    from src.ocr import TextBox, clear_ocr_cache, set_ocr_backend
    from src.tasks import momotalk

    def tagged(tag: int) -> np.ndarray:
        img = np.full((1080, 1920, 3), 30, dtype=np.uint8)
        img[0, 0] = (tag, tag, 255)
        return img

    f_idle = tagged(81)
    f_lobby = make_mock_screen("lobby")
    f_momo_empty = tagged(82)

    ocr_map = {
        81: [],
        82: [
            TextBox("桃信", "桃信", 0.99, 280, 160, 100, 40),
            TextBox("未读信息(0)", "未读信息(0)", 0.99, 360, 240, 200, 40),
        ],
    }
    st = {"scr": "idle"}

    def on_tap(x: int, y: int) -> None:
        if st["scr"] == "idle" and 900 <= x <= 1020 and 480 <= y <= 600:
            st["scr"] = "lobby"
        elif st["scr"] == "lobby":
            st["scr"] = "momo"
        elif st["scr"] == "momo" and 1640 <= x <= 1720 and 140 <= y <= 215:
            st["scr"] = "lobby_done"

    set_ocr_backend(lambda img: ocr_map.get(int(img[0, 0, 0]), []) if img[0, 0, 2] == 255 else [])
    try:
        clear_ocr_cache()
        adb = ScriptedMockAdb(
            lambda: {
                "idle": f_idle,
                "lobby": f_lobby,
                "momo": f_momo_empty,
                "lobby_done": f_lobby,
            }[st["scr"]].copy(),
            on_tap=on_tap,
        )
        cfg = _fast_config()
        cfg.momotalk.max_chats = 5
        nav = Navigator(
            adb=adb,  # type: ignore[arg-type]
            config=cfg,
            stop_event=threading.Event(),
            log=lambda lvl, msg: None,
            debug_unknown_dir=tmp_path,
        )
        momotalk.run_momotalk(nav, timeout=15.0, max_steps=30)
        assert st["scr"] == "lobby_done"
        assert adb.taps[0] == (960, 540)
    finally:
        set_ocr_backend(None)


def test_story_wakes_idle_live2d_once(tmp_path: Path) -> None:
    from src.ocr import TextBox, clear_ocr_cache, set_ocr_backend
    from src.tasks import story

    def tagged(tag: int) -> np.ndarray:
        img = np.full((1080, 1920, 3), 30, dtype=np.uint8)
        img[0, 0] = (tag, tag, 255)
        return img

    f_idle = tagged(85)
    f_lobby = make_mock_screen("lobby")
    f_hub = tagged(86)
    _paste_template(f_hub, "btn_settings", 1716, 16)
    f_mini_empty = tagged(87)
    ocr_map = {
        85: [],
        86: [
            TextBox("故事", "故事", 0.99, 150, 20, 100, 40),
            TextBox("小故事", "小故事", 0.99, 1130, 550, 120, 50),
            TextBox("社团故事", "社团故事", 0.99, 1540, 550, 140, 50),
        ],
        87: [TextBox("小故事", "小故事", 0.99, 154, 5, 137, 56)],
    }
    st = {"scr": "idle"}

    def on_tap(x: int, y: int) -> None:
        if st["scr"] == "idle" and 900 <= x <= 1020 and 480 <= y <= 600:
            st["scr"] = "lobby"
        elif st["scr"] == "lobby":
            st["scr"] = "hub"
        elif st["scr"] == "hub" and x >= 1640 and y < 220:
            st["scr"] = "lobby_done"
        elif st["scr"] == "hub":
            st["scr"] = "mini"
        elif st["scr"] == "mini" and x < 150 and y < 100:
            st["scr"] = "hub"

    set_ocr_backend(lambda img: ocr_map.get(int(img[0, 0, 0]), []) if img[0, 0, 2] == 255 else [])
    try:
        clear_ocr_cache()
        adb = ScriptedMockAdb(
            lambda: {
                "idle": f_idle,
                "lobby": f_lobby,
                "hub": f_hub,
                "mini": f_mini_empty,
                "lobby_done": f_lobby,
            }[st["scr"]].copy(),
            on_tap=on_tap,
        )
        cfg = _fast_config()
        cfg.story.include_mini = True
        cfg.story.include_group = False
        cfg.story.include_main = False
        nav = Navigator(
            adb=adb,  # type: ignore[arg-type]
            config=cfg,
            stop_event=threading.Event(),
            log=lambda lvl, msg: None,
            debug_unknown_dir=tmp_path,
        )
        story.run_story(nav, timeout=10.0, max_steps=20)
        assert st["scr"] == "lobby_done"
        assert adb.taps[0] == (960, 540)
    finally:
        set_ocr_backend(None)
