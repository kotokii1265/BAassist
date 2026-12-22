"""Standalone offline Mock verification script for BAassist FSM, popup interception, and snapshots."""

from __future__ import annotations

import argparse
import compileall
import sys
import tempfile
import threading
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import AppConfig  # noqa: E402
from src.navigator import Navigator  # noqa: E402
from src.ocr import find_text, ocr_recognize  # noqa: E402
from src.runner import DailyRunner  # noqa: E402
from src.state_machine import (  # noqa: E402
    FSMContext,
    StepOutcome,
    TaskSkippedError,
    TaskStateMachine,
    TaskTimeoutError,
    detect_global_popup,
    step_skip,
    step_unexpected,
)
from src.tasks import free_pack, mail, pvp, tasks_claim  # noqa: E402
from src.vision import TEMPLATES_DIR, detect_current_screen, load_image  # noqa: E402

YELLOW_BGR = (40, 220, 250)
BLUE_BGR = (235, 180, 60)
GRAY_BGR = (160, 160, 160)


def _blank() -> np.ndarray:
    return np.full((1080, 1920, 3), 38, dtype=np.uint8)


def _paste(img: np.ndarray, name: str, x: int, y: int) -> np.ndarray:
    tmpl = load_image(TEMPLATES_DIR / f"{name}.png", cv2.IMREAD_COLOR)
    h, w = tmpl.shape[:2]
    img[y : y + h, x : x + w] = tmpl
    return img


def _rect(img: np.ndarray, roi: Tuple[int, int, int, int], bgr: Tuple[int, int, int]) -> np.ndarray:
    x, y, w, h = roi
    img[y : y + h, x : x + w] = bgr
    return img


def build_mock(kind: str, **opts) -> np.ndarray:
    img = _blank()
    if kind == "lobby":
        _paste(img, "lobby_campaign", 1735, 892)
        _paste(img, "lobby_nav_cafe", 85, 955)
    elif kind == "mail":
        _paste(img, "header_mail", 125, 22)
        _paste(img, "btn_settings", 1716, 16)
        _rect(img, (1540, 945, 320, 85), YELLOW_BGR if opts.get("claimable", True) else GRAY_BGR)
    elif kind == "tasks":
        _paste(img, "header_tasks", 125, 22)
        _paste(img, "btn_settings", 1716, 16)
        _rect(img, (1570, 945, 310, 85), YELLOW_BGR if opts.get("right", True) else GRAY_BGR)
        _rect(img, (1375, 945, 155, 85), YELLOW_BGR if opts.get("prog", True) else GRAY_BGR)
    elif kind == "free_pack_modal":
        _paste(img, "modal_pyroxene", 810, 130)
        _paste(img, "modal_close_x", 1500, 160)
        if opts.get("has_free", True):
            _paste(img, "free_pack_tag", 480, 355)
            _rect(img, (440, 700, 270, 90), BLUE_BGR)
    elif kind == "pvp":
        _paste(img, "header_pvp", 125, 22)
        _paste(img, "btn_settings", 1716, 16)
        _rect(img, (430, 540, 195, 95), YELLOW_BGR if opts.get("time_reward", True) else GRAY_BGR)
        _rect(img, (430, 655, 195, 95), YELLOW_BGR if opts.get("daily_reward", True) else GRAY_BGR)
    elif kind == "pvp_opp":
        _paste(img, "modal_pvp_opp", 845, 115)
        _paste(img, "modal_close_x", 1668, 188)
    elif kind == "pvp_formation":
        _paste(img, "pvp_skip_checked" if opts.get("skip_checked") else "pvp_skip_unchecked", 1655, 882)
        _paste(img, "btn_back", 44, 16)
    elif kind == "pvp_result":
        _paste(img, "pvp_result_confirm", 820, 770)
    elif kind == "popup_reward":
        _paste(img, "banner_reward", 730, 195)
    elif kind == "popup_skip":
        _paste(img, "btn_skip", 895, 742)
    elif kind == "popup_confirm":
        _paste(img, "btn_confirm", 885, 680)
    elif kind == "popup_close_x":
        _paste(img, "modal_close_x", 1580, 180)
    return img


class OfflineMockAdb:
    def __init__(
        self,
        screen_fn: Callable[[], np.ndarray],
        on_tap: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        self._screen_fn = screen_fn
        self._on_tap = on_tap
        self.taps: List[Tuple[int, int]] = []

    def connect(self, auto_discover: bool = True):
        return True, "OfflineMockADB"

    def screencap(self) -> np.ndarray:
        return self._screen_fn().copy()

    def tap(self, x: int, y: int, jitter: int = 2) -> None:
        self.taps.append((x, y))
        if self._on_tap is not None:
            self._on_tap(x, y)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 320) -> None:
        pass

    def start_app(self, package_name: str) -> None:
        pass

    def is_app_running(self, package_name: str) -> bool:
        return True


def _fast_cfg() -> AppConfig:
    cfg = AppConfig()
    cfg.adb.action_delay = 0.0
    cfg.adb.wait_timeout = 1.0
    return cfg


def scenario_compile_check() -> None:
    targets = [BASE_DIR / "main.py", BASE_DIR / "src", BASE_DIR / "tools"]
    for t in targets:
        ok = compileall.compile_dir(str(t), quiet=1) if t.is_dir() else compileall.compile_file(str(t), quiet=1)
        assert ok, f"语法编译失败: {t}"


def scenario_popup_interruption_and_flow(snap_dir: Path) -> None:
    # Simulate Tasks + FreePack + PvP interrupted by unexpected reward/skip/confirm/close_x overlays
    logs: List[str] = []

    # 1) Tasks claim with popup interruptions
    tstate = {"scr": "lobby", "right": True, "prog": True, "popups": []}

    def t_scr() -> np.ndarray:
        if tstate["popups"]:
            return build_mock(tstate["popups"][0])
        return build_mock(tstate["scr"], right=tstate["right"], prog=tstate["prog"])

    def t_tap(x: int, y: int) -> None:
        if tstate["popups"]:
            tstate["popups"].pop(0)
            return
        if tstate["scr"] == "lobby":
            tstate["scr"] = "tasks"
            tstate["popups"].append("popup_close_x")
        elif tstate["scr"] == "tasks" and x > 1550 and y > 900:
            tstate["right"] = False
            tstate["popups"].extend(["popup_skip", "popup_reward"])
        elif tstate["scr"] == "tasks" and 1350 <= x <= 1550 and y > 900:
            tstate["prog"] = False
            tstate["popups"].append("popup_reward")
        elif tstate["scr"] == "tasks" and y < 100:
            tstate["scr"] = "lobby"

    nav_t = Navigator(
        adb=OfflineMockAdb(t_scr, t_tap),  # type: ignore[arg-type]
        config=_fast_cfg(),
        stop_event=threading.Event(),
        log=lambda lvl, msg: logs.append(f"[{lvl}] {msg}"),
        debug_unknown_dir=snap_dir,
    )
    tasks_claim.run_tasks_claim(nav_t)
    assert tstate["scr"] == "lobby" and not tstate["right"] and not tstate["prog"]

    # 2) Free pack with confirm popup interruption
    fstate = {"scr": "lobby", "has_free": True, "popup": None}

    def f_scr() -> np.ndarray:
        if fstate["popup"]:
            return build_mock(fstate["popup"])
        return build_mock(fstate["scr"], has_free=fstate["has_free"])

    def f_tap(x: int, y: int) -> None:
        if fstate["popup"]:
            fstate["popup"] = None
            return
        if fstate["scr"] == "lobby":
            fstate["scr"] = "free_pack_modal"
            fstate["popup"] = "popup_confirm"
        elif fstate["scr"] == "free_pack_modal":
            if 440 <= x <= 710 and 700 <= y <= 790:
                fstate["has_free"] = False
                fstate["popup"] = "popup_reward"
            elif x > 1450 and y < 220:
                fstate["scr"] = "lobby"

    nav_f = Navigator(
        adb=OfflineMockAdb(f_scr, f_tap),  # type: ignore[arg-type]
        config=_fast_cfg(),
        stop_event=threading.Event(),
        log=lambda lvl, msg: logs.append(f"[{lvl}] {msg}"),
        debug_unknown_dir=snap_dir,
    )
    free_pack.run_free_pack(nav_f)
    assert fstate["scr"] == "lobby" and not fstate["has_free"]

    # 3) PvP (1 battle + rewards) starting from lobby -> campaign -> pvp -> opp -> formation -> result -> lobby
    pstate = {
        "scr": "pvp",
        "skip_checked": False,
        "time_reward": True,
        "daily_reward": True,
        "popup": None,
    }

    def p_scr() -> np.ndarray:
        if pstate["popup"]:
            return build_mock(pstate["popup"])
        return build_mock(
            pstate["scr"],
            skip_checked=pstate["skip_checked"],
            time_reward=pstate["time_reward"],
            daily_reward=pstate["daily_reward"],
        )

    def p_tap(x: int, y: int) -> None:
        if pstate["popup"]:
            pstate["popup"] = None
            return
        if pstate["scr"] == "pvp":
            if x > 1100 and 280 <= y <= 850:
                pstate["scr"] = "pvp_opp"
            elif 430 <= x <= 625 and 540 <= y <= 635:
                pstate["time_reward"] = False
                pstate["popup"] = "popup_reward"
            elif 430 <= x <= 625 and 655 <= y <= 750:
                pstate["daily_reward"] = False
                pstate["popup"] = "popup_reward"
            elif y < 100:
                pstate["scr"] = "lobby"
        elif pstate["scr"] == "pvp_opp":
            pstate["scr"] = "pvp_formation"
        elif pstate["scr"] == "pvp_formation":
            if x > 1620 and 860 <= y <= 960:
                pstate["skip_checked"] = True
            elif x > 1650 and y > 960:
                pstate["scr"] = "pvp_result"
        elif pstate["scr"] == "pvp_result":
            pstate["scr"] = "pvp"

    cfg_p = _fast_cfg()
    cfg_p.pvp.battles = 1
    cfg_p.pvp.skip_battle = True
    nav_p = Navigator(
        adb=OfflineMockAdb(p_scr, p_tap),  # type: ignore[arg-type]
        config=cfg_p,
        stop_event=threading.Event(),
        log=lambda lvl, msg: logs.append(f"[{lvl}] {msg}"),
        debug_unknown_dir=snap_dir,
    )
    pvp.run_pvp(nav_p, cooldown_wait=0.0)
    assert pstate["scr"] == "lobby" and not pstate["time_reward"] and not pstate["daily_reward"]


def scenario_unknown_snapshot_and_timeout(snap_dir: Path) -> None:
    logs: List[str] = []
    nav = Navigator(
        adb=OfflineMockAdb(lambda: build_mock("unknown")),  # type: ignore[arg-type]
        config=_fast_cfg(),
        stop_event=threading.Event(),
        log=lambda lvl, msg: logs.append(f"[{lvl}] {msg}"),
        debug_unknown_dir=snap_dir,
    )

    # Timeout with continuous unknown screens -> must save snapshot and raise TaskTimeoutError
    timed_out = False
    try:
        TaskStateMachine(
            task_id="offline_timeout",
            nav=nav,
            step_fn=lambda ctx, scr, cur: step_unexpected("离线模拟卡死"),
            timeout=0.12,
            max_steps=50,
            unknown_snapshot_threshold=3,
            max_unknown_before_fail=None,
            unknown_retry_delay=0.02,
        ).run()
    except TaskTimeoutError:
        timed_out = True

    assert timed_out, "超时未抛出 TaskTimeoutError"
    timeout_snaps = list(snap_dir.glob("*_offline_timeout.png"))
    assert len(timeout_snaps) == 1, f"应生成 1 张超时快照，实际={timeout_snaps}"
    assert any("未知画面快照" in line for line in logs), "日志中应输出未知画面快照信息"

    # Abnormal skip -> must save snapshot and raise TaskSkippedError
    skipped = False
    try:
        TaskStateMachine(
            task_id="offline_skip",
            nav=nav,
            step_fn=lambda ctx, scr, cur: step_skip("离线模拟异常跳过"),
            timeout=5.0,
        ).run()
    except TaskSkippedError:
        skipped = True
    assert skipped, "异常跳过未抛出 TaskSkippedError"
    assert len(list(snap_dir.glob("*_offline_skip.png"))) == 1


def scenario_runner_isolation(snap_dir: Path) -> None:
    state = {"phase": "stuck", "mail_claimable": True}

    def scr() -> np.ndarray:
        if state["phase"] == "stuck":
            return build_mock("unknown")
        if state["phase"] == "lobby":
            return build_mock("lobby")
        return build_mock("mail", claimable=state["mail_claimable"])

    def tap(x: int, y: int) -> None:
        if state["phase"] == "stuck" and (x, y) == (960, 930):
            state["phase"] = "lobby"
        elif state["phase"] == "lobby" and x > 1600 and y < 120:
            state["phase"] = "mail"
        elif state["phase"] == "mail" and x > 1500 and y > 900:
            state["mail_claimable"] = False
        elif state["phase"] == "mail" and y < 100:
            state["phase"] = "lobby"

    cfg = _fast_cfg()
    cfg.enabled_tasks = {k: False for k in cfg.enabled_tasks}
    cfg.enabled_tasks["club"] = True
    cfg.enabled_tasks["mail"] = True

    statuses: List[Tuple[str, str]] = []
    ok = DailyRunner(
        config=cfg,
        on_task_status=lambda tid, st: statuses.append((tid, st)),
        adb=OfflineMockAdb(scr, tap),  # type: ignore[arg-type]
        debug_unknown_dir=snap_dir,
    ).run()

    assert ok is False
    assert ("club", "失败") in statuses
    assert ("club", "已完成") not in statuses
    assert ("mail", "已完成") in statuses
    assert len(list(snap_dir.glob("*_club.png"))) >= 1


def scenario_ocr_capture_and_chinese_modals() -> None:
    battle_cap = BASE_DIR / "logs" / "captures" / "capture_20261213_144532.png"
    if battle_cap.exists():
        img = load_image(battle_cap)
        assert detect_current_screen(img) == "battle_result"
        popup = detect_global_popup(img, cur_screen="battle_result")
        assert popup is not None and popup.kind == "ocr_confirm"
        assert 1600 <= popup.tap_x <= 1880 and 920 <= popup.tap_y <= 1060

    from PIL import Image, ImageDraw, ImageFont

    font_path = Path(r"C:\Windows\Fonts\msyh.ttc")
    if font_path.exists():
        pil_img = Image.new("RGB", (1920, 1080), (42, 48, 60))
        draw = ImageDraw.Draw(pil_img)
        draw.rounded_rectangle((460, 220, 1460, 860), radius=18, fill=(240, 243, 247))
        f_title = ImageFont.truetype(str(font_path), 40)
        f_body = ImageFont.truetype(str(font_path), 34)
        draw.text((960, 265), "恢复体力", fill=(35, 52, 74), font=f_title, anchor="mm")
        draw.text((960, 480), "是否消耗30青辉石恢复120点体力？", fill=(45, 60, 80), font=f_body, anchor="mm")
        draw.rounded_rectangle((630, 720, 870, 798), radius=10, fill=(210, 218, 228))
        draw.text((750, 759), "取消", fill=(32, 45, 62), font=f_body, anchor="mm")
        draw.rounded_rectangle((1050, 720, 1290, 798), radius=10, fill=(118, 212, 245))
        draw.text((1170, 759), "确认", fill=(32, 45, 62), font=f_body, anchor="mm")
        risk_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        act = detect_global_popup(risk_bgr)
        assert act is not None and act.kind == "ocr_cancel_risk"
        assert 630 <= act.tap_x <= 870


def main() -> int:
    parser = argparse.ArgumentParser(description="BAassist 离线状态机与弹窗/超时 Mock 验证脚本")
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=None,
        help="可选：指定保存测试快照的目录（默认使用自动清理的临时目录）",
    )
    args = parser.parse_args()

    print("1/5 正在进行全项目 Python 语法检查...")
    scenario_compile_check()
    print("    [PASS] 语法检查通过")

    def _run_with_dir(snap_dir: Path) -> None:
        print("2/5 正在验证弹窗打断下的状态流转（工作任务/免费礼包/战术对抗赛）...")
        scenario_popup_interruption_and_flow(snap_dir)
        print("    [PASS] 全局弹窗拦截与状态流转正常")

        print("3/5 正在验证连续 3 次未知画面快照、超时保护与异常跳过...")
        scenario_unknown_snapshot_and_timeout(snap_dir)
        print("    [PASS] debug_unknown 快照与超时/跳过保护正常")

        print("4/5 正在验证 DailyRunner 任务失败隔离与防误判机制...")
        scenario_runner_isolation(snap_dir)
        print("    [PASS] 失败任务未误判为已完成，后续任务正常完成")

        print("5/5 正在验证中文 OCR 实机结算截图与防误花青辉石拦截...")
        scenario_ocr_capture_and_chinese_modals()
        print("    [PASS] OCR 文字识别与高危消费安全拦截正常")

    if args.snapshot_dir is not None:
        args.snapshot_dir.mkdir(parents=True, exist_ok=True)
        _run_with_dir(args.snapshot_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="baassist_fsm_test_") as tmp:
            _run_with_dir(Path(tmp))

    print("\n全部离线 Mock 状态机测试通过！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
