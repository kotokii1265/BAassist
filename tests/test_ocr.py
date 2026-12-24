"""Offline Chinese/English OCR tests on real captures, synthetic Chinese popups, and frame caching."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import AppConfig  # noqa: E402
from src.navigator import Navigator  # noqa: E402
from src.ocr import (  # noqa: E402
    TextBox,
    clear_ocr_cache,
    find_text,
    ocr_recognize,
    set_ocr_backend,
)
from src.state_machine import detect_global_popup  # noqa: E402
from src.tasks import pvp  # noqa: E402
from src.vision import TEMPLATES_DIR, detect_current_screen, detect_screen_by_ocr, load_image  # noqa: E402

FONT_PATH = Path(r"C:\Windows\Fonts\msyh.ttc")
CAPTURE_BATTLE_RESULT = BASE_DIR / "logs" / "captures" / "capture_20261213_144532.png"
CAPTURE_LOBBY = BASE_DIR / "logs" / "captures" / "capture_20261211_231545.png"


def _render_chinese_modal(
    title: str,
    body: str,
    buttons: List[Tuple[str, Tuple[int, int, int, int], Tuple[int, int, int]]],
) -> np.ndarray:
    """Render a realistic 1920x1080 Chinese dialog onto a dark dimmed backdrop."""
    pil_img = Image.new("RGB", (1920, 1080), (42, 48, 60))
    draw = ImageDraw.Draw(pil_img)
    # Dialog panel
    draw.rounded_rectangle((460, 220, 1460, 860), radius=18, fill=(240, 243, 247), outline=(180, 195, 210), width=3)
    draw.rectangle((460, 220, 1460, 310), fill=(224, 232, 242))

    font_title = ImageFont.truetype(str(FONT_PATH), 40)
    font_body = ImageFont.truetype(str(FONT_PATH), 34)
    font_btn = ImageFont.truetype(str(FONT_PATH), 34)

    draw.text((960, 265), title, fill=(35, 52, 74), font=font_title, anchor="mm")
    draw.text((960, 480), body, fill=(45, 60, 80), font=font_body, anchor="mm")

    for label, (x, y, w, h), rgb in buttons:
        draw.rounded_rectangle((x, y, x + w, y + h), radius=10, fill=rgb, outline=(90, 115, 140), width=2)
        draw.text((x + w // 2, y + h // 2), label, fill=(32, 45, 62), font=font_btn, anchor="mm")

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def test_ocr_on_real_battle_result_capture() -> None:
    assert CAPTURE_BATTLE_RESULT.exists(), f"Missing capture: {CAPTURE_BATTLE_RESULT}"
    img = load_image(CAPTURE_BATTLE_RESULT)

    boxes = ocr_recognize(img, min_score=0.50)
    assert find_text(boxes, ("完成战斗",)) is not None
    conf = find_text(boxes, ("确认",), roi=(1500, 880, 420, 200), exact=True)
    assert conf is not None
    assert 1600 <= conf.cx <= 1880
    assert 920 <= conf.cy <= 1060

    assert detect_current_screen(img) == "battle_result"

    popup = detect_global_popup(img, cur_screen="battle_result")
    assert popup is not None
    assert popup.kind == "ocr_confirm"
    assert 1600 <= popup.tap_x <= 1880
    assert 920 <= popup.tap_y <= 1060


def test_pvp_non_skip_recovers_from_real_battle_result_capture() -> None:
    battle_img = load_image(CAPTURE_BATTLE_RESULT)

    lobby_img = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    for tmpl_name, x, y in [("lobby_campaign", 1735, 892), ("lobby_nav_cafe", 85, 955)]:
        t = load_image(TEMPLATES_DIR / f"{tmpl_name}.png")
        lobby_img[y : y + t.shape[0], x : x + t.shape[1]] = t

    pvp_img = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    for tmpl_name, x, y in [("header_pvp", 125, 22), ("btn_settings", 1716, 16)]:
        t = load_image(TEMPLATES_DIR / f"{tmpl_name}.png")
        pvp_img[y : y + t.shape[0], x : x + t.shape[1]] = t

    form_img = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    for tmpl_name, x, y in [("pvp_skip_unchecked", 1655, 882), ("btn_back", 44, 16)]:
        t = load_image(TEMPLATES_DIR / f"{tmpl_name}.png")
        form_img[y : y + t.shape[0], x : x + t.shape[1]] = t

    opp_img = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    t_opp = load_image(TEMPLATES_DIR / "modal_pvp_opp.png")
    opp_img[115 : 115 + t_opp.shape[0], 845 : 845 + t_opp.shape[1]] = t_opp

    state = {"scr": "pvp", "taps": []}

    class _MockAdb:
        def screencap(self):
            return {
                "pvp": pvp_img,
                "pvp_opp": opp_img,
                "pvp_formation": form_img,
                "battle_result": battle_img,
                "lobby": lobby_img,
            }[state["scr"]].copy()

        def tap(self, x: int, y: int, jitter: int = 2):
            state["taps"].append((state["scr"], x, y))
            if state["scr"] == "pvp":
                if y < 100:
                    state["scr"] = "lobby"
                else:
                    state["scr"] = "pvp_opp"
            elif state["scr"] == "pvp_opp":
                state["scr"] = "pvp_formation"
            elif state["scr"] == "pvp_formation":
                state["scr"] = "battle_result"
            elif state["scr"] == "battle_result" and 1650 <= x <= 1860 and 930 <= y <= 1050:
                state["scr"] = "pvp"

    cfg = AppConfig()
    cfg.adb.action_delay = 0.0
    cfg.pvp.battles = 1
    cfg.pvp.skip_battle = False
    cfg.pvp.claim_rewards = False

    nav = Navigator(
        adb=_MockAdb(),  # type: ignore[arg-type]
        config=cfg,
        stop_event=threading.Event(),
        log=lambda lvl, msg: None,
    )
    pvp.run_pvp(nav, cooldown_wait=0.0)
    assert state["scr"] == "lobby"
    assert any(scr == "battle_result" and 1650 <= x <= 1860 and 930 <= y <= 1050 for scr, x, y in state["taps"])


def test_ocr_on_real_lobby_capture() -> None:
    assert CAPTURE_LOBBY.exists(), f"Missing capture: {CAPTURE_LOBBY}"
    img = load_image(CAPTURE_LOBBY)
    assert detect_screen_by_ocr(img) == "lobby"
    boxes = ocr_recognize(img, min_score=0.55)
    assert find_text(boxes, ("业务区",)) is not None
    assert find_text(boxes, ("咖啡厅",)) is not None
    assert find_text(boxes, ("日程",)) is not None


def test_synthetic_chinese_popups_and_pyroxene_guard() -> None:
    # 1. Unseen announcement modal -> click 今日不再显示
    ann_img = _render_chinese_modal(
        "活动公告",
        "全新活动剧情现已开启，欢迎查看详情",
        [("今日不再显示", (820, 720, 280, 78), (118, 212, 245))],
    )
    act_ann = detect_global_popup(ann_img)
    assert act_ann is not None
    assert act_ann.kind == "ocr_close"
    assert 820 <= act_ann.tap_x <= 1100 and 720 <= act_ann.tap_y <= 798

    # 2. Unseen network error -> click 重新连接
    net_img = _render_chinese_modal(
        "连接提示",
        "网络连接中断，请检查网络状态后重试",
        [("重新连接", (830, 720, 260, 78), (118, 212, 245))],
    )
    act_net = detect_global_popup(net_img)
    assert act_net is not None
    assert act_net.kind == "ocr_confirm"
    assert 830 <= act_net.tap_x <= 1090 and 720 <= act_net.tap_y <= 798

    # 3. High-risk Pyroxene/AP purchase dialog -> MUST click 取消, NEVER 确认!
    risk_img = _render_chinese_modal(
        "恢复体力",
        "是否消耗30青辉石恢复120点体力？",
        [
            ("取消", (630, 720, 240, 78), (210, 218, 228)),
            ("确认", (1050, 720, 240, 78), (118, 212, 245)),
        ],
    )
    act_risk = detect_global_popup(risk_img)
    assert act_risk is not None
    assert act_risk.kind == "ocr_cancel_risk"
    assert 630 <= act_risk.tap_x <= 870 and 720 <= act_risk.tap_y <= 798


def test_ocr_frame_cache_avoids_duplicate_inference() -> None:
    calls = {"n": 0}

    def fake_backend(img: np.ndarray) -> List[TextBox]:
        calls["n"] += 1
        return [TextBox(text="确认", raw_text="确认", score=0.99, x=1700, y=950, w=100, h=60)]

    set_ocr_backend(fake_backend)
    try:
        clear_ocr_cache()
        frame = np.full((1080, 1920, 3), 77, dtype=np.uint8)
        b1 = ocr_recognize(frame)
        b2 = ocr_recognize(frame)
        b3 = ocr_recognize(frame, roi=(1600, 900, 300, 180))
        assert len(b1) == 1 and len(b2) == 1 and len(b3) == 1
        assert calls["n"] == 1
    finally:
        set_ocr_backend(None)


def test_loading_screen_snapshot_detected_as_loading() -> None:
    loading_cap = BASE_DIR / "debug_unknown" / "20261213_145923_993_pvp.png"
    if loading_cap.exists():
        img = load_image(loading_cap)
        assert detect_current_screen(img) == "loading"


def test_parse_pvp_tickets_and_cooldown_from_video() -> None:
    video_path = BASE_DIR / "2026-12-09 03-25-06.mp4"
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened()
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(38.5 * fps)))
    ok1, f38 = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(194.2 * fps)))
    ok2, f194 = cap.read()
    cap.release()
    assert ok1 and ok2

    assert pvp.parse_pvp_tickets_and_cooldown(f38) == ((4, 5), 0)
    assert pvp.parse_pvp_tickets_and_cooldown(f194) == ((0, 5), 26)


def test_real_pyroxene_notice_over_pvp_opp_and_sweep_done_confirm() -> None:
    notice_cap = BASE_DIR / "logs" / "captures" / "capture_20261213_152734.png"
    if notice_cap.exists():
        img = load_image(notice_cap)
        assert detect_current_screen(img) == "notice"
        act = detect_global_popup(img)
        assert act is not None
        assert act.kind == "ocr_cancel_risk"
        assert 550 <= act.tap_x <= 900 and 700 <= act.tap_y <= 820

    sweep_cap = BASE_DIR / "debug_unknown" / "20261213_212205_994_bounty.png"
    if sweep_cap.exists():
        img2 = load_image(sweep_cap)
        assert detect_current_screen(img2) == "sweep_done"
        act2 = detect_global_popup(img2)
        assert act2 is not None
        assert act2.kind == "sweep_done"
        assert 880 <= act2.tap_x <= 1040 and 830 <= act2.tap_y <= 915


def test_schale_news_over_lobby_closed_by_x_and_no_recruit_false_positive() -> None:
    # 1. Schale News modal over Lobby must NOT be misclassified as 'lobby'
    img = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    for tmpl_name, x, y in [
        ("lobby_campaign", 1735, 892),
        ("lobby_nav_cafe", 85, 955),
        ("modal_schale_news", 160, 115),
        ("modal_news_close_x", 1678, 120),
    ]:
        t = load_image(TEMPLATES_DIR / f"{tmpl_name}.png")
        img[y : y + t.shape[0], x : x + t.shape[1]] = t

    assert detect_current_screen(img) == "notice"
    act = detect_global_popup(img)
    assert act is not None
    assert act.kind == "close_x"
    assert 1670 <= act.tap_x <= 1750 and 115 <= act.tap_y <= 190

    # 2. Schedule info text '已招募成员' must NOT falsely trigger '招募' high-risk guard
    sched_info_img = _render_chinese_modal(
        "日程信息",
        "可以提升已招募成员的好感度。",
        [("开始日程", (820, 780, 280, 78), (118, 212, 245))],
    )
    act_sched = detect_global_popup(sched_info_img, cur_screen="schedule_info", passthrough={"schedule_info"})
    assert act_sched is None

    # 3. PvP defeat summary & battle tip OCR classification
    defeat_boxes = [
        TextBox("失败", "失败", 0.99, 900, 470, 120, 60),
        TextBox("战斗时间00:33", "战斗时间 00:33", 0.99, 880, 650, 200, 36),
        TextBox("确认", "确认", 0.99, 890, 955, 140, 58),
    ]
    tip_boxes = [
        TextBox("提示!", "提示!", 0.99, 490, 165, 80, 36),
        TextBox("战斗中我方有成员撤退后,技能蓄能值的充能速度会变慢。", "战斗中...", 0.99, 600, 740, 700, 36),
        TextBox("确认", "确认", 0.99, 890, 955, 140, 58),
    ]
    set_ocr_backend(lambda _: defeat_boxes)
    try:
        clear_ocr_cache()
        assert detect_screen_by_ocr(np.zeros((1080, 1920, 3), dtype=np.uint8)) == "battle_result"
    finally:
        set_ocr_backend(None)

    set_ocr_backend(lambda _: tip_boxes)
    try:
        clear_ocr_cache()
        assert detect_screen_by_ocr(np.zeros((1080, 1920, 3), dtype=np.uint8)) == "battle_tip"
    finally:
        set_ocr_backend(None)


def test_quick_craft_ocr_fallback_and_zero_sweep_count_guard() -> None:
    from src.tasks._sweep_common import _read_sweep_count
    from src.tasks.schedule import _has_zero_schedule_tickets

    # Crafting screen with modal_close_x + OCR '快速制造' -> quick_craft_modal
    craft_img = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    for tmpl_name, x, y in [("header_crafting", 125, 22), ("modal_close_x", 1786, 120)]:
        t = load_image(TEMPLATES_DIR / f"{tmpl_name}.png")
        craft_img[y : y + t.shape[0], x : x + t.shape[1]] = t

    set_ocr_backend(lambda _: [TextBox("快速制造", "快速制造", 0.99, 890, 125, 140, 46)])
    try:
        clear_ocr_cache()
        assert detect_current_screen(craft_img) == "quick_craft_modal"
    finally:
        set_ocr_backend(None)

    # Schedule center zero-ticket detection
    set_ocr_backend(lambda _: [TextBox("持有券0/7", "持有券 0/7", 0.99, 900, 210, 140, 32)])
    try:
        clear_ocr_cache()
        assert _has_zero_schedule_tickets(np.zeros((1080, 1920, 3), dtype=np.uint8)) is True
    finally:
        set_ocr_backend(None)

    # Sweep count 0 detection inside stage_info modal
    set_ocr_backend(lambda _: [TextBox("0", "0", 0.99, 1390, 430, 28, 36)])
    try:
        clear_ocr_cache()
        assert _read_sweep_count(np.zeros((1080, 1920, 3), dtype=np.uint8)) == 0
    finally:
        set_ocr_backend(None)

    # Gem-icon ticket purchase dialog (no literal '青辉石' text, only 单价/总价/要购买)
    ticket_buy_img = _render_chinese_modal(
        "购买悬赏通缉挑战券",
        "要购买1张悬赏通缉挑战券吗? 单价 30 总价 30",
        [
            ("取消", (630, 720, 240, 78), (210, 218, 228)),
            ("确认", (1050, 720, 240, 78), (245, 220, 70)),
        ],
    )
    assert detect_current_screen(ticket_buy_img) == "notice"
    act_buy = detect_global_popup(ticket_buy_img)
    assert act_buy is not None
    assert act_buy.kind == "ocr_cancel_risk"
    assert 630 <= act_buy.tap_x <= 870 and 720 <= act_buy.tap_y <= 798


def test_story_info_obtainable_reward_not_misclassified_as_reward_banner() -> None:
    # Regression: '可获得奖励' inside '剧情信息' (y=423) must NOT be misread as '获得奖励!' banner
    story_info_boxes = [
        TextBox("剧情信息", "剧情信息", 0.99, 890, 215, 140, 44),
        TextBox("可获得奖励", "可获得奖励", 0.99, 880, 405, 160, 38),
        TextBox("进入剧情", "进入剧情", 0.99, 880, 745, 160, 56),
    ]
    set_ocr_backend(lambda _: story_info_boxes)
    try:
        clear_ocr_cache()
        assert detect_screen_by_ocr(np.zeros((1080, 1920, 3), dtype=np.uint8)) == "story_info"
    finally:
        set_ocr_backend(None)

    # Real top-center '获得奖励!' banner at y=240 MUST still classify as 'reward'
    reward_boxes = [
        TextBox("获得奖励!", "获得奖励!", 0.99, 870, 215, 180, 50),
    ]
    set_ocr_backend(lambda _: reward_boxes)
    try:
        clear_ocr_cache()
        assert detect_screen_by_ocr(np.zeros((1080, 1920, 3), dtype=np.uint8)) == "reward"
    finally:
        set_ocr_backend(None)


def test_momotalk_golden_flash_not_misclassified_as_lobby() -> None:
    from src.vision import is_lobby

    # Dimmed bottom bar under MomoTalk + reward flash must NOT pass is_lobby()
    dim_lobby = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    for tmpl_name, x, y in [("lobby_campaign", 1735, 892), ("lobby_nav_cafe", 85, 955)]:
        t = load_image(TEMPLATES_DIR / f"{tmpl_name}.png")
        dim_lobby[y : y + t.shape[0], x : x + t.shape[1]] = (t.astype(np.float32) * 0.25).astype(np.uint8)
    assert is_lobby(dim_lobby) is False

    # Golden flash frame hiding pink header but still showing '未读信息(312)' / '好感故事奖励' -> 'momotalk'
    flash_boxes = [
        TextBox("未读信息(312)", "未读信息(312)", 0.99, 344, 244, 212, 44),
        TextBox("好感故事奖励", "好感故事奖励", 0.99, 1278, 606, 195, 40),
        TextBox("咖啡厅", "咖啡厅", 0.99, 93, 1006, 95, 42),
        TextBox("日程", "日程", 0.99, 285, 1008, 67, 40),
        TextBox("业务区", "业务区", 0.99, 1737, 870, 129, 52),
    ]
    set_ocr_backend(lambda _: flash_boxes)
    try:
        clear_ocr_cache()
        assert detect_screen_by_ocr(dim_lobby) == "momotalk"
    finally:
        set_ocr_backend(None)


def test_story_notice_detected_and_normal_notice_unaffected() -> None:
    notice_boxes = [
        TextBox("注意", "注意", 0.99, 902, 127, 114, 66),
        TextBox("本内容包含", "本内容包含", 0.99, 520, 244, 185, 44),
        TextBox("故事剧情。", "故事剧情。", 0.99, 518, 341, 169, 49),
        TextBox("先进行主线故事。", "先进行主线故事。", 0.99, 520, 491, 260, 44),
        TextBox("取消", "取消", 0.99, 711, 793, 115, 72),
        TextBox("确认", "确认", 0.99, 1092, 793, 117, 72),
    ]
    normal_notice_boxes = [
        TextBox("通知", "通知", 0.99, 900, 180, 120, 50),
        TextBox("是否领取全部奖励?", "是否领取全部奖励?", 0.99, 800, 440, 320, 46),
        TextBox("确认", "确认", 0.99, 900, 740, 120, 56),
    ]
    set_ocr_backend(lambda _: notice_boxes)
    try:
        clear_ocr_cache()
        assert detect_screen_by_ocr(np.zeros((1080, 1920, 3), dtype=np.uint8)) == "story_notice"
    finally:
        set_ocr_backend(None)

    set_ocr_backend(lambda _: normal_notice_boxes)
    try:
        clear_ocr_cache()
        assert detect_screen_by_ocr(np.zeros((1080, 1920, 3), dtype=np.uint8)) == "notice"
    finally:
        set_ocr_backend(None)
