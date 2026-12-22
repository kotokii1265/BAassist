"""Extract lossless 1080p UI templates from the gameplay recording."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
VIDEO_PATH = BASE_DIR / "2026-12-09 03-25-06.mp4"
OUT_DIR = BASE_DIR / "assets" / "templates"


def save_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"Failed to encode PNG for {path}")
    buf.tofile(str(path))


# Format: template_name -> (timestamp_seconds, (x, y, w, h))
TEMPLATE_SPECS: Dict[str, Tuple[float, Tuple[int, int, int, int]]] = {
    # Lobby, Social & Top-bar Navigation (all FPS-free & event-badge-free)
    "lobby_campaign": (26.5, (1735, 892, 130, 44)),
    "lobby_nav_cafe": (26.5, (85, 955, 105, 95)),
    "lobby_mail": (26.5, (1675, 42, 70, 52)),
    "social_club_card": (29.0, (295, 470, 200, 75)),
    "header_club": (31.5, (125, 22, 125, 56)),
    "header_campaign": (37.0, (125, 22, 160, 56)),
    "btn_back": (37.0, (44, 16, 86, 86)),
    "btn_settings": (37.0, (1716, 16, 60, 60)),
    "modal_close_x": (202.0, (1668, 188, 46, 46)),

    # Campaign Hub Buttons
    "btn_campaign_mission": (37.0, (1085, 230, 185, 78)),
    "btn_campaign_bounty": (37.0, (1000, 568, 190, 58)),
    "btn_campaign_commission": (37.0, (975, 710, 195, 55)),
    "btn_campaign_scrimmage": (37.0, (955, 845, 200, 58)),
    "btn_campaign_pvp": (37.0, (1210, 845, 215, 58)),

    # PvP
    "header_pvp": (38.5, (125, 22, 220, 56)),
    "modal_pvp_opp": (40.5, (845, 115, 230, 62)),
    "pvp_skip_unchecked": (189.5, (1655, 882, 235, 62)),
    "pvp_skip_checked": (191.0, (1655, 882, 235, 62)),
    "pvp_result_confirm": (193.0, (820, 770, 280, 90)),

    # Bounty / Scrimmage / Commission
    "header_bounty": (200.0, (125, 22, 195, 56)),
    "header_stage_list": (208.0, (1320, 148, 145, 44)),
    "modal_stage_info": (202.0, (845, 175, 230, 62)),
    "header_scrimmage": (212.0, (125, 22, 220, 56)),
    "header_commission": (223.0, (125, 22, 195, 56)),

    # Hard Quick Sweep
    "header_mission": (234.0, (125, 22, 195, 56)),
    "btn_quick_sweep_entry": (234.0, (695, 850, 220, 70)),
    "modal_quick_sweep": (236.5, (815, 115, 290, 62)),

    # Crafting
    "header_crafting": (249.0, (125, 22, 195, 56)),
    "modal_quick_craft": (252.0, (845, 115, 230, 62)),

    # Schedule
    "header_schedule": (258.9, (125, 22, 110, 56)),
    "header_schedule_map": (262.0, (125, 22, 195, 56)),
    "modal_all_schedules": (285.0, (860, 145, 200, 42)),
    "modal_schedule_info": (277.0, (860, 146, 200, 46)),
    "modal_schedule_report": (289.0, (860, 165, 200, 62)),

    # Cafe
    "header_cafe": (315.2, (125, 22, 315, 56)),
    "modal_cafe_intro": (313.9, (885, 245, 150, 62)),
    "cafe_goto_2": (315.2, (205, 134, 80, 44)),
    "cafe_goto_1": (331.2, (205, 134, 80, 44)),
    "cafe_invite_ready": (315.2, (1275, 880, 118, 42)),
    "modal_cafe_earnings": (320.0, (760, 190, 400, 65)),
    "modal_cafe_invite": (323.0, (600, 125, 200, 60)),

    # Free Pack / Mail / Tasks
    "modal_pyroxene": (342.0, (810, 130, 300, 65)),
    "free_pack_tag": (343.2, (480, 355, 195, 48)),
    "header_mail": (351.0, (125, 22, 130, 56)),
    "header_tasks": (371.0, (125, 22, 195, 56)),

    # Common Modals & Banners
    "modal_notice": (203.0, (880, 215, 160, 62)),
    "modal_sweep_done": (240.5, (810, 138, 300, 44)),
    "banner_reward": (139.5, (730, 195, 460, 95)),
    "banner_bond_up": (272.0, (715, 885, 490, 90)),
    "btn_confirm": (193.0, (885, 775, 150, 65)),
    "btn_skip": (205.0, (895, 742, 130, 58)),
}


def extract_all(video_path: Path = VIDEO_PATH, out_dir: Path = OUT_DIR) -> int:
    if not video_path.exists():
        raise FileNotFoundError(f"Recording not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    frame_cache: Dict[float, np.ndarray] = {}

    def get_frame(ts: float) -> np.ndarray:
        if ts not in frame_cache:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(ts * fps)))
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"Failed to read frame at {ts}s")
            frame_cache[ts] = frame
        return frame_cache[ts]

    count = 0
    for name, (ts, (x, y, w, h)) in TEMPLATE_SPECS.items():
        frame = get_frame(ts)
        crop = frame[y : y + h, x : x + w]
        save_png(out_dir / f"{name}.png", crop)
        count += 1

    # Cafe 3-ray yellow head symbol (BGR crop + binary HSV mask) from t=315.2s
    cafe_frame = get_frame(315.2)
    sym_bgr = cafe_frame[644:734, 1482:1550]
    sym_hsv = cv2.cvtColor(sym_bgr, cv2.COLOR_BGR2HSV)
    sym_mask = cv2.inRange(sym_hsv, (19, 120, 140), (32, 255, 255))
    save_png(out_dir / "cafe_symbol_bgr.png", sym_bgr)
    save_png(out_dir / "cafe_symbol_mask.png", sym_mask)
    count += 2

    # Schedule R-G signed heart rim template from t=262.0s (r1 c1 slot 1, blonde student)
    sched_frame = get_frame(262.0)
    card11 = sched_frame[505 : 505 + 212, 710 : 710 + 505]
    save_png(out_dir / "schedule_heart_patch.png", card11[160:198, 204:248])
    count += 1

    cap.release()
    return count


if __name__ == "__main__":
    n = extract_all()
    print(f"Extracted {n} templates to {OUT_DIR}")
