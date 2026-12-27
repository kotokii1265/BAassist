"""CLI tool to scan Blue Archive CN Official Backpack into BAassist MaterialLibrary."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.adb_client import AdbClient  # noqa: E402
from src.backpack_scanner import scan_backpack_to_library  # noqa: E402
from src.config import AppConfig  # noqa: E402
from src.material_library import MaterialLibrary  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="从模拟器背包只读扫描设计图/神名文字到本地素材库")
    parser.add_argument(
        "--tabs",
        nargs="+",
        choices=("equipment", "eleph"),
        default=["equipment", "eleph"],
        help="要扫描的背包分类（默认 equipment eleph）",
    )
    parser.add_argument("--max-pages", type=int, default=6, help="每个分类最多翻页数（默认 6）")
    parser.add_argument("--serial", type=str, default="", help="可选：覆盖 config.json 中的 ADB 设备地址")
    parser.add_argument(
        "--import-legacy",
        action="store_true",
        help="同时将 materials/*.png 导入素材库索引",
    )
    args = parser.parse_args()

    cfg = AppConfig.load()
    serial = args.serial.strip() or cfg.adb.device_serial
    adb = AdbClient(cfg.adb.adb_path, serial)
    ok, msg = adb.connect()
    print(f"[ADB] {ok} {msg}")
    if not ok:
        return 2

    lib = MaterialLibrary()
    if args.import_legacy:
        added_legacy = lib.import_legacy_materials()
        if added_legacy:
            print(f"[OK] 已导入历史材料截图 {added_legacy} 项")

    stats = scan_backpack_to_library(
        adb=adb,
        library=lib,
        categories=args.tabs,
        max_pages_per_tab=args.max_pages,
        log=lambda lvl, m: print(f"[{lvl}] {m}", flush=True),
        return_lobby=True,
    )
    print(f"[SUMMARY] {stats} | total_library={lib.count()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
