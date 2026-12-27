"""Build a clean standalone Windows test release zip for BAassist."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SPEC_PATH = BASE_DIR / "BAassist.spec"
DIST_APP_DIR = BASE_DIR / "dist" / "BAassist"
RELEASE_DIR = BASE_DIR / "release"
RELEASE_ZIP = RELEASE_DIR / "BAassist_win64_test.zip"

README_TEXT = """BAassist - 碧蓝档案（国服官服）MuMu 12 日常自动化助手（测试版）
================================================================

一、运行环境要求
1. Windows 10 / 11（64 位），无需安装 Python。
2. MuMu 模拟器 12，分辨率建议设为 1920×1080 横屏（其他 16:9 横屏也可自动缩放）。
3. 游戏客户端：碧蓝档案国服官服（包名 com.RoamingStar.BlueArchive）。

二、首次使用步骤
1. 解压本压缩包到任意不含特殊权限限制的英文或中文目录（请勿直接在压缩包内双击运行）。
2. 启动 MuMu 模拟器 12 并进入安卓桌面。
3. 在 MuMu 12 右上角「设置中心 -> 其他」中开启「ADB 调试」。
4. 双击运行 BAassist.exe。
5. 点击顶部「自动查找」定位 adb.exe（如自动识别失败可手动浏览选择 MuMu 安装目录 shell\\adb.exe 或 nx_main\\adb.exe）。
6. 点击「扫描端口」自动识别运行中的 MuMu 实例并完成连接测试。
7. 可先点击左侧「截取当前画面并识别测试」确认截图、界面识别与中文 OCR 均正常。
8. 按需勾选日常任务与参数（悬赏/学院/委托、困难预设组、制造、日程、咖啡厅、对抗赛等），点击「开始执行日常」。

三、内置功能说明（v0.3.0）
- 启动游戏与进入大厅（自动关闭登录公告「沙勒新闻」）
- 小组签到
- 战术对抗赛（支持跳过/非跳过、动态超时与步数预算、0 券自动停止并领奖）
- 悬赏通缉 / 学院交流会 / 特别委托（OCR 定位关卡、0 券/体力不足自动退出）
- 困难一键快速战斗（预设组 1~7 可选，默认组 2；可选启用『登记目标』模式，默认预设组 3，按神名文字/材料动态筛选困难关卡并识别 3/3 上限）
- 普通一键扫荡（默认不勾选，预设组 1~7 可选，默认组 1，支持最大值或指定次数）
- 材料刷普通关（默认不勾选，复用一键快速战斗预设组 1 + 登记目标类别/T1~T10 阶数筛选，支持从背包只读扫描入库与素材库选择，复数关卡可选第 1~3 个或全部，底栏计数框 + 体力预览双重校对防超刷，不推送）
- 制造工坊（自动领取与快速制造，材料不足/槽位已满安全跳过）
- 日程表（默认优先顶部地区，按已拥有带粉心边框好感人数最多优先，支持原地优先高好感教室）
- 咖啡厅 1&2 号店（仅摸头顶有黄色三射线符号的学生、领收益、邀请券、补摸头与遮挡跳过）
- 每日免费礼包（严格 OCR 校验「每日免费礼包 + 免费」后再确认购买）
- 邮箱领取 / 工作任务领取
- 清理桃信（默认不勾选，自动未读排序、回复、跳过好感故事并领取青辉石奖励）
- 清理剧情（默认不勾选，支持小故事/社团故事/主线故事，自动跳过战斗关卡）
- 支持非大厅子界面原地接续（「检测并继续当前界面」）
- 默认 ADB 等待超时调整为 60s（GUI 上限 120s）
- 内置离线 RapidOCR 中文识别（PP-OCRv6）与 57 张 1080p 模板，无需联网下载模型

四、安全说明
- 本工具内置高危消费拦截，遇到涉及青辉石、体力购买、挑战券购买、充值等确认弹窗会自动点击「取消」/「关闭」。
- 但游戏版本更新可能导致界面微调，首次测试建议留意运行日志，如遇异常请点击「停止」。
- 本工具不会进入招募抽卡、不会改动角色养成/装备/编队、不会退出小组或删除好友。

五、问题反馈
如运行中遇到卡住或未识别界面，程序会自动将当时截图保存至同级目录的 debug_unknown\\ 文件夹。
请将以下信息一并反馈：
1. 运行日志截图或复制的日志文本
2. debug_unknown\\ 下新生成的 PNG 截图
3. 你所在的任务名称与 MuMu 12 分辨率设置
"""


def _build_clean_config() -> dict:
    sys.path.insert(0, str(BASE_DIR))
    from src.config import AppConfig

    cfg = AppConfig()
    cfg.adb.adb_path = ""
    cfg.adb.device_serial = "127.0.0.1:16384"
    return cfg.to_dict()


def main() -> int:
    if not SPEC_PATH.is_file():
        raise FileNotFoundError(f"Spec not found: {SPEC_PATH}")

    print("[1/3] Running PyInstaller build...")
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", str(SPEC_PATH)]
    res = subprocess.run(cmd, cwd=str(BASE_DIR))
    if res.returncode != 0:
        return res.returncode

    if not (DIST_APP_DIR / "BAassist.exe").is_file():
        raise RuntimeError(f"Expected executable missing: {DIST_APP_DIR / 'BAassist.exe'}")

    print("[2/3] Writing clean default config.json and README_测试说明.txt...")
    clean_cfg = _build_clean_config()
    (DIST_APP_DIR / "config.json").write_text(
        json.dumps(clean_cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (DIST_APP_DIR / "README_测试说明.txt").write_text(README_TEXT, encoding="utf-8")

    # Ensure no leftover dev artifacts exist inside dist\BAassist
    for forbidden in ("debug_unknown", "logs"):
        target = DIST_APP_DIR / forbidden
        if target.exists():
            shutil.rmtree(target)

    print("[3/3] Creating release zip archive...")
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    if RELEASE_ZIP.exists():
        RELEASE_ZIP.unlink()

    file_count = 0
    with zipfile.ZipFile(RELEASE_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(DIST_APP_DIR.rglob("*")):
            if not path.is_file():
                continue
            arcname = Path("BAassist") / path.relative_to(DIST_APP_DIR)
            zf.write(path, arcname.as_posix())
            file_count += 1

    size_mb = RELEASE_ZIP.stat().st_size / (1024 * 1024)
    print(f"DONE: {RELEASE_ZIP} | files={file_count} | size={size_mb:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
