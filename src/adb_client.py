"""MuMu 12 ADB wrapper with auto-discovery, port scanning, 1080p canonical scaling, and silent execution."""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

CANONICAL_WIDTH = 1920
CANONICAL_HEIGHT = 1080

MUMU_ADB_CANDIDATES = [
    r"D:\MuMu Player 12\shell\adb.exe",
    r"D:\MuMu Player 12\nx_main\adb.exe",
    r"C:\MuMu Player 12\shell\adb.exe",
    r"C:\MuMu Player 12\nx_main\adb.exe",
    r"E:\MuMu Player 12\shell\adb.exe",
    r"E:\MuMu Player 12\nx_main\adb.exe",
    r"F:\MuMu Player 12\shell\adb.exe",
    r"F:\MuMu Player 12\nx_main\adb.exe",
    r"D:\MuMuPlayer-12.0\shell\adb.exe",
    r"D:\MuMuPlayer-12.0\nx_main\adb.exe",
    r"C:\MuMuPlayer-12.0\shell\adb.exe",
    r"C:\MuMuPlayer-12.0\nx_main\adb.exe",
    r"E:\MuMuPlayer-12.0\shell\adb.exe",
    r"E:\MuMuPlayer-12.0\nx_main\adb.exe",
    r"F:\MuMuPlayer-12.0\shell\adb.exe",
    r"F:\MuMuPlayer-12.0\nx_main\adb.exe",
    r"D:\Program Files\Netease\MuMu Player 12\shell\adb.exe",
    r"D:\Program Files\Netease\MuMu Player 12\nx_main\adb.exe",
    r"C:\Program Files\Netease\MuMu Player 12\shell\adb.exe",
    r"C:\Program Files\Netease\MuMu Player 12\nx_main\adb.exe",
    r"E:\Program Files\Netease\MuMu Player 12\shell\adb.exe",
    r"E:\Program Files\Netease\MuMu Player 12\nx_main\adb.exe",
    r"F:\Program Files\Netease\MuMu Player 12\shell\adb.exe",
    r"F:\Program Files\Netease\MuMu Player 12\nx_main\adb.exe",
    r"D:\Program Files\Netease\MuMuPlayer-12.0\shell\adb.exe",
    r"D:\Program Files\Netease\MuMuPlayer-12.0\nx_main\adb.exe",
    r"C:\Program Files\Netease\MuMuPlayer-12.0\shell\adb.exe",
    r"C:\Program Files\Netease\MuMuPlayer-12.0\nx_main\adb.exe",
    r"E:\Program Files\Netease\MuMuPlayer-12.0\shell\adb.exe",
    r"E:\Program Files\Netease\MuMuPlayer-12.0\nx_main\adb.exe",
    r"F:\Program Files\Netease\MuMuPlayer-12.0\shell\adb.exe",
    r"F:\Program Files\Netease\MuMuPlayer-12.0\nx_main\adb.exe",
]

MUMU_MANAGER_CANDIDATES = [
    r"D:\MuMu Player 12\shell\MuMuManager.exe",
    r"D:\MuMu Player 12\nx_main\MuMuManager.exe",
    r"C:\MuMu Player 12\shell\MuMuManager.exe",
    r"C:\MuMu Player 12\nx_main\MuMuManager.exe",
    r"E:\MuMu Player 12\shell\MuMuManager.exe",
    r"E:\MuMu Player 12\nx_main\MuMuManager.exe",
    r"F:\MuMu Player 12\shell\MuMuManager.exe",
    r"F:\MuMu Player 12\nx_main\MuMuManager.exe",
    r"D:\MuMuPlayer-12.0\shell\MuMuManager.exe",
    r"D:\MuMuPlayer-12.0\nx_main\MuMuManager.exe",
    r"C:\MuMuPlayer-12.0\shell\MuMuManager.exe",
    r"C:\MuMuPlayer-12.0\nx_main\MuMuManager.exe",
    r"E:\MuMuPlayer-12.0\shell\MuMuManager.exe",
    r"E:\MuMuPlayer-12.0\nx_main\MuMuManager.exe",
    r"F:\MuMuPlayer-12.0\shell\MuMuManager.exe",
    r"F:\MuMuPlayer-12.0\nx_main\MuMuManager.exe",
    r"D:\Program Files\Netease\MuMu Player 12\shell\MuMuManager.exe",
    r"D:\Program Files\Netease\MuMu Player 12\nx_main\MuMuManager.exe",
    r"C:\Program Files\Netease\MuMu Player 12\shell\MuMuManager.exe",
    r"C:\Program Files\Netease\MuMu Player 12\nx_main\MuMuManager.exe",
    r"E:\Program Files\Netease\MuMu Player 12\shell\MuMuManager.exe",
    r"E:\Program Files\Netease\MuMu Player 12\nx_main\MuMuManager.exe",
    r"F:\Program Files\Netease\MuMu Player 12\shell\MuMuManager.exe",
    r"F:\Program Files\Netease\MuMu Player 12\nx_main\MuMuManager.exe",
    r"D:\Program Files\Netease\MuMuPlayer-12.0\shell\MuMuManager.exe",
    r"D:\Program Files\Netease\MuMuPlayer-12.0\nx_main\MuMuManager.exe",
    r"C:\Program Files\Netease\MuMuPlayer-12.0\shell\MuMuManager.exe",
    r"C:\Program Files\Netease\MuMuPlayer-12.0\nx_main\MuMuManager.exe",
    r"E:\Program Files\Netease\MuMuPlayer-12.0\shell\MuMuManager.exe",
    r"E:\Program Files\Netease\MuMuPlayer-12.0\nx_main\MuMuManager.exe",
    r"F:\Program Files\Netease\MuMuPlayer-12.0\shell\MuMuManager.exe",
    r"F:\Program Files\Netease\MuMuPlayer-12.0\nx_main\MuMuManager.exe",
]

STANDARD_MUMU_SERIALS = [
    "127.0.0.1:16384",
    "127.0.0.1:16416",
    "127.0.0.1:16448",
    "127.0.0.1:16480",
    "127.0.0.1:5555",
    "127.0.0.1:7555",
]


def _creation_flags() -> int:
    if os.name == "nt":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return 0


def _decode_output(data: bytes) -> str:
    """Decode subprocess bytes trying UTF-8 first then GBK (cp936) for Chinese Windows messages."""
    if not data:
        return ""
    try:
        return data.decode("utf-8").strip()
    except UnicodeDecodeError:
        return data.decode("gbk", errors="replace").strip()


def discover_adb(configured_path: str = "") -> str:
    """Locate adb.exe from configured path, standard MuMu 12 locations, or PATH."""
    if configured_path and Path(configured_path).is_file():
        return configured_path
    for candidate in MUMU_ADB_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    which_adb = shutil.which("adb")
    if which_adb:
        return which_adb
    return configured_path or MUMU_ADB_CANDIDATES[0]


def discover_mumu_manager(adb_path: str = "") -> Optional[str]:
    """Locate MuMuManager.exe relative to adb.exe or in standard MuMu 12 install directories."""
    candidates: List[Path] = []
    if adb_path:
        p = Path(adb_path)
        candidates.extend(
            [
                p.parent / "MuMuManager.exe",
                p.parent.parent / "shell" / "MuMuManager.exe",
                p.parent.parent / "nx_main" / "MuMuManager.exe",
            ]
        )
    candidates.extend(Path(c) for c in MUMU_MANAGER_CANDIDATES)
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def parse_mumu_manager_info(raw_text: str) -> List[Dict[str, Any]]:
    """Parse `MuMuManager.exe info -v all` JSON output (single or multi-instance)."""
    text = (raw_text or "").strip()
    if not text:
        return []
    # Find the JSON object in case MuMuManager prints extra prefix/suffix lines
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return []
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, dict):
        return []

    items: List[Tuple[str, Dict[str, Any]]] = []
    if "adb_port" in payload or "is_android_started" in payload or "name" in payload:
        items.append((str(payload.get("index", "0")), payload))
    else:
        for k, v in payload.items():
            if isinstance(v, dict):
                items.append((str(k), v))

    results: List[Dict[str, Any]] = []
    for idx, info in items:
        ip = str(info.get("adb_host_ip") or "127.0.0.1").strip() or "127.0.0.1"
        try:
            port = int(info.get("adb_port") or 0)
        except (TypeError, ValueError):
            port = 0
        started = bool(info.get("is_android_started", False))
        name = str(info.get("name") or f"实例 {idx}")
        serial = f"{ip}:{port}" if port > 0 else ""
        results.append(
            {
                "index": idx,
                "name": name,
                "started": started,
                "serial": serial,
                "adb_port": port,
            }
        )
    return results


def _parse_online_adb_devices(dev_out: str) -> List[str]:
    serials: List[str] = []
    for line in dev_out.splitlines():
        line = line.strip()
        if not line or line.startswith("List of devices"):
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            serials.append(parts[0])
    return serials


def discover_mumu_devices(adb_path: str = "") -> Tuple[List[str], List[str]]:
    """Discover reachable MuMu 12 ADB serials via MuMuManager, `adb devices`, and port scan."""
    resolved_adb = discover_adb(adb_path)
    notes: List[str] = []
    candidates: List[str] = []

    def add_candidate(s: str) -> None:
        if s and s not in candidates:
            candidates.append(s)

    # 1. Query MuMuManager.exe info -v all
    mgr = discover_mumu_manager(resolved_adb)
    if mgr:
        try:
            res = subprocess.run(
                [mgr, "info", "-v", "all"],
                capture_output=True,
                timeout=6.0,
                creationflags=_creation_flags(),
            )
            raw = _decode_output(res.stdout) or _decode_output(res.stderr)
            instances = parse_mumu_manager_info(raw)
            for inst in instances:
                if inst["started"] and inst["serial"]:
                    add_candidate(inst["serial"])
                    notes.append(f"MuMuManager 检测到运行中实例『{inst['name']}』: {inst['serial']}")
                elif inst["started"] and inst["adb_port"] == 0:
                    notes.append(f"实例『{inst['name']}』已启动但未报告 ADB 端口（请检查设置中的 ADB 调试开关）")
                elif not inst["started"]:
                    notes.append(f"实例『{inst['name']}』当前未启动")
        except Exception as exc:
            notes.append(f"调用 MuMuManager 失败: {exc}")

    if not (Path(resolved_adb).is_file() or shutil.which(resolved_adb)):
        notes.append(f"未找到 adb.exe: {resolved_adb}")
        return [], notes

    # 2. Check already-attached online devices from `adb devices`
    online: List[str] = []
    try:
        dev_res = subprocess.run(
            [resolved_adb, "devices"],
            capture_output=True,
            timeout=6.0,
            creationflags=_creation_flags(),
        )
        existing_online = _parse_online_adb_devices(_decode_output(dev_res.stdout))
        for s in existing_online:
            if s not in online:
                online.append(s)
            add_candidate(s)
    except Exception:
        pass

    # 3. Append standard MuMu 12 ports as fallback candidates
    for s in STANDARD_MUMU_SERIALS:
        add_candidate(s)

    # 4. Probe candidates that are not yet verified online
    for serial in candidates:
        if serial in online:
            continue
        try:
            c_res = subprocess.run(
                [resolved_adb, "connect", serial],
                capture_output=True,
                timeout=2.5,
                creationflags=_creation_flags(),
            )
            c_out = _decode_output(c_res.stdout) or _decode_output(c_res.stderr)
            if "connected to" in c_out.lower() or "already connected" in c_out.lower():
                st_res = subprocess.run(
                    [resolved_adb, "-s", serial, "get-state"],
                    capture_output=True,
                    timeout=2.5,
                    creationflags=_creation_flags(),
                )
                if st_res.returncode == 0:
                    online.append(serial)
        except Exception:
            continue

    return online, notes


class AdbError(RuntimeError):
    """Raised when an ADB operation fails."""


class AdbClient:
    """ADB client that exposes 1920x1080 canonical coordinates regardless of device resolution."""

    def __init__(self, adb_path: str = "", serial: str = "127.0.0.1:16384") -> None:
        self.adb_path = discover_adb(adb_path)
        self.serial = serial.strip() or "127.0.0.1:16384"
        self.device_size: Tuple[int, int] = (CANONICAL_WIDTH, CANONICAL_HEIGHT)

    def _run(
        self,
        args: list[str],
        use_serial: bool = True,
        timeout: float = 15.0,
    ) -> subprocess.CompletedProcess[bytes]:
        if not Path(self.adb_path).is_file() and shutil.which(self.adb_path) is None:
            raise AdbError(f"找不到 ADB 可执行文件: {self.adb_path}")
        cmd = [self.adb_path]
        if use_serial and self.serial:
            cmd.extend(["-s", self.serial])
        cmd.extend(args)
        return subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout,
            creationflags=_creation_flags(),
        )

    def _is_serial_ready(self, serial: str) -> bool:
        try:
            res = subprocess.run(
                [self.adb_path, "-s", serial, "get-state"],
                capture_output=True,
                timeout=3.0,
                creationflags=_creation_flags(),
            )
            return res.returncode == 0 and _decode_output(res.stdout) == "device"
        except Exception:
            return False

    def connect(self, auto_discover: bool = True) -> Tuple[bool, str]:
        """Connect to the configured MuMu device, auto-switching port if refused."""
        try:
            if not self._is_serial_ready(self.serial):
                res = self._run(["connect", self.serial], use_serial=False, timeout=5.0)
                raw_out = _decode_output(res.stdout) or _decode_output(res.stderr)

                if not self._is_serial_ready(self.serial):
                    if auto_discover:
                        found, notes = discover_mumu_devices(self.adb_path)
                        if found:
                            old_serial = self.serial
                            self.serial = found[0]
                            self._refresh_resolution()
                            w, h = self.device_size
                            ratio_warn = ""
                            if h > 0 and abs((w / h) - (16.0 / 9.0)) > 0.03:
                                ratio_warn = " [警告: 非16:9横屏分辨率，建议设置为1920×1080]"
                            return True, (
                                f"原地址 {old_serial} 连接失败，已自动切换并连接 {self.serial} (分辨率 {w}×{h}){ratio_warn}"
                            )
                        detail = f" ({'; '.join(notes)})" if notes else ""
                    else:
                        detail = ""

                    return False, (
                        f"无法连接 {self.serial}: {raw_out or '目标计算机积极拒绝连接 (10061)'}{detail}\n"
                        "排查步骤: 1) 确认 MuMu 12 已启动到安卓桌面；"
                        "2) 在 MuMu 设置中心 -> 其他 -> 开启『ADB 调试』；"
                        "3) 在 MuMu 右上角『问题诊断』核对 ADB 端口或点击界面『扫描端口』。"
                    )

            self._refresh_resolution()
            w, h = self.device_size
            ratio_warn = ""
            if h > 0 and abs((w / h) - (16.0 / 9.0)) > 0.03:
                ratio_warn = " [警告: 非16:9横屏分辨率，建议设置为1920×1080]"
            return True, f"已连接 {self.serial} (分辨率 {w}×{h}){ratio_warn}"
        except Exception as exc:
            return False, f"ADB 连接异常: {exc}"

    def _refresh_resolution(self) -> None:
        res = self._run(["shell", "wm", "size"], timeout=6.0)
        text = _decode_output(res.stdout)
        matches = re.findall(r"(\d+)x(\d+)", text)
        if matches:
            w, h = map(int, matches[-1])
            if w < h:
                w, h = h, w
            self.device_size = (w, h)

    def screencap(self) -> np.ndarray:
        """Capture current screen via ADB and normalize to 1920x1080 BGR."""
        res = self._run(["exec-out", "screencap", "-p"], timeout=12.0)
        if res.returncode != 0 or not res.stdout:
            err = _decode_output(res.stderr)
            raise AdbError(f"ADB 截图失败: {err or res.returncode}")

        buf = np.frombuffer(res.stdout, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise AdbError("ADB 截图解码失败 (返回数据非有效 PNG)")

        h, w = img.shape[:2]
        self.device_size = (w, h)
        if (w, h) != (CANONICAL_WIDTH, CANONICAL_HEIGHT):
            img = cv2.resize(
                img,
                (CANONICAL_WIDTH, CANONICAL_HEIGHT),
                interpolation=cv2.INTER_AREA if w > CANONICAL_WIDTH else cv2.INTER_LINEAR,
            )
        return img

    def _to_device_xy(self, x: int, y: int) -> Tuple[int, int]:
        dw, dh = self.device_size
        rx = int(round(x * dw / CANONICAL_WIDTH))
        ry = int(round(y * dh / CANONICAL_HEIGHT))
        return max(0, min(dw - 1, rx)), max(0, min(dh - 1, ry))

    def tap(self, x: int, y: int, jitter: int = 2) -> None:
        """Tap canonical 1920x1080 coordinates with optional micro-jitter."""
        if jitter > 0:
            x = max(0, min(CANONICAL_WIDTH - 1, x + random.randint(-jitter, jitter)))
            y = max(0, min(CANONICAL_HEIGHT - 1, y + random.randint(-jitter, jitter)))
        dx, dy = self._to_device_xy(x, y)
        res = self._run(["shell", "input", "tap", str(dx), str(dy)], timeout=8.0)
        if res.returncode != 0:
            err = _decode_output(res.stderr)
            raise AdbError(f"ADB 点击失败 ({dx}, {dy}): {err}")

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 320,
    ) -> None:
        """Swipe between two canonical 1920x1080 points."""
        dx1, dy1 = self._to_device_xy(x1, y1)
        dx2, dy2 = self._to_device_xy(x2, y2)
        res = self._run(
            ["shell", "input", "swipe", str(dx1), str(dy1), str(dx2), str(dy2), str(duration_ms)],
            timeout=10.0,
        )
        if res.returncode != 0:
            err = _decode_output(res.stderr)
            raise AdbError(f"ADB 滑动失败: {err}")

    def start_app(self, package_name: str) -> None:
        """Launch the target Android package via monkey."""
        res = self._run(
            [
                "shell",
                "monkey",
                "-p",
                package_name,
                "-c",
                "android.intent.category.LAUNCHER",
                "1",
            ],
            timeout=12.0,
        )
        if res.returncode != 0:
            err = _decode_output(res.stderr)
            raise AdbError(f"启动应用失败 ({package_name}): {err}")

    def is_app_running(self, package_name: str) -> bool:
        """Check if the game package currently has a live process."""
        res = self._run(["shell", "pidof", package_name], timeout=6.0)
        return res.returncode == 0 and bool(res.stdout.strip())
