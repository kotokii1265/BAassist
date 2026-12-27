"""State-aware daily task runner with cooperative cancellation, in-place resume, and error isolation."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .adb_client import AdbClient
from .config import AppConfig, TASK_ORDER
from .navigator import Navigator, TaskStopped
from .state_machine import (
    TaskFailedError,
    TaskSkippedError,
    TaskTimeoutError,
    detect_global_popup,
    intercept_global_popup,
    save_unknown_snapshot,
)
from .tasks import TASK_HANDLERS
from .vision import detect_current_screen, task_for_screen

LogCallback = Callable[[str, str], None]
StatusCallback = Callable[[str, str], None]

CAMPAIGN_TASKS = {
    "pvp",
    "bounty",
    "scrimmage",
    "commission",
    "hard_sweep",
    "normal_sweep",
    "normal_material",
}
TASK_NAME_MAP = dict(TASK_ORDER)


def plan_task_queue(
    enabled_tasks: Dict[str, bool],
    current_screen: str,
    resume_current_only: bool = False,
) -> Tuple[List[Tuple[str, str]], Optional[str]]:
    """Order enabled tasks so any active non-lobby screen resumes in-place first."""
    detected_task = task_for_screen(current_screen)

    if resume_current_only:
        if detected_task and detected_task in TASK_NAME_MAP:
            return [(detected_task, TASK_NAME_MAP[detected_task])], detected_task
        return [], None

    queue: List[Tuple[str, str]] = [
        (tid, tname) for tid, tname in TASK_ORDER if enabled_tasks.get(tid, False)
    ]

    # Already inside a recognized game screen -> skip startup
    if current_screen != "unknown":
        queue = [item for item in queue if item[0] != "startup"]

    if detected_task:
        for i, item in enumerate(queue):
            if item[0] == detected_task:
                queue.insert(0, queue.pop(i))
                break
    elif current_screen == "campaign":
        campaign_items = [item for item in queue if item[0] in CAMPAIGN_TASKS]
        other_items = [item for item in queue if item[0] not in CAMPAIGN_TASKS]
        queue = campaign_items + other_items

    return queue, detected_task


class DailyRunner:
    """Executes enabled daily tasks against a connected MuMu 12 instance."""

    def __init__(
        self,
        config: AppConfig,
        stop_event: Optional[threading.Event] = None,
        on_log: Optional[LogCallback] = None,
        on_task_status: Optional[StatusCallback] = None,
        resume_current_only: bool = False,
        adb: Optional[AdbClient] = None,
        debug_unknown_dir: Optional[Path] = None,
    ) -> None:
        self.config = config
        self.stop_event = stop_event or threading.Event()
        self.on_log = on_log or (lambda lvl, msg: None)
        self.on_task_status = on_task_status or (lambda tid, st: None)
        self.resume_current_only = resume_current_only
        self._injected_adb = adb
        self.debug_unknown_dir = debug_unknown_dir

    def run(self) -> bool:
        if self._injected_adb is not None:
            adb = self._injected_adb
        else:
            adb = AdbClient(
                adb_path=self.config.adb.adb_path,
                serial=self.config.adb.device_serial,
            )
            ok, msg = adb.connect()
            if not ok:
                self.on_log("ERROR", msg)
                return False
            self.on_log("OK", msg)

        nav = Navigator(
            adb=adb,
            config=self.config,
            stop_event=self.stop_event,
            log=self.on_log,
            debug_unknown_dir=self.debug_unknown_dir,
        )

        # Inspect current screen first so we can clear stray overlays or resume non-lobby screens directly
        try:
            screen = nav.screencap()
            cur_screen = detect_current_screen(screen)
            if task_for_screen(cur_screen) is None and detect_global_popup(screen, cur_screen=cur_screen) is not None:
                intercept_global_popup(nav, screen, cur_screen=cur_screen)
                cur_screen = detect_current_screen(nav.screencap())
        except TaskStopped:
            return False
        except Exception as exc:
            self.on_log("WARN", f"初始画面识别异常，按默认顺序执行: {exc}")
            cur_screen = "unknown"

        queue, detected_task = plan_task_queue(
            self.config.enabled_tasks,
            cur_screen,
            resume_current_only=self.resume_current_only,
        )
        self.on_log(
            "INFO",
            f"当前画面识别为: {cur_screen}"
            + (f" -> 优先接续『{TASK_NAME_MAP[detected_task]}』" if detected_task else ""),
        )

        if self.resume_current_only and not queue:
            self.on_log(
                "WARN",
                f"当前画面 ({cur_screen}) 不是可接续的子界面（如竞技场/悬赏/日程/咖啡厅/制造/邮箱/任务等）。"
                "若要完整跑日常请点击『开始执行日常』。",
            )
            return False

        # Update status badges for items not in planned queue
        planned_ids = {tid for tid, _ in queue}
        for tid, _ in TASK_ORDER:
            if (
                tid == "startup"
                and cur_screen != "unknown"
                and self.config.enabled_tasks.get("startup", False)
                and not self.resume_current_only
            ):
                self.on_task_status(tid, "已完成")
            elif tid not in planned_ids:
                self.on_task_status(tid, "跳过")

        all_ok = True
        for task_id, task_name in queue:
            if self.stop_event.is_set():
                self.on_log("WARN", "已收到停止指令，中止后续任务")
                all_ok = False
                break

            handler = TASK_HANDLERS.get(task_id)
            if handler is None:
                continue

            nav.current_task_id = task_id
            nav.last_snapshot_task_id = None
            self.on_task_status(task_id, "运行中")
            self.on_log("INFO", f"===== 开始任务: {task_name} =====")
            try:
                handler(nav)
                self.on_task_status(task_id, "已完成")
            except TaskStopped:
                self.on_task_status(task_id, "已停止")
                self.on_log("WARN", f"任务『{task_name}』被用户中止")
                all_ok = False
                break
            except TaskSkippedError as exc:
                self.on_task_status(task_id, "异常跳过")
                self.on_log("WARN", f"任务『{task_name}』异常跳过: {exc}")
                all_ok = False
                try:
                    nav.ensure_lobby(timeout=20.0)
                except Exception:
                    pass
            except (TaskTimeoutError, TaskFailedError) as exc:
                self.on_task_status(task_id, "失败")
                self.on_log("ERROR", f"任务『{task_name}』未完成: {exc}")
                all_ok = False
                try:
                    nav.ensure_lobby(timeout=20.0)
                except Exception:
                    pass
            except Exception as exc:
                self.on_task_status(task_id, "失败")
                self.on_log("ERROR", f"任务『{task_name}』异常: {exc}")
                if nav.last_snapshot_task_id != task_id:
                    try:
                        save_unknown_snapshot(
                            screen=nav.screencap(),
                            task_id=task_id,
                            reason=f"未捕获异常: {exc}",
                            phase="exception",
                            screen_name="unknown",
                            debug_dir=nav.debug_unknown_dir,
                            log=self.on_log,
                        )
                    except Exception:
                        pass
                all_ok = False
                try:
                    nav.ensure_lobby(timeout=20.0)
                except Exception:
                    pass

        if all_ok and not self.stop_event.is_set():
            self.on_log("OK", "全部目标任务执行完成！")
        return all_ok
