"""Task: Normal Stage One-Click Quick Sweep (普通一键快速战斗) via shared FSM."""

from __future__ import annotations

from ..navigator import Navigator
from .hard_sweep import run_quick_sweep


def run_normal_sweep(nav: Navigator, timeout: float = 120.0, max_steps: int = 120) -> None:
    cfg = nav.config.normal_sweep
    run_quick_sweep(
        nav=nav,
        task_id="normal_sweep",
        label_prefix="普通",
        preset_tabs=cfg.preset_tabs,
        default_tab=1,
        use_max=cfg.use_max,
        count=cfg.count,
        timeout=timeout,
        max_steps=max_steps,
    )
