"""Configuration dataclasses and JSON persistence for BAassist."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List

from .paths import get_app_dir

BASE_DIR = get_app_dir()
DEFAULT_CONFIG_PATH = BASE_DIR / "config.json"

TASK_ORDER: List[tuple[str, str]] = [
    ("startup", "启动游戏与进入大厅"),
    ("club", "小组签到"),
    ("pvp", "战术对抗赛"),
    ("bounty", "悬赏通缉"),
    ("scrimmage", "学院交流会"),
    ("commission", "特殊委托"),
    ("hard_sweep", "困难一键扫荡"),
    ("normal_sweep", "普通一键扫荡"),
    ("crafting", "制造工坊"),
    ("schedule", "日程表"),
    ("cafe", "咖啡厅 (1&2号店)"),
    ("free_pack", "每日免费礼包"),
    ("mail", "邮箱领取"),
    ("normal_material", "材料刷普通关"),
    ("tasks_claim", "工作任务领取"),
    ("momotalk", "清理桃信"),
    ("story", "清理剧情"),
]

DEFAULT_DISABLED_TASKS = frozenset({"normal_sweep", "normal_material", "momotalk", "story"})

BOUNTY_LOCATIONS = ["高架公路", "沙漠铁路", "讲堂"]
SCRIMMAGE_ACADEMIES = ["崔尼蒂", "歌赫娜", "千禧年"]
COMMISSION_TYPES = ["据点防御", "信用回收"]


def default_enabled_tasks() -> Dict[str, bool]:
    return {task_id: (task_id not in DEFAULT_DISABLED_TASKS) for task_id, _ in TASK_ORDER}


@dataclass
class AdbConfig:
    adb_path: str = ""
    device_serial: str = "127.0.0.1:16384"
    package_name: str = "com.RoamingStar.BlueArchive"
    action_delay: float = 0.6
    wait_timeout: float = 60.0


@dataclass
class PvpConfig:
    battles: int = 5
    opponent_slot: int = 1
    skip_battle: bool = True
    claim_rewards: bool = True


@dataclass
class BountyConfig:
    location: str = "讲堂"
    stage: int = 10
    use_max: bool = True
    count: int = 6


@dataclass
class ScrimmageConfig:
    academy: str = "千禧年"
    stage: int = 4
    use_max: bool = True
    count: int = 6


@dataclass
class CommissionConfig:
    req_type: str = "据点防御"
    stage: int = 14
    use_max: bool = False
    count: int = 1


MATERIAL_STOP_MODES = ("sweeps", "drops", "max")
MATERIAL_CATEGORIES = ("auto", "equipment", "eleph", "material")


@dataclass
class MaterialTargetConfig:
    name: str = ""
    image_path: str = ""
    enabled: bool = True
    stop_mode: str = "sweeps"  # "sweeps" | "drops" | "max"
    target_count: int = 3
    primary_only: bool = True
    preferred_area: int = 0    # 0 = auto search within [min_area..max_area]
    category: str = "auto"     # "auto" | "equipment" | "eleph" | "material"
    tier: int = 0              # 0 = auto-infer / all tiers; 1..10 = T1..T10


@dataclass
class HardSweepConfig:
    preset_tabs: List[int] = field(default_factory=lambda: [2])
    use_max: bool = True
    use_target_mode: bool = False
    target_preset_tab: int = 3  # Separate tab from default Hard preset_tabs=[2]
    targets: List[MaterialTargetConfig] = field(default_factory=list)
    pick_stage_index: int = 1   # 0 = all available hard rows, 1..3 = pick N-th available row
    match_threshold: float = 0.78
    batch_sweeps: int = 3


@dataclass
class NormalSweepConfig:
    preset_tabs: List[int] = field(default_factory=lambda: [1])
    use_max: bool = True
    count: int = 3


@dataclass
class NormalMaterialConfig:
    targets: List[MaterialTargetConfig] = field(default_factory=list)
    preset_tab: int = 1        # Dedicated Quick Sweep preset tab (1..7, default 1; avoid hard_sweep tab 2)
    pick_stage_index: int = 1  # When multiple stages drop the target, pick the N-th available row (default 1st)
    min_area: int = 1          # Legacy field kept for backward config compatibility
    max_area: int = 29         # Legacy field kept for backward config compatibility
    scan_from_high: bool = True
    match_threshold: float = 0.78
    batch_sweeps: int = 3
    use_drop_cache: bool = True
    fallback_sub_drop: bool = True


@dataclass
class MomoTalkConfig:
    max_chats: int = 20
    skip_story: bool = True


@dataclass
class StoryConfig:
    include_mini: bool = True
    include_group: bool = True
    include_main: bool = True
    max_episodes: int = 20


@dataclass
class CraftingConfig:
    preset_tab: int = 1
    use_max: bool = True
    count: int = 3


@dataclass
class ScheduleConfig:
    priority_top_regions: int = 2
    fallback_other_regions: bool = True
    prefer_most_hearts: bool = True


@dataclass
class CafeConfig:
    visit_cafe2: bool = True
    claim_earnings: bool = True
    use_invite: bool = True
    cafe1_invite_slot: int = 1
    cafe2_invite_slot: int = 1
    max_pat_passes: int = 4


@dataclass
class AppConfig:
    adb: AdbConfig = field(default_factory=AdbConfig)
    enabled_tasks: Dict[str, bool] = field(default_factory=default_enabled_tasks)
    pvp: PvpConfig = field(default_factory=PvpConfig)
    bounty: BountyConfig = field(default_factory=BountyConfig)
    scrimmage: ScrimmageConfig = field(default_factory=ScrimmageConfig)
    commission: CommissionConfig = field(default_factory=CommissionConfig)
    hard_sweep: HardSweepConfig = field(default_factory=HardSweepConfig)
    normal_sweep: NormalSweepConfig = field(default_factory=NormalSweepConfig)
    normal_material: NormalMaterialConfig = field(default_factory=NormalMaterialConfig)
    crafting: CraftingConfig = field(default_factory=CraftingConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    cafe: CafeConfig = field(default_factory=CafeConfig)
    momotalk: MomoTalkConfig = field(default_factory=MomoTalkConfig)
    story: StoryConfig = field(default_factory=StoryConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "AppConfig":
        cfg = cls()
        if not isinstance(data, dict):
            return cfg

        def _merge(target, section_dict: dict) -> None:
            if not isinstance(section_dict, dict):
                return
            for key, val in section_dict.items():
                if hasattr(target, key):
                    setattr(target, key, val)

        def _parse_targets(raw_list) -> List[MaterialTargetConfig]:
            parsed: List[MaterialTargetConfig] = []
            if not isinstance(raw_list, list):
                return parsed
            for item in raw_list:
                if not isinstance(item, dict):
                    continue
                tc = MaterialTargetConfig()
                _merge(tc, item)
                if tc.stop_mode not in MATERIAL_STOP_MODES:
                    tc.stop_mode = "sweeps"
                if tc.category not in MATERIAL_CATEGORIES:
                    tc.category = "auto"
                tc.tier = max(0, min(10, int(tc.tier)))
                tc.target_count = max(1, min(999, int(tc.target_count)))
                tc.preferred_area = max(0, min(99, int(tc.preferred_area)))
                tc.primary_only = bool(tc.primary_only)
                tc.enabled = bool(tc.enabled)
                parsed.append(tc)
            return parsed

        _merge(cfg.adb, data.get("adb", {}))
        _merge(cfg.pvp, data.get("pvp", {}))
        _merge(cfg.bounty, data.get("bounty", {}))
        _merge(cfg.scrimmage, data.get("scrimmage", {}))
        _merge(cfg.commission, data.get("commission", {}))
        raw_hs = data.get("hard_sweep")
        if isinstance(raw_hs, dict):
            _merge(cfg.hard_sweep, {k: v for k, v in raw_hs.items() if k != "targets"})
            cfg.hard_sweep.targets = _parse_targets(raw_hs.get("targets"))
        _merge(cfg.normal_sweep, data.get("normal_sweep", {}))
        raw_nm = data.get("normal_material")
        if isinstance(raw_nm, dict):
            nm_copy = {k: v for k, v in raw_nm.items() if k != "targets"}
            _merge(cfg.normal_material, nm_copy)
            cfg.normal_material.targets = _parse_targets(raw_nm.get("targets"))
        _merge(cfg.crafting, data.get("crafting", {}))
        _merge(cfg.schedule, data.get("schedule", {}))
        _merge(cfg.cafe, data.get("cafe", {}))
        _merge(cfg.momotalk, data.get("momotalk", {}))
        _merge(cfg.story, data.get("story", {}))

        raw_tasks = data.get("enabled_tasks")
        if isinstance(raw_tasks, dict):
            merged = default_enabled_tasks()
            for task_id, enabled in raw_tasks.items():
                if task_id in merged:
                    merged[task_id] = bool(enabled)
            cfg.enabled_tasks = merged

        # Sanitize critical bounds
        if not cfg.hard_sweep.preset_tabs:
            cfg.hard_sweep.preset_tabs = [2]
        cfg.hard_sweep.preset_tabs = sorted(
            {int(t) for t in cfg.hard_sweep.preset_tabs if 1 <= int(t) <= 7}
        ) or [2]
        cfg.hard_sweep.use_target_mode = bool(cfg.hard_sweep.use_target_mode)
        cfg.hard_sweep.target_preset_tab = max(1, min(7, int(cfg.hard_sweep.target_preset_tab)))
        cfg.hard_sweep.pick_stage_index = max(0, min(3, int(cfg.hard_sweep.pick_stage_index)))
        cfg.hard_sweep.match_threshold = max(0.55, min(0.99, float(cfg.hard_sweep.match_threshold)))
        cfg.hard_sweep.batch_sweeps = max(1, min(20, int(cfg.hard_sweep.batch_sweeps)))
        if not cfg.normal_sweep.preset_tabs:
            cfg.normal_sweep.preset_tabs = [1]
        cfg.normal_sweep.preset_tabs = sorted(
            {int(t) for t in cfg.normal_sweep.preset_tabs if 1 <= int(t) <= 7}
        ) or [1]
        cfg.normal_sweep.count = max(1, min(99, int(cfg.normal_sweep.count)))
        cfg.normal_material.preset_tab = max(1, min(7, int(cfg.normal_material.preset_tab)))
        cfg.normal_material.pick_stage_index = max(0, min(3, int(cfg.normal_material.pick_stage_index)))
        cfg.normal_material.min_area = max(1, min(99, int(cfg.normal_material.min_area)))
        cfg.normal_material.max_area = max(1, min(99, int(cfg.normal_material.max_area)))
        if cfg.normal_material.min_area > cfg.normal_material.max_area:
            cfg.normal_material.min_area, cfg.normal_material.max_area = (
                cfg.normal_material.max_area,
                cfg.normal_material.min_area,
            )
        cfg.normal_material.match_threshold = max(
            0.55, min(0.99, float(cfg.normal_material.match_threshold))
        )
        cfg.normal_material.batch_sweeps = max(1, min(20, int(cfg.normal_material.batch_sweeps)))
        cfg.normal_material.scan_from_high = bool(cfg.normal_material.scan_from_high)
        cfg.normal_material.use_drop_cache = bool(cfg.normal_material.use_drop_cache)
        cfg.normal_material.fallback_sub_drop = bool(cfg.normal_material.fallback_sub_drop)
        cfg.momotalk.max_chats = max(0, min(500, int(cfg.momotalk.max_chats)))
        cfg.story.max_episodes = max(0, min(500, int(cfg.story.max_episodes)))
        cfg.schedule.priority_top_regions = max(1, min(11, int(cfg.schedule.priority_top_regions)))
        cfg.pvp.battles = max(0, min(5, int(cfg.pvp.battles)))
        cfg.pvp.opponent_slot = max(1, min(3, int(cfg.pvp.opponent_slot)))
        return cfg

    def save(self, path: Path = DEFAULT_CONFIG_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG_PATH) -> "AppConfig":
        if not path.exists():
            cfg = cls()
            cfg.save(path)
            return cfg
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls.from_dict(data)
        except (OSError, json.JSONDecodeError):
            return cls()
