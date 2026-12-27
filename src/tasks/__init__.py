"""Daily automation tasks package."""

from .bounty import run_bounty
from .cafe import run_cafe
from .club import run_club
from .commission import run_commission
from .crafting import run_crafting
from .free_pack import run_free_pack
from .hard_sweep import run_hard_sweep
from .mail import run_mail
from .momotalk import run_momotalk
from .normal_material import run_normal_material
from .normal_sweep import run_normal_sweep
from .pvp import run_pvp
from .schedule import run_schedule
from .scrimmage import run_scrimmage
from .startup import run_startup
from .story import run_story
from .tasks_claim import run_tasks_claim

TASK_HANDLERS = {
    "startup": run_startup,
    "club": run_club,
    "pvp": run_pvp,
    "bounty": run_bounty,
    "scrimmage": run_scrimmage,
    "commission": run_commission,
    "hard_sweep": run_hard_sweep,
    "normal_sweep": run_normal_sweep,
    "normal_material": run_normal_material,
    "crafting": run_crafting,
    "schedule": run_schedule,
    "cafe": run_cafe,
    "free_pack": run_free_pack,
    "mail": run_mail,
    "tasks_claim": run_tasks_claim,
    "momotalk": run_momotalk,
    "story": run_story,
}

__all__ = ["TASK_HANDLERS"]
