"""Daily automation tasks package."""

from .bounty import run_bounty
from .cafe import run_cafe
from .club import run_club
from .commission import run_commission
from .crafting import run_crafting
from .free_pack import run_free_pack
from .hard_sweep import run_hard_sweep
from .mail import run_mail
from .pvp import run_pvp
from .schedule import run_schedule
from .scrimmage import run_scrimmage
from .startup import run_startup
from .tasks_claim import run_tasks_claim

TASK_HANDLERS = {
    "startup": run_startup,
    "club": run_club,
    "pvp": run_pvp,
    "bounty": run_bounty,
    "scrimmage": run_scrimmage,
    "commission": run_commission,
    "hard_sweep": run_hard_sweep,
    "crafting": run_crafting,
    "schedule": run_schedule,
    "cafe": run_cafe,
    "free_pack": run_free_pack,
    "mail": run_mail,
    "tasks_claim": run_tasks_claim,
}

__all__ = ["TASK_HANDLERS"]
