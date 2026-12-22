"""Control 14. Score the same fixed-range implementation used by practice."""
from pathlib import Path

from .attempt import Attempt
from .component_score import CL694, run, summary

ROOT = Path("artifacts/real_bouncing/control14")
SEEDS = dict(nominal=13501,load=13601,lag=13701)
ROLES = ("reset","hold","compete","range","range_frozen","range_cold")


if __name__=="__main__":
    model = CL694()
    summary([row for panel in SEEDS for row in run(panel,model,seeds=SEEDS,
             roles=ROLES,factory=Attempt,root=ROOT)])
