"""Control 18. Replicate confidence transfer and displace prior horizons."""
from pathlib import Path

from .transfer_score import report, run, study

ROOT = Path("artifacts/real_bouncing/control18")
PANELS = dict(nominal=15301,load=15401,switch=15501)
ROLES = ("fresh","carry","confidence","displaced","frozen","cold","cl694")


if __name__=="__main__":
    model = study.bench.CL694()
    report([row for panel in PANELS for row in run(panel,model,panels=PANELS,
            roles=ROLES,root=ROOT,reverse=True)])
