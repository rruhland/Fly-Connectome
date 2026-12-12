"""Post hoc perturbations of the TT1790 D release with unchanged players."""
from dataclasses import asdict, replace
from pathlib import Path
import sys
from unittest.mock import patch

from . import tt1790_sustained_transfer as R
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1792_drift_controls')
PLAN = ROOT/'protocol.json'
DRIVE = ('gain','strength','armature','tau_ms','poll_steps','half_play_counts')
PROFILES = {
    'still':replace(R.PROFILES['D'],mean_mps=.00001,gust_mps=.000005),
    'driveC':replace(R.PROFILES['D'],**{k:getattr(R.PROFILES['C'],k) for k in DRIVE})}
ARMS = {k:R.ARMS[k] for k in ('span_free','game_free')}
CAP = {k:R.CAP[k] for k in ARMS}


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(R.PLAN)
    for path in (R.PLAN,Path(__file__),*R.ROOT.glob('*-*.json.gz')):
        p['pins'][str(path.resolve().relative_to(Path.cwd()))] = _hash(path)
    p.update(arms=ARMS,cap=CAP,physics={k:asdict(v) for k,v in PROFILES.items()},
        seeds=[p['seeds'][1]]*2,profiles=list(PROFILES),
        method='Post hoc D failure analysis only. Hold D seed and all else constant, '
        'intervene on wind or on drive group only. Compare both wide-range players. '
        'No change to controller parameters, sensors, training or audit thresholds.')
    _write(PLAN,p)


def run(slot):
    # Separate paths are necessary because both interventions use the D release.
    p = _read(PLAN)
    for key in PROFILES:
        root = ROOT/key
        root.mkdir(exist_ok=True)
        plan = root/'protocol.json'
        _write(plan,dict(p,seeds=p['seeds'][:1],profiles=[key]))
        with patch.multiple(R,ROOT=root,PLAN=plan,PROFILES=PROFILES,ARMS=ARMS,CAP=CAP):
            R.run(slot)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
