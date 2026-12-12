"""Compare exposure and movement over the shared duration of each pair of drops."""
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np

from . import tt1097_depth_transfer as R
from .tt4_transfer_trial import _read,_write,_hash

G,S,T = R.G,R.S,R.T
ROOT = Path('artifacts/tt1098_depth_audit')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(R.__file__),Path(G.audit.__file__),Path(R.Check.__file__),
             R.PLAN,R.ROOT/'summary.json',S.PLAN,S.ROOT/'summary.json',T.M.T.A.MODEL,Path(T.__file__)]
    pairs = []
    pilot = _read(S.ROOT/'summary.json')['rows']
    for old,new in zip(pilot[::2],pilot[1::2],strict=True):
        paths = [S.ROOT/r['file'] for r in [old,new]]
        assert [_hash(f) for f in paths]==[old['digest'],new['digest']]
        files.extend(paths)
        pairs.append(dict(group='pilot',profile=old['profile'],label=old['source'],paths=list(map(str,paths))))
    for c,r in zip(_read(R.PLAN)['cases'],_read(R.ROOT/'summary.json')['rows'],strict=True):
        f = Path(c['origin'])
        paths = [f,R.ROOT/f.name]
        assert _hash(paths[-1])==r['trial']
        files.extend(paths)
        pairs.append(dict(group='replication',profile=c['profile'],label=c['index'],paths=list(map(str,paths))))
    _write(PLAN,dict(pairs=pairs,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
         method='Diagnostic only after the paired outcomes. Measure through the earlier arm '
         'termination or shorter cap. Use the public angular model and encoders to '
         'measure maximum descent from each initial paddle position and pitch. '
         'Report missing velocity packets, simultaneous missing packets, absolute '
         'observed depth velocity and command clipping. Independently reissue all '
         'pilot tapes for geometry and physical flights. No further training.'))


def metrics(z,n,arm):
    h = z['history'][:n]
    u = np.asarray(z['trial']['actions'][:n])
    pose = arm.pose(np.array([q for x,q,r in h]))
    valid = np.array([x is not None for x,q,r in h])
    velocity = np.array([x[4] for x,q,r in h if x is not None])
    return dict(drop_mm=float((pose[0,2]-min(pose[:,2]))*1000),
                pitch_mrad=float(abs(pose[:,4]-pose[0,4]).max()*1000),
                velocity_p99=float(np.percentile(abs(velocity),99)),
                saturated=int((abs(u).max(1)>=.35).sum()),
                missing=(np.flatnonzero(~valid[1:])+1).tolist())


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    arm = T.M.T.A.Arm()
    with G.longer_neck():
        guard = G.audit.audit_cad()
    rows,proofs = [],[]
    for job in p['pairs']:
        paths = list(map(Path,job['paths']))
        old,new = map(_read,paths)
        assert old['before']==new['before']
        assert old['trial']['seed']==new['trial']['seed']
        assert old['trial']['physics']==new['trial']['physics']
        if job['group']=='pilot':
            for f in paths:
                with G.longer_neck(),patch.object(G.audit,'Audit',R.Check.Simultaneous):
                    result = G.audit.replay(f,guard,rgb=False)
                assert result['blade_gripper_m']>0
                proofs.append(result)
        n = min(len(z['history']) for z in [old,new])
        a,b = [metrics(z,n,arm) for z in [old,new]]
        rows.append(dict(job,n=n,base=a,damped=b,common_missing=sorted(set(a['missing'])&set(b['missing']))))
        print(job['group'],job['profile'],job['label'],n,round(a['drop_mm'],1),round(b['drop_mm'],1),
              len(a['missing']),len(b['missing']),flush=True)
    evidence = ROOT/'pilot-audits.json.gz'
    _write(evidence,proofs)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),proofs=_hash(evidence),rows=rows))


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
