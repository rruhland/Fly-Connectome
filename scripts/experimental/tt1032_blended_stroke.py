"""Calibrate one movement per optical class using robustness across launches."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt1031_phase_programs as T
from .tt4_transfer_trial import _read, _write, _hash

P = T.P
ROOT = Path('artifacts/tt1032_blended_stroke')
PLAN = ROOT/'protocol.json'
POLICY = ROOT/'policy.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert not any(_read(m.ROOT/'summary.json')['advance'] for m in [P,T])
    files = [Path(__file__),P.PLAN,T.PLAN,P.ROOT/'summary.json',T.ROOT/'summary.json',
             Path(P.__file__),Path(T.__file__),P.R.PLAN,P.R.TEST,P.R.FIXTURE,
             *[T.path(i) for i in range(len(T.NAMES))]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT969 practice. The previous broad approaches missed different '
        'gates. Combine a phase program and a fixed-plane pose movement in drive '
        'coordinates, using the two best of each per TT1031 optical group. '
        'Score endpoints and equal blends with plus and minus smooth motor noise. '
        'A class can change only if at least two nominal net saves, no nominal '
        'loss of a verified win and positive mean net after removing any one '
        'launch. Select for the largest remaining mean gains, counting losses '
        'twice. Report the stability check as training sensitivity only. All '
        'candidate construction used these historical awards. No TT994 data. '
        'Transfer the resulting fixed policy once, including failed classes as '
        'unchanged responses, to TT994 prior for a historical generalization '
        'audit under TT1021. The comparison includes unmodified and pure '
        'delay controls for the same groups. No live scoring.',
        gate='Require >=96% agreement on untouched references, >=4 net saves '
        'with <=2 losses, no opening loss and beat delay on TT994 to advance. '
        'Otherwise stop this combination and summarize the evidence.'))


def shortlist(k,ids,p,paid):
    # Two independently defined motor representations. Keep the two strongest
    # distinct movements from each, preserving endpoints for the blend test.
    z = _read(T.path(k))
    assert ids.tolist()==z['ids']
    options = []
    def top(y):
        g,l,u = T.terms(y,paid)
        return np.lexsort((l,-u))
    phase = []
    if 'history' in z:
        y = np.hstack([t['legal'] for t in z['history']])
        bank = np.vstack([t['z'] for t in z['history']])
        for j in top(y):
            if any(np.linalg.norm(bank[j]-r)<.04 for r in phase):
                continue
            phase.append(bank[j])
            if len(phase)==2:
                break
    plane = top(np.array(p['legal'])[ids,1:])[:2]
    options += [dict(phase=u.tolist(),pose=None,weight=0.) for u in phase]
    options += [dict(phase=None,pose=int(j),weight=1.) for j in plane]
    options += [dict(phase=u.tolist(),pose=int(j),weight=.5) for u in phase for j in plane]
    return options


def pose(program,index):
    j,k = divmod(index,32)
    op = P.operator(program,P.PLANES[j])
    return P.emit(op,P.proposals()[k])[0]


def apply(program,original,choice):
    if choice is None:
        return original
    if choice['weight']==1.:
        return pose(program,choice['pose'])
    a = T.movement(original,program[0][0],choice['phase'])[0]
    if not choice['weight']:
        return a
    return .5*(a+pose(program,choice['pose']))


def players():
    labels = []
    for b in _read(P.R.PLAN)['jobs']:
        labels.extend([b['f']]*len(b['cases']))
    return np.array(labels)


def fit(judge,programs,k,p,launch):
    rng = np.random.default_rng(1032121226+k)
    ids = np.array([i for i,v in enumerate(programs) if T.group(v[0])==k],int)
    paid = judge.paid[ids].astype(bool)
    if (~paid).sum()<2:
        return dict(ids=ids.tolist(),selected=None)
    candidates = shortlist(k,ids,p,paid)
    results = []
    for i in ids:
        offers = np.stack([apply(programs[i],judge.prior[i],c) for c in candidates])
        phase = np.arange(32)/max(3.,programs[i][0][0])
        basis = np.cos(np.outer(phase,np.pi*np.arange(3)))*np.clip(1.4-phase,0.,1.)[:,None]
        noise = basis @ rng.normal(size=(2,3,5))*.023
        batch = offers[:,None]+np.concatenate([np.zeros((1,32,5)),noise,-noise])
        results.append(judge.score(i,batch.reshape(-1,32,5))[0].reshape(len(offers),5))
    y = np.array(results)
    gains,losses,reward = T.terms(y,paid)
    utility = np.stack([T.terms(y[keep],paid[keep])[2].mean(1)
                       for value in np.unique(launch[ids]) if (keep:=launch[ids]!=value).any()])
    worst = utility.min(0)
    valid = np.flatnonzero((gains[:,0]>=2)&(losses[:,0]==0)&(worst>0))
    selected = None if not len(valid) else int(max(valid,key=lambda j:(worst[j],reward[j].mean())))
    return dict(ids=ids.tolist(),paid=paid.tolist(),candidates=candidates,legal=y.tolist(),
                minimum=worst.tolist(),selected=selected)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    start = process_time()
    old = _read(P.ROOT/'summary.json')
    m = P.B.Y.motor('early')
    cal = P.dynamics(m)
    with np.load(P.R.TEST) as f:
        programs = [P.forecast(m,h,cal) for h in f['public']]
    launch = players()
    a = P.world()
    results,policy = [],[]
    with P.B.Y.course(a),P.B.S.C.NEAR.local.partner.enabled([]):
        judge = P.Referee(a)
        training = np.stack([judge.paid]*5,1)
        for k,name in enumerate(T.NAMES):
            z = fit(judge,programs,k,old,launch)
            j = z['selected']
            policy.append(None if j is None else z['candidates'][j])
            results.append(z)
            if j is not None:
                training[z['ids']] = np.array(z['legal'])[:,j,:]
            print(name,j,None if j is None else z['minimum'][j],round(process_time()-start,1),flush=True)
    _write(POLICY,dict(protocol=_hash(PLAN),policy=policy))
    gains,losses,_ = T.terms(training,judge.paid)
    print(gains,losses)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),policy=_hash(POLICY),
            results=results,saved=gains.tolist(),lost=losses.tolist(),cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
