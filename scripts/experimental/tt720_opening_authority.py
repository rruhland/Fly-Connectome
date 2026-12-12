"""Compare movement authority at early and late clocks on TT719 opening faults."""
from pathlib import Path
from time import process_time
from multiprocessing import get_context
import sys

import numpy as np

from . import tt719_opening_reflex as O, tt670_joint_rehearsal as R
from .tt4_transfer_trial import _read,_write,_hash

T,M,E = O.T,O.M,O.T.E
ROOT = Path('artifacts/tt720_opening_authority')
PLAN = ROOT/'protocol.json'
SEED = 720237


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    O.check()
    src = O.ROOT/'pilot.json'
    a = _read(src)
    assert not a['advance'] and a['stats']['drive']==38
    files = [Path(__file__),Path(O.__file__),Path(R.__file__),Path(E.F.__file__),E.F.CPP,O.PLAN,
             src,M.F.MODEL,M.BANK,*[O.path(i) for i in range(48)]]
    assert a['files']==[_hash(O.path(i)) for i in range(48)]
    active = [i for i in range(48) if not _read(O.path(i))['base']['legal']]
    _write(PLAN,dict(active=active,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='All 48 historical TT719 public windows. Rehearse TT553 ten issued approach controls from '
        'the first cue and TT655 feedback finish at +10. For each of ten real drive misses, add the '
        'same sixteen signed joint-rate probes either to the first ten bounded commands or the last '
        'ten feedback drives. Four pulses of duration five and four sustained patterns, opposite pairs. '
        'For each direction also try the same drive adjustment in both phases. Base and late reading '
        'use the posture reached in practice. Compare against the given public body at +10 for baseline '
        'parity. Isolated TT670 physics. Frozen archived TT553 tape and cached camera. No selection in play.',
        gate='Require simulated unchanged label agreement on >=35/38 physical wins and >=7/10 physical '
        'faults with median error <10 mrad at handoff. Test early-only credit if at least three '
        'additional real misses have nominally legal early vs late-only options. Consider joint '
        'training if the combined family adds at least three over late alone. If late alone covers '
        '>=8 genuine misses prefer testing its best movements on the same native incoming. '
        'Hindsight includes only changed commands. Do not count a simulated baseline false positive '
        'as a repair.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    return p


def probes():
    rng = np.random.default_rng(SEED)
    noise = rng.choice([-1.,1.],(8,1,5))
    pulses = np.broadcast_to(noise,(8,10,5)).copy()
    pulses[:2,5:,:] = 0.
    pulses[2:4,:5,:] = 0.
    return .16*np.concatenate([pulses,-pulses])


def init():
    global actor
    T.init()
    actor = M.F.Policy()


def trial(item):
    i,active = item
    v = _read(O.path(i))
    _,pt = O.opening(i)
    h = v['history']
    stride,lo,hi = M.D.prior.limits()
    t = v['onset']
    commands = np.array(pt['actions'][t:t+10])
    q,prev,ref = np.array(h[24]['q']),np.array(h[23]['q']),np.array(h[24]['ref'])
    k = M.D.E.T.J.key(h[24]['x'],q,ref,prev)
    drive = actor.opt.predict(k[:6])[-50:].reshape(10,5)
    assert actor.act('optical',drive[0],q,prev,ref,(stride,lo,hi)).tolist()==v['base']['tape'][0]
    start = process_time()
    phases = probes() if active else np.empty((0,10,5))
    def score(body,changes):
        return E.grade(T.grader,drive[None,:,:]+changes,actor.gain,*body,stride)
    E.D.T.fast.load_state(T.grader,h,24)
    original = score((q,prev,ref),np.zeros((1,10,5)))[0]
    def approach(offset):
        def command(j,*args):
            return np.r_[np.clip(commands[j,:5]+offset[j],-.8,.8),commands[j,5]]
        return R.prepare(T.grader,h,(stride,lo,hi),command)
    simulated = approach(np.zeros((10,5)))
    baseline = score(simulated,np.concatenate([np.zeros((1,10,5)),phases]))
    rows = []
    for a in phases:
        body = approach(a)
        rows.append(score(body,np.stack([np.zeros_like(a),a])).tolist())
    return dict(i=i,arrival=v['case']['arrival'],paid=v['base']['legal'],observed=original.tolist(),
                rms=float(np.sqrt(np.mean((q[:5]-simulated[0][:5])**2))),base=baseline[0].tolist(),
                late=baseline[1:].tolist(),early_and_both=rows,cpu=process_time()-start)


def run():
    p = check()
    E.F.compiled()
    with get_context('fork').Pool(4,initializer=init) as workers:
        data = workers.map(trial,[(i,i in p['active']) for i in range(48)],chunksize=1)
    paid = np.array([r['paid'] for r in data])
    sim = np.array([r['base'][1] for r in data],bool)
    earlier = np.array([r['observed'][1] for r in data],bool)
    active = [r for r in data if not r['paid']]
    y = np.stack([np.c_[np.array(r['late'])[:,1],np.array(r['early_and_both'])[:,:,1]] for r in active])
    coverage = y.any(1)&~sim[~paid,None]
    n = coverage.sum(0).tolist()
    union = int(sum(coverage.any(1)))
    rms = float(np.median([v['rms'] for v in data]))
    tp,tn = int(sum(sim&paid)),int(sum(~sim&~paid))
    ok = tp>=35 and tn>=7 and rms<.01
    summary = dict(prior=[int(sum(earlier&paid)),int(sum(~earlier&~paid))],approach=[tp,tn],
                  rms=rms,coverage=n,union=union,valid=ok,late=ok and n[0]>=8,
                  early=ok and n[1]>=n[0]+3,joint=ok and union>=n[0]+3,cpu=sum(v['cpu'] for v in data))
    print(summary)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),summary=summary,rows=data))


if __name__=='__main__':
    design() if sys.argv[1]=='design' else run()
