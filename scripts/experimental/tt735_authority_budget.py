"""How much of the actual fault budget is even accessible to a paired-pulse teacher?"""
from pathlib import Path
from time import process_time
from multiprocessing import get_context
import sys
import numpy as np
from . import tt734_failure_budget as F, tt724_opening_lessons as L
from .tt4_transfer_trial import _read,_write,_hash

U,M,H = L.U,L.M,L.H
ROOT = Path('artifacts/tt735_authority_budget')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    H.check()
    U.check()
    src = F.ROOT/'summary.json'
    assert _read(src)['results']['combined']['long']['faults']==16
    files = [Path(__file__),src,F.PLAN,Path(F.__file__),Path(U.__file__),Path(U.R.__file__),U.PLAN,
             H.ROOT/'summary.json',M.F.MODEL,M.BANK,U.E.F.CPP]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='The TT734 broad subgroup was too large. Audit narrower long-or-rim subset on '
        'TT712 both historical fixed panels. At drive decision t>8.5 or offset>=.06. Same 49 '
        'TT720 practice variants on successes and faults. Report ordinary agreement, simulated '
        'availability by phase and rescue budget against all 48 real faults. This is retrospective. '
        'Earlier actions would have to learn to anticipate these risks before cue +10.',
        gate='If even hindsight over this family cannot repair 70% of all faults, reject it as '
        'a stand-alone route to the milestone. Count only actual faults with modeled baseline '
        'failure and at least one legal alternative. To warrant any partial practice require >=80% '
        'baseline agreement and >=10 incremental accessible rescues over the late phase alone.'))


def cases(name):
    rows,meta = H.collect(name)
    assert meta['files']==_read(H.ROOT/'summary.json')['results'][name]['files']
    games = {}
    for r in rows:
        c = r['case']
        f = c['origin']
        if f not in games:
            games[f] = _read(Path(f))
        pt = games[f]['points'][c['point']]
        g,_,_ = F.flags(pt['credit'][c['leg']]['eligibility']['context'])
        if g not in ('long','rim_other'):
            continue
        t = r['onset']
        assert L.digest_json(pt['actions'][:t+10])==r['prefix']
        yield dict(case=c,group=g,h=r['history'][:25],approach=pt['actions'][t:t+10])


def trial(r):
    start = process_time()
    h = r['h']
    stride,lo,hi = M.D.prior.limits()
    k = M.D.E.T.J.key(h[24]['x'],h[24]['q'],h[24]['ref'],h[23]['q'])
    d = U.actor.opt.predict(k[:6])[-50:].reshape(1,10,5)
    probes = U.probes()
    zero = np.zeros_like(probes[0])
    def grade(shift,changes):
        def command(j,*args):
            a = np.array(r['approach'][j])
            return np.r_[np.clip(a[:5]+shift[j],-.8,.8),a[5]]
        body = U.R.prepare(U.T.grader,h,(stride,lo,hi),command)
        return U.E.grade(U.T.grader,d+changes,U.actor.gain,*body,stride)
    initial = grade(zero,np.concatenate([zero[None],probes]))
    variants = np.stack([grade(a,np.stack([zero,a])) for a in probes])
    return dict(case=r['case'],group=r['group'],base=initial[0].tolist(),late=initial[1:].tolist(),
                early=variants[:,0].tolist(),both=variants[:,1].tolist(),cpu=process_time()-start)


def summary(rows):
    y = np.array([v['case']['paid'] for v in rows])
    b = np.array([r['base'][1] for r in rows],bool)
    z = np.array([[r[k] for k in ('late','early','both')] for r in rows])[:,:,:,1].astype(bool)
    available = z.any(2)&(~y&~b)[:,None]
    return dict(n=len(rows),faults=int(sum(~y)),correct=int(sum(b==y)),matched_faults=int(sum(~y&~b)),
                phases=available.sum(0).tolist(),union=int(sum(available.any(1))),
                wins_exposed=int(sum(y&b&~z.all((1,2)))))


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    source = {k:list(cases(k)) for k in ('practice','transfer')}
    U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=U.init) as pool:
        data = {k:pool.map(trial,v,chunksize=1) for k,v in source.items()}
    rows = sum(data.values(),[])
    out = {k:summary(v) for k,v in data.items()}
    for k in ('long','rim_other'):
        out[k] = summary([r for r in rows if r['group']==k])
    a = summary(rows)
    out.update(all=a,sufficient=a['union']>=.7*48,partial=a['correct']>=.8*a['n'] and
               a['union']>=a['phases'][0]+10,cpu=sum(r['cpu'] for r in rows))
    print(out)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=out,rows=data))


if __name__=='__main__':
    design() if sys.argv[1]=='design' else run()
