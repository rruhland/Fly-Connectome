"""Learn how visible outgoing shots affect the next award, then test on matched branches."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt797_setup_hazard as E, tt830_low_sighting as L
from .tt4_transfer_trial import _read,_write,_hash

B = E.B
ROOT = Path('artifacts/tt852_reply_memory')
PLAN = ROOT/'protocol.json'
ROLES = ('setup','depth','wins','faults','both')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(E.__file__),Path(B.__file__),Path(B.H.credit.__file__),
             L.PLAN,B.PLAN,B.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Learn TT830 empirical next legal probability conditioned on '
        'the previous public outbound flight. Beta shrinkage by 5 global '
        'examples. Only consecutive awarded arm attempts within point. '
        'Test on older TT582 archives of 32 paired immediate returns, four '
        'matched reactive opponent seeds per pair. Evaluate actual native '
        'next payment with TT553 and nominal TT749 rolling grades averaged '
        'over starting posture. Compare TT664 last depth minus width, TT797 '
        'earlier projected depth, one-sided kernel evidence. TT749 prior '
        'results seen. Score from outbound images only. Missing views tie. '
        'No claim about issuing that action or native TT848, for which '
        'these are different motors. Historical analysis.',
        gate='For a new matched controller test require ordering by both '
        'to yield at least 8 net native and 8 nominal gains vs choosing '
        'opposite with positive sign on both widths and more positive '
        'than negative roots for each. Require >= best of depth, setup '
        'and one-sided on sum across these two assessments. If not, '
        'stop learning this placement value function.'))


def optical(packets):
    for t,x in packets:
        if x is None:
            continue
        if x[4]>.85 and x[1]>0:
            break
        if -.55<=x[1]<=-.2 and x[4]>.85 and x[2]>.78:
            end = E.V.target([(t,x)])
            net = x[2]-(x[5]+4.905*x[1]/x[4])*x[1]/x[4]
            return np.array([end[1],abs(end[0]),net,abs(x[3]),x[4]])/[.24,.22,.20,.75,.72]


def train():
    samples,paid = [],[]
    for group in _read(L.PLAN)['sources']:
        for f in group:
            for p in _read(Path(f))['points']:
                outcomes = E.rally_outcomes(p['events'])
                for k,w in enumerate(p['windows'][:-1]):
                    assert outcomes[k]['legal'] and outcomes[k]['powered']
                    x = optical(w.get('outgoing',[]))
                    if x is not None:
                        samples.append(x)
                        paid.append(outcomes[k+1]['legal'])
    return np.stack(samples),np.array(paid)


def scores(model,x):
    a,y = model
    r = float(y.mean())
    w = np.exp(-.5*((a-x)**2).sum(1))
    good,bad = float(sum(w[y])),float(sum(w[~y]))
    return [x[0]*.24,good,-bad,(good+5*r)/(good+bad+5)]


def pairs(model):
    z = _read(B.ROOT/'summary.json')
    for r,g in zip(z['rows'],z['grades'],strict=True):
        branch = []
        for mode in B.S.MODES:
            v = _read(B.S.PAIRS/f"branch-{r['i']:02}-{mode}-{r['j']}.json.gz")
            s = B.extract(v)
            x = optical((a['t'],a['x']) for a in v['public_suffix'])
            branch.append((s['setup'],s['paid'],None if x is None else scores(model,x)))
        branch.sort()
        assert [v[0] for v in branch]==r['setup'] and [v[1] for v in branch]==r['stock']
        diff = [1]+(np.sign(np.subtract(branch[1][2],branch[0][2])).astype(int).tolist()
                    if all(v[2] is not None for v in branch) else [0]*4)
        grade = np.array(g)[:,:,1].mean(1)
        yield dict(r,direction=diff,values=[v[2] for v in branch],rolling=grade.tolist())


def stats(rows):
    order = np.array([r['direction'] for r in rows])
    out = {}
    for k in ('stock','rolling'):
        delta = np.diff(np.array([r[k] for r in rows],float),axis=1)
        effect = delta*order
        root = effect.reshape(-1,4,len(ROLES)).sum(1)
        out[k] = dict(net=root.sum(0).tolist(),positive=(root>0).sum(0).tolist(),
                      negative=(root<0).sum(0).tolist())
    return out


def run():
    for f in (PLAN,B.PLAN,L.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    start = process_time()
    model = train()
    rows = list(pairs(model))
    assert len(rows)==128 and all(r['i']==i//4 for i,r in enumerate(rows))
    s = stats(rows)
    widths = {k:stats([v for v in rows if v['width']==k]) for k in ('compact','lateral')}
    both = np.array([v['net'] for v in s.values()]).sum(0)
    ok = bool(both[-1]>=max(both[:-1]) and all(v['net'][-1]>=8 and v['positive'][-1]>v['negative'][-1]
              for v in s.values()) and all(u['net'][-1]>0 for v in widths.values() for u in v.values()))
    n = sum(all(z is not None for z in r['values']) for r in rows)
    print(len(model[1]),sum(~model[1]),n,s,widths,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,stats=s,widths=widths,
        train=len(model[1]),faults=int(sum(~model[1])),complete=n,rows=rows,advance=ok,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
