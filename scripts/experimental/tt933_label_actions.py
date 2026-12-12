"""Tie filtered memory decisions to actual native action and reward records."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt932_learning_history as K
from .tt4_transfer_trial import _read,_write,_hash

E,H,T = K.E,K.H,K.T
ROOT = Path('artifacts/tt933_label_actions')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(K.PLAN)
    s = _read(K.ROOT/'summary.json')
    assert s['states'][-1]['labels']==[220,8742]
    files = [Path(__file__),K.PLAN,K.ROOT/'summary.json',Path(K.__file__)]
    p['pins'].update(_read(H.PLAN)['pins'])
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(method='After TT932, for all five carry vs cold first '
        'changes in TT905 first half, reconstruct full active command '
        'sequences for each filtered history. Start from the factual '
        'carry history, never the counterfactual outcomes. Compare with '
        'both executed trajectories, including each branch own optical '
        'and body readings after divergence. Attribute the movement only '
        'if it reproduces exactly one sequence through active control. '
        'Verify native credits and sensor agreement up to first change. '
        'This is post-hoc local attribution, not scoring a filtered policy.',
        gate='Report all five decisions, any unassigned actions, and '
        'whether removing each label class separately reverses at least '
        'one observed win to an observed loss. Do not sum across games '
        'to predict counterfactual streak totals.')
    _write(PLAN,p)


def match(pt,k,motor,memory):
    w = pt['windows'][k]
    step = E.M.Select(motor,memory)
    prev = np.array(w['pre'][-1]['q'])
    for j,v in enumerate(w['ticks']):
        q = np.array(v['q'])
        u = step.step(j,v['x'],q,prev,np.array(v['ref']),motor.limits)
        if u.tolist()!=pt['actions'][w['t']+j]:
            return j
        prev = q
    return None


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    s = _read(K.ROOT/'summary.json')
    targets = {(v['i'],v['j'],v['k']):v for v in s['changes']}
    now = process_time()
    heads = {r:T.Clock(r) for r in K.ROLES}
    rows = []
    with H.context(),E.context('carry'):
        motor = E.motor('carry')
        for n,paths in K.source():
            for i,f in enumerate(paths):
                g = _read(f)
                for v in g['trace']:
                    j,k = v['j'],v['k']
                    if n==905 and (i,j,k) in targets:
                        c = targets[i,j,k]
                        cold = E.load('cold',i)[1]
                        assert all(c[key]==value for key,value in H.A.first(g,cold).items()) and c['matched']
                        points = [q['points'][j] for q in (g,cold)]
                        for pt,legal in zip(points,c['legal'],strict=True):
                            assert E.Q.rally_outcomes(pt['events'])[k]['reward']==float(legal)
                        pool = g['start']['lessons'].copy()
                        for pt in g['points'][:j]+[points[0]]:
                            for obs in (pt['credit'][:k] if pt is points[0] else pt['credit']):
                                route = (obs['eligibility'] or {}).get('route')
                                if route:
                                    pool.append([route['key'],int(route['use']),int(obs['legal'])])
                        records = {}
                        for r,head in heads.items():
                            prior = pool
                            offset = len(_read(H.PLAN)['start']['lessons'])
                            if r=='cold':
                                prior = pool[offset:]
                            if r=='locked':
                                prior = pool[:offset]
                            state = dict(head.state(),lessons=[q for q in prior if K.retain(r,q[2])])
                            mem = E.memory('carry',state)
                            assert mem.predict(v['clock']['x'])[0]==c['pred'][r]
                            result = [match(pt,k,motor,mem) for pt in points]
                            idx = result.index(None) if result.count(None)==1 else None
                            records[r] = dict(branch=idx,first_difference=result,
                                paid=None if idx is None else c['legal'][idx])
                        print(i,k,{r:a['branch'] for r,a in records.items()},flush=True)
                        assert records['carry']['branch']==0
                        rows.append(dict(change=c,records=records))
                    if v['clock']:
                        for role,m in heads.items():
                            if role==('locked' if n==905 else 'cold'):
                                continue
                            m.update(v['clock']['x'],v['clock']['target'],v['legal'])
    assert len(rows)==len(targets)==5
    lost = {r:[q['change']['i'] for q in rows if q['change']['legal'][0] and
           q['records'][r]['paid'] is False] for r in K.ROLES}
    both = bool(lost['positive'] and lost['negative'])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,lost=lost,both=both,cpu=process_time()-now))
    print(lost,both)


if __name__=='__main__':
    globals()[sys.argv[1]]()
