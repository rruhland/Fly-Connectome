"""Restore earlier competence records without changing the TT823 learning rule."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt825_wing_retention as V, tt824_skill_credit as A
from .tt4_transfer_trial import _read,_write,_hash

M,W = V.M,V.W
ROOT = Path('artifacts/tt826_prior_recall')
PLAN = ROOT/'protocol.json'
ROLES = ('recent','lifetime','locked','wins','mistakes')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (M,V,W,A)]
    files += [Path(__file__),V.PLAN,A.PLAN,M.PLAN,A.ROOT/'summary.json']
    inputs = []
    for name in V.NAMES:
        group = []
        for i in range(24):
            f,g = V.R.source(name,i)
            files.append(f)
            group.append(str(f))
        inputs.append(group)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        sources=inputs,method='TT823 only gave competence credit to the 11 TT817 left '
        'attempts. Retrospective test of giving identical public credit for prior '
        'experience. For each held 24-start roster, use original TT806/811 arms on '
        'the other three, all earlier left cues and actual labels, then TT817 receipts '
        'and all 27 TT824 practice choices with selected feedback only. Grade held '
        'TT825 old receipts separately at the beginning and end. Never feed held '
        'outcomes back. Same immutable motor and TT823 priors, kernel, thresholds '
        'and updates. Locked learns nothing after old plus TT817 block. Wins and '
        'mistakes only restrict the entire stream including training. TT822 studies '
        'and early TT825 cases seen. Historical fold analysis. No trajectory claims.',
        gate='Require lifetime recall to lose <=1 old win, no opening lost, held '
        'total at least old movement and greater than recent-only, and retain >=20 '
        'of 27 in new practice in every fold. For two-sided evidence require more '
        'pooled old plus practice wins than both one-sided. No tuning.'))


def earlier(group):
    bank = []
    for f in group:
        for p in _read(Path(f))['points']:
            for w,c in zip(p['windows'],p['credit'],strict=True):
                x = w['ticks'][0]['x']
                if W.cue(x):
                    bank.append([W.key(x).tolist(),0,int(c['legal'])])
    return bank


def practice(role,bank,prior,new):
    def allow(y):
        return not (role=='wins' and not y or role=='mistakes' and y)
    selected = prior if role=='recent' else bank+prior
    state = dict(_read(M.PLAN)['start'],lessons=[v for v in selected if allow(v[2])])
    mem = M.Memory('carry',state)
    trace = []
    for v in new:
        r = mem.choose(np.array(v['key']))
        paid = v['pair'][int(r['use'])]
        if allow(paid) and role!='locked':
            mem.update(dict(route=r,clock=None),paid)
        trace.append(dict(use=r['use'],paid=paid))
    return state,mem.state(),trace


def draft():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    data = [earlier(group) for group in p['sources']]
    prior = _read(M.PLAN)['lessons']
    new = _read(A.ROOT/'summary.json')['rows']
    folds = []
    for j,group in enumerate(data):
        bank = sum(data[:j]+data[j+1:],[])
        held = [v for v in sum(_read(V.PLAN)['jobs'],[]) if v['parent']//24==j]
        keys = []
        for c in held:
            x = _read(Path(c['file']))['points'][c['j']]['windows'][c['leg']]['ticks'][0]['x']
            key = W.key(x)
            assert not any(key.tolist()==r[0] for r in bank+prior)
            assert not any(key.tolist()==r['key'] for r in new)
            keys.append(key)
        roles = {}
        for role in ROLES:
            s,t,trace = practice(role,bank,prior,new)
            pred = [[M.Memory('carry',state).choose(k)['use'] for k in keys] for state in (s,t)]
            roles[role] = dict(size=[len(v['lessons']) for v in (s,t)],prediction=pred,
                               trace=trace,practice=sum(v['paid'] for v in trace))
        folds.append(dict(panel=V.NAMES[j],held=[v['idx'] for v in held],roles=roles))
    print([[q['practice'] for q in r['roles'].values()] for r in folds])
    _write(ROOT/'decisions.json',dict(protocol=_hash(PLAN),folds=folds))


def report():
    f = ROOT/'decisions.json'
    d = _read(f)
    assert d['protocol']==_hash(PLAN)
    results = {}
    src = V.ROOT/'summary.json'
    z = _read(src)
    assert z['protocol']==_hash(V.PLAN)
    for role in ROLES:
        rows,practice = [],[]
        for fold in d['folds']:
            t = fold['roles'][role]
            practice.append(t['practice'])
            for i,b,a in zip(fold['held'],*t['prediction'],strict=True):
                v = z['rows'][i]
                assert v['idx']==i
                rows.append(dict(idx=i,legal=[v['paid'],v['legal'][b],v['legal'][a]],first=v['first']))
        assert sorted(r['idx'] for r in rows)==list(range(len(z['rows'])))
        s = W.stats(rows)
        results[role] = dict(**s,practice=practice,combined=sum(practice)+s['legal'][2],
            opening=sum(r['first'] and r['legal'][0] and not r['legal'][2] for r in rows))
    a = results['lifetime']
    y = a['legal'][2]
    ok = (y>=a['legal'][0] and a['loss'][2]<=1 and not a['opening'] and
          y>results['recent']['legal'][2] and min(a['practice'])>=20)
    credit = a['combined']>max(results[k]['combined'] for k in ('wins','mistakes'))
    print(results,ok,credit)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),decisions=_hash(f),source=_hash(src),
        results=results,advance=ok,credit=credit))


if __name__=='__main__':
    globals()[sys.argv[1]]()
