"""CL401. Measure motor authority before assigning credit across distinct launches."""
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from . import rate_population_trials as work,optical_servo_score as timing,intent_transfer as ref
from .rate_population_trials import ROOT,agent,old,cuts,digest,_read,_write

ROLES = ('keep','signed','benefit','constant','recent','reverse','sparse')


def cases(panel,files):
    lookup = {}
    cpu = branches = 0
    for slot in (2*panel,2*panel+1):
        path = ROOT/f'case-{slot}.json.gz'
        source = old.ROOT/f'case-{slot}.json.gz'
        files.update((path,source))
        data = _read(path)
        cpu += data['cpu']
        assert all(digest(k)==v for k,v in data['pins'].items())
        for row,v in zip(data['rows'],_read(source)['rows'],strict=True):
            key = row['id'],row['leg']
            assert key==(v['id'],v['leg']) and key not in lookup
            u = agent.proposals(np.asarray(v['u'][0]))
            np.testing.assert_array_equal(u,row['u'])
            assert abs(u).max()<=.8 and row['outcomes'][0]==v['outcomes'][0]
            branches += row['branches']
            out = row['outcomes']
            assert all(not o['stable'] or o['side'] for o in out)
            lookup[key] = dict(id=row['id'],leg=row['leg'],f=v['measurement']['values']['keep'],
                legal=[int(bool(o['side'])) for o in out],hit=[int(o['hit']) for o in out],
                stable=[int(o['stable']) for o in out])
    rows = []
    for _,p,requests in sorted(v for slot in (2*panel,2*panel+1) for v in cuts.points(slot,files)):
        for _,(leg,r) in requests.items():
            rows.append(lookup.pop((p['card']['id'],leg)))
    assert not lookup and len(rows)==(81,70)[panel]
    return rows,cpu,branches


def headroom(rows):
    y = np.array([r['legal'] for r in rows])
    stable = np.array([r['stable'] for r in rows])
    hit = np.array([r['hit'] for r in rows])
    def keys(mask):
        return [[r['id'],r['leg']] for r,b in zip(rows,mask,strict=True) if b]
    return dict(n=len(rows),fixed=y.sum(0).tolist(),stable=stable.sum(0).tolist(),
        gained=keys((y[:,0]==0)&y.any(1)),robust=keys((y[:,0]==0)&stable.any(1)),
        extra_contact=keys((hit[:,0]==0)&hit.any(1)),original_hit=int(hit[:,0].sum()),
        per_action=[dict(gained=int(((y[:,0]==0)&(v!=0)).sum()),
            lost=int(((y[:,0]!=0)&(v==0)).sum())) for v in y.T])


def practice(rows):
    rng = np.random.default_rng(401)
    memory,block,seen = [],[],set()
    for r in rows:
        if not r['leg']:
            assert r['id'] not in seen
            seen.add(r['id'])
            memory.extend(block)
            block = []
        f = np.asarray(r['f'])
        decisions = {}
        for k in ROLES:
            t = perf_counter_ns()
            idx = agent.choose(memory,f,k)
            if k=='signed':
                r['ns'] = perf_counter_ns()-t
            decisions[k] = idx
        r.update(actions=decisions,n=len(memory),selected=int(rng.integers(agent.COUNT)))
        block.append((f,r['legal'],r['selected']))


def summarize(rows):
    def aggregate(role):
        a = [r['actions'][role] for r in rows]
        def total(k):
            return sum(r[k][i] for r,i in zip(rows,a,strict=True))
        gain = [r['legal'][i]-r['legal'][0] for r,i in zip(rows,a,strict=True)]
        def affected(sign):
            return [[r['id'],r['leg']] for r,g in zip(rows,gain,strict=True) if g==sign]
        return dict(n=len(rows),legal=total('legal'),stable=total('stable'),hit=total('hit'),
                    gained=affected(1),lost=affected(-1),active=sum(bool(i) for i in a))
    return {k:aggregate(k) for k in ROLES}


def assess(groups):
    def good(k,g):
        a,b = g['all'][k],g['all']['keep']
        return (a['legal']>=b['legal']+2 and a['stable']>b['stable'] and
             g['later'][k]['legal']>g['later']['keep']['legal'] and len(g['opening'][k]['lost'])<=1)
    def total(k):
        return sum(g['all'][k]['legal'] for g in groups)
    return {k:all(good(k,g) for g in groups) and total(k)>max(total('constant'),total('recent'))
            for k in ('signed','benefit','sparse')}


def report():
    shared = ref.ROOT/'0/results.json'
    files = {Path(__file__),Path(work.__file__),Path(agent.__file__),Path(timing.__file__),shared}
    cohort = {r['id'] for r in _read(shared)['ceiling']['earlier']['rows'] if not any(r['legal'])}
    groups = []
    cpu = branches = 0
    for panel in (0,1):
        rows,c,n = cases(panel,files)
        cpu += c
        branches += n
        groups.append(dict(rows=rows,bounds=headroom(rows)))
    common = [r for r in groups[1]['rows'] if r['id'] in cohort and r['leg']==1]
    assert len(common)==7
    enough = min(len(g['bounds']['robust']) for g in groups)>=4
    if enough:
        for g in groups:
            rows = g['rows']
            practice(rows)
            g.update(all=summarize(rows),opening=summarize([r for r in rows if not r['leg']]),
                later=summarize([r for r in rows if r['leg']]))
    return dict(groups=groups,common=headroom(common),cpu=cpu,branches=branches,gate=enough,
        decision=assess(groups) if enough else None,
        latency=timing.latency([r['ns'] for g in groups for r in g['rows']]) if enough else None,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json.gz',d)
    for g in d['groups']:
        z = g['bounds']
        print(z['n'],z['fixed'],len(z['gained']),len(z['robust']),len(z['extra_contact']))
        if d['gate']:
            for k in ('all','opening','later'):
                print(k,[(a['legal'],a['stable'],len(a['gained']),len(a['lost'])) for a in g[k].values()])
    print(d['common']['robust'],d['common']['extra_contact'],d['decision'],d['latency'],d['cpu'],d['branches'])
