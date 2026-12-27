"""CL1823. Reissue separate movements on optical histories of earlier players."""
from pathlib import Path
import json

import numpy as np

from . import load_play as study, load_play_score as check
from .time_sense_fit import ROOT,FIT,policy,sample,features,inputs,engine,data,cpu,pins,common,fit

ROLES = ('landing','full','restricted','erase','frozen')


def desk(files):
    constants = study.old.archive.sim.constants()
    for g in range(4):
        source = study.ROOT/f'check-{g}.json.gz'
        cases = engine.read(source)
        assert pins(list(map(Path,cases['pins'])))==cases['pins']
        files.add(source)
        for ref in cases['rows']:
            i = ref['i']
            for k in ('signed','delay'):
                source = study.path(i,k)
                files.add(source)
                r, = engine.read(source)
                with study.config(i,k) as mode:
                    p = study.old.mechanics(i,r,constants)
                    e = engine.example(i,r,p,mode)
                e.update(x0=fit.baseline(e),state=study.old.audit.initial(r)['table'],
                         panel=k,ref=ref[k])
                yield features(e)


def measure(e,w,play,sim):
    p, = e['p']
    x = policy.values(e['landing'],e['trend'],w)
    u,q = [],[]
    for selection,name in [(x[:-1],'carry'),(x[-1:],'fixed')]:
        sent,actual = play(p,e,selection,np.repeat(e['state'][None],len(selection),axis=0),learning=name)
        u.append(sent)
        q.append(actual)
    u,q = np.concatenate(u),np.concatenate(q)
    common.validate(e,u)
    n,h = common.grade(sim,e,u)
    if 'ref' in e:
        np.testing.assert_array_equal(u[0],e['tape'])
        np.testing.assert_array_equal(n[:,0],e['ref']['phases'])
        np.testing.assert_array_equal(h[:,0],e['ref']['high_phases'])
    H = sim(p,u,e['setup'])
    heights = data.motor.heights(H,e['deadline'])
    if e['r']['start'] is not None:
        cost,turns,issued,tail = common.base.motion.motion(e,q,u)
    else:
        assert not (u!=u[:1]).any()
        cost,turns,issued,tail = np.zeros((4,len(w)))
    row = dict(panel=e['panel'],phases=n,high_phases=h)
    for j,name in enumerate(ROLES):
        changed = np.flatnonzero((u[j]!=u[0]).any(1))
        row[name] = dict(n=int(n[6,j]),high=int(h[6,j]),floor=int(min(n[:,j])),strong=int(min(h[:,j])),
                         rises=int(heights[j]),rapid=int(turns[j]),command=int(issued[j]),cost=float(cost[j]),
                         tail=float(tail[j]),first=int(changed[0]) if len(changed) else None)
    return row


def summarize(rows):
    out = {}
    for k in ROLES:
        a = [r[k] for r in rows]
        counts = np.array([v['n'] for v in a])
        stats = {m:sum(t[m] for t in a) for m in ('n','high','floor','strong','rises','rapid','command','cost')}
        stats.update(depth=[int((counts>=t).sum()) for t in (1,2,3,4,8)],
                     changes=sum(t['first'] is not None for t in a),longest=int(max(counts)),vs={})
        for mode in ROLES:
            other = np.array([r[mode]['n'] for r in rows])
            d = counts-other
            stats['vs'][mode] = dict(gain=int(d.clip(min=0).sum()),loss=-int(d.clip(max=0).sum()),
                                     displaced=int(((counts==0)&(other>0)).sum()),omit=int(d.sum()-max(d)))
        out[k] = stats
    return out


def evaluate(stats,k):
    return all(s[k]['n']>=s['landing']['n'] and not s[k]['vs']['landing']['displaced'] and
               (s[k]['n']>s['landing']['n'] or s[k]['rapid']<s['landing']['rapid'])
               for s in [stats['desk'],stats['broad']])


def weights():
    book = json.loads(FIT.read_bytes())
    assert pins(list(map(Path,book['pins'])))==book['pins']
    w = np.asarray(book['full']['w'])
    return np.stack([w*0,w,book['restricted']['w'],policy.erase(w),w])


def main():
    files = inputs()|{FIT,Path(__file__),Path(study.__file__),Path(check.__file__)}
    w = weights()
    with engine.runtime() as (play,sim):
        rows = [measure(e,w,play,sim) for panel in (1770,1787) for e in sample(panel,files,play,sim)]
        assert len(rows)==64
        rows.extend(measure(e,w,play,sim) for e in desk(files))
    assert len(rows)==96
    stats = {k:summarize([r for r in rows if r['panel']==k]) for k in (1770,1787,'signed','delay')}
    stats.update(broad=summarize(rows[:64]),desk=summarize(rows[64:]))
    passes = {k:evaluate(stats,k) for k in ROLES[1:]}
    cost = cpu()+json.loads(FIT.read_bytes())['cpu']
    check.base.write(ROOT/'results.json.gz',dict(stats=stats,rows=rows,passes=passes,pins=pins(files),cpu=cost))


if __name__=='__main__':
    main()
