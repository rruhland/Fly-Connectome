"""CL801. Before-release optical estimates with independent evaluator comparisons."""
from hashlib import sha256
import json
from statistics import mean, median
from time import process_time
from unittest.mock import patch
from . import gravity_memory as study, unseen_mount_score as panel_score

old,sim,audit=study.old,study.sim,panel_score.audit
KEYS=('flight','pooled','previous','frozen','wrong','known','image','level')


def update(trace,memory):
    state=study.Flight(memory)
    for t in trace:
        state.observe(t['obs'])
    return json.loads(json.dumps(state.save(),allow_nan=False))


def sequence(group,engine,replay):
    memory=[0.,0.]
    pooled=[0.,0.]
    frozen=[0.,0.]
    previous=None
    rows=[]
    grade=[]
    waits=[]
    path=study.path(group)
    with study.optics(group):
        for r,(key,level,angle,j) in zip(sim.play.read(path),study.cases(group),strict=True):
            assert all(r[k]==v for k,v in key.items()) and r['role']=='plain'
            assert (r['angle'],r['level'],r['offer'])==(angle,level,j)
            with study.panel.mount(angle,level):
                audit.verify(r,study.panel.base.exchange(engine,None))
            updated=update(r['trace'],memory)
            if level is None:
                waits.append(dict(seed=r['seed'],allowed=any(x['started'] for x in r['trace']),
                                  wrote=any(any(x['issued']) for x in r['trace']),unchanged=updated==memory))
                continue
            visual=old.stationary(r,replay)
            guess=lambda m:old.Vertical(m).read(visual)
            estimates=dict(flight=guess(memory),pooled=guess(pooled),previous=previous,frozen=guess(frozen),
                           image=visual,level=0.,known=None if visual is None else visual+study.ROLLS[group])
            rows.append(dict(seed=r['seed'],group=group,angle=angle,j=j,visual=visual,estimates=estimates,
                             before=memory,after=updated,learned=memory!=updated,
                             repeat=bool(j and angle==rows[-1]['angle'])))
            if not j:
                frozen=updated
            _,pooled=old.observe(r['trace'],visual,pooled,None)
            memory=updated
            previous=guess(memory)
            grade.append(panel_score.metrics(r))
    return rows,waits,grade


def summarize(rows):
    def metric(k):
        vals=[r['estimates'][k] for r in rows]
        errors=[abs((v or 0.)-r['angle']) for r,v in zip(rows,vals,strict=True)]
        return dict(available=sum(v is not None for v in vals),mean=mean(errors),median=median(errors),
                    within=sum(e<=1 for e in errors),worst=max(errors))
    return dict(n=len(rows),updates=sum(r['learned'] for r in rows),**{k:metric(k) for k in KEYS})


def report():
    rows,waits,grades=[],[],[]
    hashes={}
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(study.panel.base.SCRIPT) as engine, \
            sim.play.engine('settling_cross') as replay:
        for group in range(4):
            path=study.path(group)
            hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
            a,b,c=sequence(group,engine,replay)
            rows.extend(a)
            waits.extend(b)
            grades.extend(c)
    for r in rows:
        other=rows[(r['group']^1)*7+r['j']]
        assert other['group']!=r['group'] and other['j']==r['j']
        r['estimates']['wrong']=old.Vertical(other['before']).read(r['visual'])
    later=[r for r in rows if r['j']]
    scores=dict(all=summarize(rows),initial=summarize([r for r in rows if not r['j']]),later=summarize(later))
    for field,values in [('group',range(4)),('angle',[-2.5,0.,2.5]),('repeat',[True,False])]:
        for v in values:
            scores[field+str(v)]=summarize([r for r in later if r[field]==v])
    s=scores['later']
    a=s['flight']
    passed=(a['mean']<=.5*s['level']['mean'] and a['within']>=18 and a['mean']<min(s[k]['mean'] for k in ('wrong','previous'))
            and all(scores['group'+str(j)]['flight']['mean']<=scores['group'+str(j)]['level']['mean'] for j in range(4)))
    return dict(scores=scores,passed=passed,rows=rows,waits=waits,hashes=hashes,
                behavior=panel_score.summary(grades),grades=grades)


if __name__=='__main__':
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    d=report()
    (study.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    for k,s in d['scores'].items():
        print(k,s['n'],s['updates'],*(round(s[m]['mean'],2) for m in KEYS),s['flight']['within'])
    print('Advance',d['passed'],'CPU',process_time()-start)
