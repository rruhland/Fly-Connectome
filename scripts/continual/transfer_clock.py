"""CL792. Evaluator-only crossed lesson assignment on fixed, unmodified contacts."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from time import process_time
from . import repeated_ball as source, ball_replication as target

ROOT=Path('artifacts/cl792_transfer_clock')
KEYS=('zero','actual','sign','same','camera_actuator','camera_blade','blade_actuator',
      'wrong','wrong_camera_actuator','wrong_camera_blade','wrong_blade_actuator')
STUDIES=KEYS+('across',)


def read(panel,mode,group):
    path=panel.path(mode,group)
    assert sha256(path.read_bytes()).hexdigest()==json.loads((panel.ROOT/'results.json').read_text())['hashes'][str(path)]
    return source.sim.play.read(path)


def donors():
    out={}
    for i in range(4):
        for r in read(source,'plain',i):
            t=r['trace'][-1]
            if t['lesson']:
                out.setdefault((i,r['level']),dict(seed=r['seed'],delta=t['lesson']['delta'],
                         mode=r['mode'],swap=r['swap'],flex=r['flex'],level=r['level']))
    assert len(out)==8
    return out


def evaluate(r,a,prior,group,bank):
    assert all(r[k]==a[k] for k in ('level','mode','swap','flex','seed','offer'))
    raw=r['trace'][-1]['opening']
    assert raw==a['trace'][-1]['initial']
    row=dict(seed=r['seed'],group=group,offer=r['offer'],mode=r['mode'],level=r['level'],
             opening=bool(raw),contact=len(r['contacts'])>=2)
    if not raw or len(r['contacts'])<2:
        return row
    actual=a['trace'][-1]['opening']['time']-raw['time']
    sign=0. if not prior else (1. if prior>0 else -1.)/30
    same,other=r['level'],(.70 if r['level']==.84 else .84)
    changes=[0.,actual,sign]
    for level in (same,other):
        for offset in range(4):
            donor=bank[group%4^offset,level]
            assert bool(offset&1)==(donor['swap']!=r['swap'])
            assert bool(offset&2)==(donor['flex']!=r['flex'])
            assert (offset in (1,2))==(donor['mode']!=r['mode'])
            changes.append(donor['delta'])
    baseline=raw['time']-.5-r['contacts'][1]['time']
    errors={k:1000*(baseline+delta) for k,delta in zip(KEYS,changes,strict=True)}
    score={k:abs(v) for k,v in errors.items()}
    score['across']=mean(score[k] for k in KEYS[4:7])
    return dict(row,score=score,errors=errors,prior=prior,applied=actual)


def summarize(rows):
    g=[r for r in rows if r['opening'] and r['contact']]
    return dict(n=len(rows),eligible=len(g),missing_open=sum(not r['opening'] for r in rows),
                missing_contact=sum(not r['contact'] for r in rows),
                **{k:dict(mean=mean(r['score'][k] for r in g),median=median(r['score'][k] for r in g),
                     worst=max(r['score'][k] for r in g),
                     late=sum(r['errors'][k]>0 for r in g) if k!='across' else None) for k in STUDIES})


def report():
    bank=donors()
    rows=[]
    for group in range(8):
        prior=None
        for r,a in zip(read(target,'plain',group),read(target,'carry',group),strict=True):
            rows.append(evaluate(r,a,prior,group,bank))
            prior=a['memory']
    assert len({r['seed'] for r in rows})==72
    subset=lambda f:summarize([x for x in rows if f(x)])
    scores=dict(all=summarize(rows),low=subset(lambda r:r['level']==.70),high=subset(lambda r:r['level']==.84),
                roll=subset(lambda r:r['mode']=='roll'),slow=subset(lambda r:r['mode']=='slow'),
                repeats=subset(lambda r:r['offer']%3!=0),surprise=subset(lambda r:r['offer'] in (3,6)),
                initial=subset(lambda r:r['offer']==0))
    for j in range(4):
        scores['rig'+str(j)]=subset(lambda r:r['group']%4==j)
    def gain(s):
        return s['zero']['mean']-s['across']['mean']
    trim=min(gain(subset(lambda r:r['group']!=j)) for j in range(8))
    s=scores['all']
    passed=(s['across']['mean']<=.8*s['zero']['mean'] and s['across']['mean']<s['wrong']['mean']
            and all(gain(scores[k])>0 for k in ['roll','slow','low','high']) and trim>0)
    return dict(passed=passed,trim=trim,scores=scores,donors=list(bank.values()),rows=rows)


if __name__=='__main__':
    start=process_time()
    d=report()
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    for k,s in d['scores'].items():
        print(k,s['eligible'],*(round(s[z]['mean'],2) for z in ['zero','actual','sign','same','across','wrong']))
    print('Passed',d['passed'],'CPU',process_time()-start)
