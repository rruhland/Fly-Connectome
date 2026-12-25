"""CL994. One-step effect of the most recent flight lesson on matched launches."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time
from unittest.mock import patch

from . import last_flight as run, slip_history_score as parent, roll_gap_score as roll, separation
from .last_flight import ROOT,source,base,sim,trial,job,motor
from .slip_history_score import score,full,paired,load


def verify(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    records = []
    rows = iter(sim.play.read(run.path(g)))
    old = json.loads((source.ROOT/'results.json').read_text())['groups']
    refs = {(r['seed'],k):r for k,v in old.items() for r in v}
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    mech = 'alternate' if job.run.alternate(g) else 'original'
    forward = score.audit.prior.verify

    def short(*args):
        with patch.object(sim.motor.long_offer,'LAST',59):
            return forward(*args)

    with (source.guard(),patch.multiple(job,STATE=trial.prior.STATE,bind=lambda e,g,k:motor.policy(e,g,'retain')),
          patch.object(score.audit.prior,'verify',short),
          patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)),
          job.run.study.control.ceiling.original(motor.SCRIPT) as engine,
          subprocess.Popen(['node',str(score.audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for case,place,wrist,offset,batch,past,default in run.offers(g):
            key,level,angle,j = case
            seed = key['seed']
            entry = next(rows)
            a = batch['filter']
            last = dict(past[-1],lesson=dict(adjusted=None))
            cue = parent.predict([*past[:-1],last],a['edges'],'filter',default)
            assert entry['seed']==seed and cue.keys()==entry['cue'].keys()
            for k,v in cue.items():
                w = entry['cue'][k]
                assert v==w or isinstance(v,float) and abs(v-w)<1e-12
            est = entry['cue']['estimate']
            label = entry['source']
            assert label==run.match(batch,est)
            if label is not None:
                assert entry['new'] is None
                b = batch[label]
                counter = dict(refs[seed,label],role='omit',estimate=est,cue=entry['cue'])
            else:
                b = entry['new']
                with base.view(g,key,place,wrist,offset):
                    score.timing.timing(b,cost)
                    counter,_ = score.evaluate(b,(*case,est),'omit',engine,actuator,g)
                    roll.verify_roll(dict(b,role='retain'))
            actual = refs[seed,'filter']
            blocks = [paired.extract(r) for r in (a,b)]
            n = min(map(len,blocks))
            before = full.counts(refs[past[-1]['seed'],'filter'])
            fields = ('seed','group','offer','gate','write','level','angle','flex','sign','active',
                      'triple','contacts','longest','end','realized','estimate')
            records.append(dict(previous=before,lesson=past[-1]['lesson']['adjusted'],source=label,
                **{k:dict({f:r[f] for f in fields},window=paired.measure(v[:n],'measured') if n else None)
                   for k,r,v in zip(('keep','omit'),(actual,counter),blocks,strict=True)}))
    assert actuator.returncode==0 and next(rows,None) is None
    return records,process_time()-start


def grade(records):
    def section(items):
        sub = {k:[r[k] for r in items] for k in ('keep','omit')}
        scores = {k:dict(full.summary(v),tilt=mean(abs(r['realized']) for r in v)) for k,v in sub.items()}
        return dict(scores=scores,change=full.compare(*sub.values(),full.strongest(sum(sub.values(),[]))))
    a = [r for r in records if r['keep']['offer'] in (7,11)]
    b = [r for r in records if r['keep']['offer'] not in (7,11)]
    assert len(a)==8 and len(b)==16
    subsets = dict(all=section(records),first=section(a),later=section(b))
    for key,items in [('first',a),('all',records)]:
        for label,test in [('zero',lambda v:v['active']==0),('one',lambda v:v['active']==1),
                           ('pair',lambda v:v['pair'])]:
            match = [r for r in items if test(r['previous'])]
            if match:
                subsets[key+'_'+label] = section(match)
    motion = {k:paired.totals([r[k]['window'] for r in records if r[k]['window']]) for k in ('keep','omit')}
    checks = {}
    for part,target in [('first_zero',2),('later',1)]:
        diff = subsets[part]['change']
        checks[part] = diff['pair']['net']>=target and diff['active']['drop_best']>0
    misses = {k:[r[k]['seed'] for r in records if r[k]['gate'] is None] for k in motion}
    early = {k:[r[k]['seed'] for r in records if r[k]['write'] is not None and r[k]['write']<0] for k in motion}
    return dict(parts=subsets,motion=motion,misses=misses,early=early,checks=checks)


def framing():
    result = {}
    for r in sim.play.read(source.path(3)):
        if r['seed']!=99283:
            continue
        marks = [d for d in r['detections'] if d['gate']['stamp']<0]
        gaps = [abs(d['ball'][0]-d['face'][0])/d['face'][2] for d in marks]
        result[r['role']] = dict(n=len(gaps),low=min(gaps),high=max(gaps),
                                  locked=any(d['gate']['continuity'] for d in marks))
    return result


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',*[run.path(g) for g in range(4)],
             *[Path(m.__file__) for m in (run,parent,source,roll,paired,score,full,separation)]}
    load(source.ROOT/'results.json',files)
    with ProcessPoolExecutor(4) as pool:
        data,cpu = zip(*pool.map(verify,range(4)))
    records = sum(data,[])
    result = grade(records)
    result.update(records=records,framing=framing(),cpu=sum(cpu)+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['misses'],result['early'],result['cpu'],result['framing'])
    for k,v in result['parts'].items():
        print(k,[(r['n'],r['pair'],r['triple'],r['all_active'],round(r['tilt'],2)) for r in v['scores'].values()])


if __name__=='__main__':
    main()
