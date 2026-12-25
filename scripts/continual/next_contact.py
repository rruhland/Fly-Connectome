"""CL1017. Diagnose contact timing only in the evaluator."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import process_time

from .release_stage import first,fresh,score,load
from .camera_carry_score import full

ROOT = Path('artifacts/cl1017_next_contact')


def describe(r):
    def cause(j):
        if j>=len(r['contacts']):
            return 'missing'
        speed,rise,_,_ = r['contacts'][j]
        assert r['active'][j]==(speed>50 and rise>=45)
        if speed<0:
            return 'down'
        if speed<=50:
            return 'slow'
        return 'low' if rise<45 else 'active'
    second,third = cause(1),cause(2)
    stage = ('start' if r['gate'] is None else 'second_'+second if second!='active'
             else 'third_'+third if third!='active' else 'pair')
    assert (stage=='pair')==bool(full.counts(r)['pair'])
    return dict(seed=r['seed'],level=r['level'],stage=stage,third=third,second=second,
                tilt=abs(r['recovery']['blade']['tilt']),
                height=r['contacts'][1][1] if len(r['contacts'])>1 else None,
                radius=r['contacts'][2][2] if len(r['contacts'])>2 else None,
                speed=r['contacts'][2][0] if len(r['contacts'])>2 else None,
                error=r['predictions_ms'][2] if len(r['predictions_ms'])>2 else None)


def summarize(rows):
    def describe_subset(group):
        def values(k):
            return [r[k] for r in group if r[k] is not None]
        return dict(n=len(group),third=dict(Counter(r['third'] for r in group)),
                    active_second=sum(r['second']=='active' for r in group),
                    levels=dict(Counter(str(r['level']) for r in group)),
                    median={k:median(values(k)) if values(k) else None
                            for k in ('height','radius','tilt','speed','error')},
                    forecasts=len(values('error')),late=sum(v>0 for v in values('error')))
    failures = [r for r in rows if r['stage'] not in ('start','pair')]
    down = [r for r in failures if r['third']=='down']
    return dict(stages=dict(Counter(r['stage'] for r in rows)),failures=describe_subset(failures),
                down=describe_subset(down),pairs=describe_subset([r for r in rows if r['stage']=='pair']),
                timing=bool(failures) and 2*len(down)>=len(failures))


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(full.__file__)}
    data = {}
    for panel in (first,fresh):
        old = load(panel.ROOT/'results.json',files)
        files.update(map(Path,old['pins']))
        data[panel.ROOT.name] = list(map(describe,old['groups']['nearest']))
    panels = {k:summarize(v) for k,v in data.items()}
    result = dict(data=data,panels=panels,pooled=summarize(sum(data.values(),[])),cpu=process_time()-begin,
                  pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(panels,result['pooled'],result['cpu'])


if __name__=='__main__':
    main()
