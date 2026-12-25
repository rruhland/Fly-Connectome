"""CL1015. Measure labels from passive play without changing a single grant."""
from pathlib import Path
from statistics import mean
from time import process_time
import json

from . import release_stage as stage, quiet_flight as run, local_contrast_panel as negatives, arc_drift
from .quiet_flight import ROOT
from .release_stage import first,fresh,score,sim,load
from .session_play import PRIOR


def assess(rows,slope):
    memory = first.Memory('nearest')
    labels,uses = {},[]
    for i,r in enumerate(rows):
        if r['role']!='nearest':
            continue
        x = r['x']
        cue = memory.read(x)
        src = cue['source']
        if src is not None and src in labels and r['level'] is not None:
            uses.append(dict(seed=r['seed'],source=labels[src]['seed'],before=abs(r['estimate']-r['angle']),
                             after=abs(cue['estimate']-r['angle'])))
        origin = r['prefix']['origin']
        lesson = r['lesson']
        if not any(d['gate']['verified'] for d in r['detections']):
            assert lesson['adjusted'] is None
            new = run.passive(r['detections'],[t['issued'] for t in r['trace']],origin,slope)
            if new:
                lesson = new
            pred = r['estimate'] if new is None else new['adjusted']-sum(origin)
            labels[r['offer']] = dict(seed=r['seed'],held=r['level'] is None,lesson=new,
                                      before=abs(r['estimate']-r['angle']),after=abs(pred-r['angle']))
        memory.update(x,cue,lesson,origin)
    return dict(labels=list(labels.values()),uses=uses)


def summary(data):
    labels = [r for s in data for r in s['labels']]
    cases = [r for r in labels if not r['held']]
    usage = [r for s in data for r in s['uses']]
    gain = [r['before']-r['after'] for r in cases]
    return dict(n=len(cases),measured=sum(bool(r['lesson']) for r in cases),
                held=[r['seed'] for r in labels if r['held'] and r['lesson']],
                mae={k:mean(r[k] for r in cases) for k in ('before','after')},
                wins=sum(v>0 for v in gain),losses=sum(v<0 for v in gain),
                omit=sum(gain)-max(gain),queries=len(usage),
                later={k:mean(r[k] for r in usage) for k in ('before','after')} if usage else None)


def main():
    begin = process_time()
    path = negatives.ROOT/'panel.json.gz'
    files = {Path(__file__),ROOT/'PROTOCOL.md',path,PRIOR,
             *[Path(m.__file__) for m in (run,stage,negatives,arc_drift,run.drift.eye)]}
    old = load(stage.ROOT/'results.json',files)
    files.update(map(Path,old['pins']))
    slope = json.loads(PRIOR.read_text())['slope']
    data = {p.ROOT.name:[assess(sim.play.read(p.path(g)),slope) for g in range(4)] for p in (first,fresh)}
    held = [r for r in sim.play.read(path)['fresh'] if r['kind'] in negatives.NEG]
    assert len(held)==80
    false = [(r['seed'],r['kind']) for r in held if run.arc_lesson(r['frames'],slope)]
    panels = {k:summary(v) for k,v in data.items()}
    pooled = summary(sum(data.values(),[]))
    assert pooled['n']==13
    checks = dict(coverage=pooled['measured']>=8,controls=not false and not pooled['held'],
                  improve=all(v['mae']['after']<v['mae']['before'] for v in panels.values()),omit=pooled['omit']>0)
    result = dict(data=data,panels=panels,pooled=pooled,false=false,checks=checks,cpu=process_time()-begin,
                  pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(checks,panels,pooled,false,result['cpu'])


if __name__=='__main__':
    main()
