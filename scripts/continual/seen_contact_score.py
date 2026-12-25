"""CL1022. Keep true impacts out of all feedback and fitting."""
import json
from math import sqrt
from pathlib import Path
from statistics import mean,median
from time import process_time

from . import seen_contact as run, arrival_memory as prior
from .seen_contact import ROOT
from .arrival_memory import load,score,sim,first,fresh


def assess(r,g):
    ticks = r['trace']
    packets = [(j/30,t['obs']['samples']) for j,t in enumerate(ticks)]
    lows = run.lows(packets,g,.050)
    cue = next((d['effect']['cue'] for d in ticks if d['effect']['n']==1 and d['effect']['cue']),None)
    usable = cue is not None and any(t['obs']['allowed'] for t in ticks)
    t = lows[2] if len(lows)>=3 else {}
    prediction = cue['time'] if usable else None
    lesson = 1000*(t['time']-prediction) if usable and t.get('time') is not None else None
    # Truth first enters below, for accuracy and coverage only.
    actual = r['contacts'][2]['time']+.5 if len(r['contacts'])>=3 else None
    def error(value):
        return 1000*(value-actual) if value is not None and actual is not None else None
    return dict(seed=r['seed'],held=r['level'] is None,actual=actual,pred=prediction,lesson=lesson,
                low=t,minimum=error(t.get('minimum')),error=error(t.get('time')),original=error(prediction),
                revision=next((error(cue['time']+v/30) for n,v in prior.revisions(a['effect'] for a in ticks)
                               if n==1 and usable),None))


def train(rows):
    lessons = [r['lesson'] for r in rows if r['lesson'] is not None]
    return dict(n=len(lessons),rms=sqrt(mean(x*x for x in lessons)),bias=mean(lessons))


def measure(rows,model):
    true = [r for r in rows if r['original'] is not None]
    valid = [r for r in true if r['lesson'] is not None]
    common = [r for r in valid if r['revision'] is not None]
    spurious = [r['seed'] for r in rows if r['lesson'] is not None and r['actual'] is None]
    med = median(abs(r['error']) for r in valid) if valid else None
    return dict(n=len(true),valid=len(valid),spurious=spurious,median=med,
                held=[r['seed'] for r in rows if r['held'] and r['lesson'] is not None],
                raw_false=[r['seed'] for r in rows if r['actual'] is None and r['low'].get('time') is not None],
                common=len(common),mae={k:mean(abs(r[k]) for r in common) for k in
                                         ('original','revision','minimum','error')} if common else None,
                covered=sum(abs(r['original'])<=model['rms'] for r in true),
                passed=bool(valid) and 4*len(valid)>=3*len(true) and med<15 and len(spurious)<2)


def main():
    begin = process_time()
    files = {Path(__file__),Path(run.__file__),run.GRAVITY,ROOT/'PROTOCOL.md'}
    old = load(prior.ROOT/'results.json',files)
    files.update(map(Path,old['pins']))
    gravity = -json.loads(run.GRAVITY.read_text())['symmetric'][0][3]
    data = {p.ROOT.name:[assess(r,gravity) for g in range(4) for r in sim.play.read(p.path(g))
                         if r['role']=='nearest'] for p in (first,fresh)}
    model = train(data[first.ROOT.name])
    panels = {k:measure(v,model) for k,v in data.items()}
    result = dict(data=data,model=model,panels=panels,cpu=process_time()-begin,
                  pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(model,panels,result['cpu'])


if __name__=='__main__':
    main()
