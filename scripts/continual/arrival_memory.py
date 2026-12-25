"""CL1021. Self-supervised timing estimates. Observation labels need no simulator events."""
import json
from math import sqrt
from pathlib import Path
from statistics import mean
from time import process_time

from . import next_contact as src
from .next_contact import first,fresh,score,load
from .camera_carry import sim

ROOT = Path('artifacts/cl1021_arrival_memory')


def revisions(effects):
    pending = {}
    for e in effects:
        n,c = e['n'],e['cue']
        if c:
            pending.setdefault(n,c['time'])
        if e['label'] and n-1 in pending:
            t = pending.pop(n-1)
            yield n-1,30*(e['request']['time']-t)


def read(row):
    effects = [t['effect'] for t in row['trace']]
    lessons = dict(revisions(effects))
    third = next((e['cue'] for e in effects if e['n']==1 and e['cue']),None)
    offset = None
    if third and len(row['contacts'])>=3:
        offset = 30*(row['contacts'][2]['time']+.5-third['time'])
    return dict(seed=row['seed'],lessons=list(lessons.values()),revision=lessons.get(1),level=row['level'],
                provisional=bool(third),offset=offset,third=len(row['contacts'])>=3)


def train(rows):
    data = [v for r in rows for v in r['lessons']]
    return dict(n=len(data),bias=mean(data),rms=sqrt(mean(v*v for v in data)))


def measure(rows,cal):
    forecast = [r['offset'] for r in rows if r['offset'] is not None]
    paired = [r for r in rows if r['offset'] is not None and r['revision'] is not None]
    def mae(v):
        return mean(map(abs,v))*1000/30 if v else None
    return dict(n=len(rows),provisional=sum(r['provisional'] for r in rows),third=sum(r['third'] for r in rows),
                labels=sum(r['revision'] is not None for r in rows),matched=len(forecast),paired=len(paired),
                initial=mae(forecast),centered=mae([v-cal['bias'] for v in forecast]),
                before=mae([r['offset'] for r in paired]),revised=mae([r['offset']-r['revision'] for r in paired]),
                covered=sum(abs(v)<=cal['rms'] for v in forecast))


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    old = load(src.ROOT/'results.json',files)
    files.update(map(Path,old['pins']))
    data = {}
    for p in (first,fresh):
        stage = {r['seed']:r['stage'] for r in old['data'][p.ROOT.name]}
        data[p.ROOT.name] = [dict(read(r),stage=stage[r['seed']]) for g in range(4) for r in sim.play.read(p.path(g))
                             if r['role']=='nearest' and r['level'] is not None]
    model = train(data[first.ROOT.name])
    panels = {}
    for name,rows in data.items():
        parts = dict(all=rows,low=[r for r in rows if r['level']==.74],high=[r for r in rows if r['level']==.83],
                     failed=[r for r in rows if r['stage']!='pair'])
        panels[name] = {k:measure(v,model) for k,v in parts.items()}
    hold = panels[fresh.ROOT.name]['all']
    result = dict(data=data,model=model,panels=panels,advance=hold['matched']>0 and 2*hold['covered']>=hold['matched'],
                  cpu=process_time()-begin,pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(model,panels,result['advance'],result['cpu'])


if __name__=='__main__':
    main()
